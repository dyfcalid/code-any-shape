"""MeshCoder-derived `pf.shape` helpers: curve specs, sweeps, lofts, shells,
bevels, deforms -- and the "island" runtime that makes them exact.

    text (Z-up)  --C^-1-->  bpy_lib call(s) in MeshCoder's frame  --C-->  object_info -> GN

C = Rx(+90 deg) maps MeshCoder's (Y-up, = glTF) frame to Blender's Z-up frame;
it is a signed coordinate permutation, so both directions are bit-exact.  The
sandwich matters: the legacy sweep's minimum-twist frame is NOT rotation
equivariant, so a sweep evaluated directly in Z-up would twist its profile.

Keyword semantics a converter relies on
  * `bevel=(w, n)` on box / cylinder / cone / sphere / torus rounds the
    CANONICAL primitive (cube +-1, cylinder / cone r=1 depth 2, sphere r=1,
    torus major 1) before it is sized and placed: MeshCoder's bevel on an
    un-applied primitive.  `pf.shape.bevel(g, w, n)` bevels a finished value
    in its own (world or carried) frame.
  * `cone(...)` keeps the GN convention: its base sits at `at`.

Module-level imports: stdlib only (bpy / mathutils / procfunc lazily), so the
conda-side tools that import this module keep working.
"""
import inspect
import math
import sys
from . import _names

VERSION = "gf_mc-2026-10-27a"
_B = None          # vendored bpy_lib (lazy)
_REG = {}          # id(island GN value) -> (value, bpy object in Blender frame)
_PROV = {}         # id(GN value) -> (value, provenance record)
_SPECN = {}        # id(GN curve value) -> (value, Spec)   (the reused `circle`)
_N = [0]
STATS = {"islands": 0, "handoff_gn": 0, "handoff_reuse": 0, "replay": 0}


# ------------------------------------------------------------------ plumbing
def _pf():
    from . import _core as pf
    return pf


def _mats():
    from mathutils import Matrix
    C4 = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    return C4, C4.transposed()


EXTRA_OBJECTS_DIST = "geofunc-extra-objects"
ADDON_FUNCS = ("create_arc_points", "create_circle", "create_oval", "create_polygon", "create_rectangle",
               "create_spiral", "create_square", "create_star", "bezier_rotation", "star_curve_rotation")
ADDON_STATE = {"registered": False, "calls": 0}


class ExtraObjectsMissing(ImportError):
    """refuse:<word>(extra_objects): the route needs the curve add-on of the optional distribution geofunc-extra-objects
    (GPL-2.0-or-later), which is not installed or not given to the runner"""

    def __init__(self, word, detail=""):
        self.word, self.reason, self.note = word, "extra_objects", f"refuse:{word}(extra_objects)"
        super().__init__(
            f"gf.{word}: {self.note}: this route (gf.spiral, gf.lathe of a curve object) needs Blender's former "
            f"'Extra Objects' curve add-on, which is not part of geofunc (GPL-2.0-or-later): install the optional "
            f"distribution {EXTRA_OBJECTS_DIST} (pip install {EXTRA_OBJECTS_DIST}), or name its directory with "
            f"extra_objects= / --extra-objects / $GEOFUNC_EXTRA_OBJECTS" + (f" ({detail})" if detail else ""))


def _front_word():
    """the gf word whose call is running (the innermost recording front of geofunc_rt/runtime.py), else None"""
    rt = sys.modules.get(_names.mod("runtime"))
    f = sys._getframe(1)
    while f is not None:
        if rt is not None and f.f_code.co_name == "f" and f.f_code.co_filename == getattr(rt, "__file__", None):
            w = f.f_locals.get("word")
            if isinstance(w, str):
                return w
        f = f.f_back
    return None


def _ensure_addon():
    """curve.simple / curve.spirals: the legacy Extra Objects add-on (the optional distribution
    geofunc-extra-objects, on sys.path when the runner was given it), registered once per process"""
    import bpy
    ADDON_STATE["calls"] += 1
    if hasattr(bpy.types, "CURVE_OT_simple") and hasattr(bpy.types, "CURVE_OT_spirals"):
        return
    try:
        import add_curve_extra_objects as m
    except ImportError as e:
        raise ExtraObjectsMissing(_front_word() or "curve", f"{type(e).__name__}: {e}") from None
    m.register()
    ADDON_STATE["registered"] = True


def _needs_addon(fn):
    """fn (a bpy_lib function of ADDON_FUNCS) with the add-on registered before it runs"""
    import functools

    @functools.wraps(fn)
    def call(*a, **k):
        _ensure_addon()
        return fn(*a, **k)
    call._gf_needs_addon = True
    return call


def B():
    global _B
    if _B is None:
        from . import mc_bpylib
        for name in ADDON_FUNCS:                  # registration on demand (module comment above)
            setattr(mc_bpylib, name, _needs_addon(getattr(mc_bpylib, name)))
        _B = mc_bpylib
    return _B


def reset():
    """Forget every value of the previous program (the executor clears the scene) and
    restart the object names, so a program's names do not depend on what ran before
    it.  (Element order still does: Blender's join / bridge follow its internal
    allocation order -- geometry is unaffected, except a FLOAT boolean's, which can
    move a vertex by up to ~6e-3 between executions.)"""
    _REG.clear()
    _PROV.clear()
    _SPECN.clear()
    _N[0] = 0
    for k in STATS:
        STATS[k] = 0
    ADDON_STATE["calls"] = 0              # add-on operator calls of this program (status gf_rt.addon_calls)


def _nm(tag="o"):
    """A fresh object name, skipping any still taken (an executor that kept the last
    program's objects).  No '.': bridge_edge_loops deletes by the name before a dot."""
    import bpy
    while True:
        _N[0] += 1
        n = f"mc{_N[0]}{tag}"
        if bpy.data.objects.get(n) is None and bpy.data.objects.get(n + ".001") is None:
            return n


def _m(p):
    """Z-up text point -> MeshCoder point (bit-exact)."""
    x, y, z = (float(c) for c in p)
    return [x, z, -y]


def _local(p):
    p = [float(c) for c in p]
    return p + [0.0] * (3 - len(p))


def _q(rot):
    """Z-up Euler XYZ (text, radians) -> MeshCoder quaternion [w, x, y, z].  An
    axis-aligned rotation written with finite digits comes back within ~1e-5 and is
    snapped to the exact quaternion, so bpy_lib's literal rotation tests behave."""
    from mathutils import Euler
    _, Ci4 = _mats()
    q = (Ci4.to_3x3() @ Euler(tuple(float(c) for c in rot), "XYZ").to_matrix()).to_quaternion()
    for cand in ([round(c * 2) / 2 for c in q],
                 [round(c * 2 / math.sqrt(2)) * math.sqrt(2) / 2 for c in q]):
        if abs(sum(c * c for c in cand) - 1) < 1e-9 and max(abs(a - b) for a, b in zip(cand, q)) < 1e-4:
            return [float(c) for c in cand]
    return list(q)


def _deselect():
    import bpy
    for o in list(bpy.context.selected_objects):
        o.select_set(False)


def _begin():
    """Islands are hermetic: bpy_lib's convert / transform_apply / join act on
    ALL selected objects, so nothing may be selected when one starts."""
    import bpy
    try:
        if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:  # noqa: BLE001
        pass
    _deselect()
    STATS["islands"] += 1


def _finish(name):
    import bpy
    from . import rt_base as _rt
    C4, _ = _mats()
    ob = bpy.data.objects[name]
    ob.matrix_world = C4 @ ob.matrix_world
    ob.name = _nm("r")
    _deselect()
    g = _pf().nodes.geo.object_info(_rt.wrap(ob), transform_space="RELATIVE").geometry
    _REG[id(g)] = (g, ob)
    return g


def _is_island(g):
    e = _REG.get(id(g))
    return e is not None and e[0] is g


def _prov(g, rec):
    _PROV[id(g)] = (g, rec)
    return g


def _prov_of(g):
    p = _PROV.get(id(g))
    return p[1] if p is not None and p[0] is g else None


def _obj_of(g):
    """A fresh bpy object, in MeshCoder's frame, holding value g (its name)."""
    import bpy
    from mathutils import Matrix
    _, Ci4 = _mats()
    rec = _prov_of(g)
    if rec is not None and not _is_island(g):
        return _replay(rec)
    if _is_island(g):
        src = _REG[id(g)][1]
        ob = src.copy()
        ob.data = src.data.copy()
        bpy.context.scene.collection.objects.link(ob)
        ob.matrix_world = Ci4 @ src.matrix_world
        STATS["handoff_reuse"] += 1
    else:
        from . import rt_base as _rt
        ob = _rt.item(_pf().nodes.execute.execute.to_mesh_object(g))
        ob.data.transform(Ci4 @ ob.matrix_world)
        ob.matrix_world = Matrix.Identity(4)
        STATS["handoff_gn"] += 1
    ob.name = _nm()
    _deselect()
    return ob.name


def _replay(rec):
    """Rebuild a GN value in bpy with MeshCoder's own op sequence (element order,
    object frame and weld survivors then match the verbatim script)."""
    import bpy
    from mathutils import Matrix, Vector
    kind, n = rec[0], _nm("q")
    if kind in ("box", "cylinder", "cone", "sphere", "torus"):
        # MeshCoder's primitives that feed arrays / joins / cuts are applied
        # (`apply=True` on every array target)
        n = _prim_obj(*rec, bevel=None, apply=True)
    elif kind == "array":
        _, inst, count, delta = rec
        n = _obj_of(inst)
        ob = bpy.data.objects[n]
        d = ob.matrix_world.inverted().to_3x3() @ Vector(_m(delta))
        B().array_1d(n, "FIXED_COUNT", count=int(count), constant_offset=list(d))
    elif kind == "join":
        _, parts, weld = rec
        names = [_obj_of(p) for p in parts]
        B().join_obj(n, names, weld_threshold=weld)
    elif kind == "asm":
        _, parts = rec
        names = [_obj_of(p) for p in parts]
        B().join_obj(n, names, weld_threshold=None)
    else:
        raise ValueError(f"mc: no replay for {kind!r}")
    _deselect()
    STATS["replay"] += 1
    return n


# ------------------------------------------------------------------ primitives
def _canon_prim(kind, dims):
    """The canonical (unsized) bpy primitive, as MeshCoder's create_primitive makes it."""
    import bpy
    n = _nm("p")
    if kind == "box":
        B().create_primitive(name=n, primitive_type="cube")
    elif kind == "cylinder":
        v = int(dims[2])
        if v == 32:
            B().create_primitive(name=n, primitive_type="cylinder")
        else:
            bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=1.0, depth=2.0)
            bpy.context.object.name = n
    elif kind == "cone":
        rb, rt, v = float(dims[0]), float(dims[1]), int(dims[3])
        if rt == 0 and v == 32:
            B().create_primitive(name=n, primitive_type="cone")
        else:
            bpy.ops.mesh.primitive_cone_add(vertices=v, radius1=1.0, radius2=rt / rb, depth=2.0)
            bpy.context.object.name = n
    elif kind == "sphere":
        seg, rings = int(dims[1]), int(dims[2])
        if (seg, rings) == (32, 16):
            B().create_primitive(name=n, primitive_type="uv_sphere")
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=rings, radius=1.0)
            bpy.context.object.name = n
    elif kind == "torus":
        maj, mnr, ms, ns = (float(dims[0]), float(dims[1]), int(dims[2]), int(dims[3]))
        if (mnr / maj, ms, ns) == (0.25, 48, 12):
            B().create_primitive(name=n, primitive_type="torus")
        else:
            bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=mnr / maj,
                                             major_segments=ms, minor_segments=ns)
            bpy.context.object.name = n
    else:
        raise ValueError(kind)
    return n


def _size_of(kind, dims):
    """Object scale that turns the canonical primitive into the sized one."""
    if kind == "box":
        return [float(v) / 2 for v in dims[0]]
    if kind == "cylinder":
        r, d = float(dims[0]), float(dims[1])
        return [r, r, d / 2]
    if kind == "cone":
        r, d = float(dims[0]), float(dims[2])
        return [r, r, d / 2]
    if kind == "sphere":
        r = float(dims[0])
        return [r, r, r]
    if kind == "torus":
        r = float(dims[0])
        return [r, r, r]
    raise ValueError(kind)


_PTYPE = {"box": "cube", "cylinder": "cylinder", "cone": "cone", "sphere": "uv_sphere", "torus": "torus"}


def _mc_default(kind, dims):
    """Is the canonical primitive exactly bpy_lib's create_primitive default?"""
    if kind == "box":
        return True
    if kind == "cylinder":
        return int(dims[2]) == 32
    if kind == "cone":
        return float(dims[1]) == 0 and int(dims[3]) == 32
    if kind == "sphere":
        return (int(dims[1]), int(dims[2])) == (32, 16)
    if kind == "torus":
        return float(dims[1]) / float(dims[0]) == 0.25 and (int(dims[2]), int(dims[3])) == (48, 12)
    return False


def _prim_obj(kind, dims, at, rotation, scale, bevel, apply=False):
    """Canonical primitive (+ local bevel), sized, scaled and placed, in MeshCoder's frame.
    For MeshCoder's own primitives this IS create_primitive(location, scale, quaternion
    [, apply]) -- bit-exact, which matters: a bevel on a join of intersecting parts flips
    its clamping on 1e-6 input differences (BedFrame slat grids: 5e-2 -> 0)."""
    import bpy
    from mathutils import Euler, Matrix, Vector
    _, Ci4 = _mats()
    sz = _size_of(kind, dims)
    sc = [sz[i] * float(scale[i]) for i in range(3)]
    loc = tuple(float(c) for c in at)
    if kind == "cone":                 # text `at` is the base (GN convention); bpy's cone is centred
        loc = tuple(Vector(loc) + Euler(tuple(float(c) for c in rotation), "XYZ").to_matrix() @ Vector((0, 0, sc[2])))
    if _mc_default(kind, dims):
        n = _nm("p")
        B().create_primitive(name=n, primitive_type=_PTYPE[kind], location=_m(loc), scale=sc, rotation=_q(rotation))
        if bevel is not None:
            w, seg = (bevel, 8) if isinstance(bevel, (int, float)) else (bevel[0], bevel[1])
            B().bevel(n, float(w), int(seg))
    else:
        n = _canon_prim(kind, dims)
        if bevel is not None:
            w, seg = (bevel, 8) if isinstance(bevel, (int, float)) else (bevel[0], bevel[1])
            B().bevel(n, float(w), int(seg))
        ob = bpy.data.objects[n]
        R = Euler(tuple(float(c) for c in rotation), "XYZ").to_matrix().to_4x4()
        ob.matrix_world = Ci4 @ Matrix.Translation(loc) @ R @ Matrix.Diagonal((sc[0], sc[1], sc[2], 1.0))
    if apply:
        _deselect()
        ob = bpy.data.objects[n]
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    _deselect()
    return n


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _vec(x, n=3):
    """x as a tuple when it is a literal numeric sequence of length n, else None: a socket-valued size / position is 's business and never replayed."""
    if isinstance(x, (list, tuple)) and len(x) == n and all(_num(c) for c in x):
        return tuple(x)
    return None


def _bound(sig, args, kw):
    """The call's arguments as `sig` binds them (defaults applied), or None."""
    try:
        b = inspect.signature(sig).bind(*args, **kw)
    except TypeError:
        return None
    b.apply_defaults()
    return b.arguments


def _positions(at):
    """`at=[p1, p2, ...]` ('s list-of-positions form) as a list, else None."""
    if isinstance(at, list) or (isinstance(at, tuple) and at and isinstance(at[0], (list, tuple))):
        return list(at)
    return None


_DIMS = {"cylinder": ("radius", "depth", "vertices"), "cone": ("radius_bottom", "radius_top", "depth", "vertices"),
         "sphere": ("radius", "segments", "rings"),
         "torus": ("major_radius", "minor_radius", "major_segments", "minor_segments")}


def _dims(kind, a):
    """The replayable sizes of a primitive call (plain numbers only), else None."""
    if kind == "box":
        v = _vec(a["size"])
        return None if v is None else (v,)
    d = tuple(a[k] for k in _DIMS[kind])
    return d if all(_num(c) for c in d) else None


def _prim(kind, args, kw):
    """A primitive call."""
    from . import asm as _asm
    fn = getattr(_asm, kind)
    kw = dict(kw)
    bevel = kw.pop("bevel", None)
    a = _bound(fn, args, kw)
    if bevel is None:
        g = fn(*args, **kw)
        if a is None or a.get("kw"):
            return g
        dims, at = _dims(kind, a), a["at"]
        many = _positions(at)
        if many is not None:
            if len(many) != 1:          # an assembly of parts: no provenance of its own
                return g
            at = many[0]
        if dims is not None and all(_vec(v) is not None for v in (at, a["rotation"], a["scale"])):
            _prov(g, (kind, dims, _vec(at), _vec(a["rotation"]), _vec(a["scale"])))
        return g
    dims = _dims(kind, a) if a is not None else None
    if dims is None or a.get("kw"):
        raise TypeError(f"pf.shape.{kind}(..., bevel=(w, n)) takes plain-number sizes and no extra keywords")
    many = _positions(a["at"])
    if many is not None:
        return _asm.assembly([_bevel_prim(kind, dims, p, a["rotation"], a["scale"], bevel) for p in many])
    return _bevel_prim(kind, dims, a["at"], a["rotation"], a["scale"], bevel)


def _bevel_prim(kind, dims, at, rotation, scale, bevel):
    _begin()
    return _finish(_prim_obj(kind, dims, at, rotation, scale, bevel))


def box(*args, **kw):
    """box(size, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), bevel=None, **kw)"""
    return _prim("box", args, kw)


def cylinder(*args, **kw):
    """cylinder(radius, depth, at=, rotation=, scale=, vertices=64, bevel=None, **kw)"""
    return _prim("cylinder", args, kw)


def cone(*args, **kw):
    """cone(radius_bottom, radius_top, depth, at=<base>, rotation=, scale=, vertices=64, bevel=None, **kw)"""
    return _prim("cone", args, kw)


def sphere(*args, **kw):
    """sphere(radius, at=, rotation=, scale=, segments=32, rings=16, bevel=None, **kw)"""
    return _prim("sphere", args, kw)


def torus(*args, **kw):
    """torus(major_radius, minor_radius, at=, rotation=, scale=, major_segments=48, minor_segments=12, bevel=None)"""
    return _prim("torus", args, kw)


# ------------------------------------------------------------------ curve specs
class Spec:
    """A curve recipe: constructor kind + arguments + curve ops (bevel / subsurf),
    realised by the island that consumes it."""

    def __init__(self, kind, **a):
        self.kind, self.a, self.ops = kind, a, []

    def with_op(self, op):
        # gf-1: a csmooth op (gf.modify(<curve>, 'CORRECTIVE_SMOOTH'), gf-1 only)
        # turns the curve into a wire mesh when it is realised, so a curve op written after it (round_corners
        # mode='offset' / subsurf / a second smoothing) would be dropped silently: refused, never approximated.  No
        # older profile makes a csmooth op, so their behaviour is unchanged.
        if any(o[0] == "csmooth" for o in self.ops):
            word = {"bevel": "gf.round_corners(mode='offset')", "subsurf": "gf.subsurf",
                    "csmooth": "gf.modify(..., 'CORRECTIVE_SMOOTH')"}.get(op[0], op[0])
            raise TypeError(f"{word} on a curve after gf.modify(..., 'CORRECTIVE_SMOOTH') is not realised (the "
                            f"smoothing makes a mesh loop): write the curve op before the smoothing")
        s = Spec(self.kind, **self.a)
        s.ops = self.ops + [op]
        return s

    def __repr__(self):
        return f"<pf.shape curve {self.kind}>"


def _spec_of(x):
    if isinstance(x, Spec):
        return x
    e = None
    return None


_HC = {"A": 0, "V": 1, "L": 2, "F": 3}


def _codes(handles, n_items):
    """`handles`: one character per handle side (left, right per point) over
    A(UTO) V(ECTOR) F(REE) L (ALIGNED), or ONE character for all sides."""
    h = str(handles).upper()
    if len(h) == 1:
        per = 3 if h == "F" else 1
        return [_HC[h]] * (2 * (n_items // per))
    return [_HC[c] for c in h]


def bezier(points, handles="V", radius=None, closed=False, center=False):
    """A Bezier curve through `points` (FREE handle positions interleaved as [left] point [right])."""
    return Spec("bezier", points=[tuple(p) for p in points], handles=handles, radius=radius, closed=closed,
                center=center)


def _bez_obj(a, P):
    """(control points, create_curve object-transform kwargs) of a bezier Spec: object mode (local=True or any of at / rotation / scale given: object-local points, the curve object carries the text-frame transform -- identity in the text frame = MeshCoder's Z-up -> Y-up turn) or baked (P = _m / _local, no keyword: the behaviour)"""
    kx = {"offset": float(a["offset"])} if a.get("offset") is not None else {}
    if not a.get("local") and a.get("at") is None and a.get("rotation") is None and a.get("scale") is None:
        return [P(p) for p in a["points"]], kx
    sc = [float(v) for v in a["scale"]] if a.get("scale") is not None else [1.0, 1.0, 1.0]
    sc = sc + [1.0] * (3 - len(sc))
    kx.update(location=_m(a.get("at") or (0, 0, 0)), rotation=_q(a.get("rotation") or (0, 0, 0)), scale=sc)
    return [_local(p) for p in a["points"]], kx


def _bez_res(a):
    return {"resolution": int(a["resolution"])} if a.get("resolution") else {}


def rect(width, length, angle=0.0, center=True, closed=True, at=None, rotation=None):
    """Rectangle width (x) by length (y), rotated `angle` in its plane; with a 3-D
    `at` / `rotation` it is a placed path."""
    return Spec("rect", width=width, length=length, angle=angle, center=center, closed=closed, at=at,
                rotation=rotation)


def ngon(sides, radius=1.0, at=None, rotation=None, scale=(1, 1, 1)):
    """Regular polygon, first vertex at (0, r)."""
    return Spec("ngon", sides=sides, radius=radius, at=at, rotation=rotation, scale=scale)


def oval(a, b, angle=0.0, center=False):
    """Ellipse with half-axes a, b; by default its -x extreme sits on the origin."""
    return Spec("oval", a=a, b=b, angle=angle, center=center)


def wave(length=1, frequency=2, altitude=1, shift=0, angle=0.0):
    return Spec("wave", length=length, frequency=frequency, altitude=altitude, shift=shift, angle=angle)


def spiral(radius=0.5, dif_z=0.5, turns=5, direction="COUNTER_CLOCKWISE", at=(0, 0, 0), rotation=(0, 0, 0)):
    return Spec("spiral", radius=radius, dif_z=dif_z, turns=turns, direction=direction, at=at, rotation=rotation)


def _circle_args(radius=1.0, at=(0.0, 0.0), resolution=None, rotation=None, scale=None):
    """The signature `circle` binds a call to."""


def circle(*args, **kw):
    """circle(radius, at=(x, y), resolution=64[, rotation=, scale=])"""
    from . import asm as _asm, cad as _cad
    a = _bound(_circle_args, args, kw)
    if a is None or (a["rotation"] is None and a["scale"] is None):
        g = _cad.circle(*args, **kw)
        if a is not None and _num(a["radius"]) and _vec(a["at"], 2) is not None:
            pass  # this arm is dead under gf-1 (its profile test is False); the other operands of the test still run
        return g
    radius, at, rotation, scale = a["radius"], tuple(a["at"]), a["rotation"], a["scale"]
    g = _cad.circle(radius, resolution=_cad.CIRCLE_RES if a["resolution"] is None else a["resolution"])
    sc = tuple(scale) if scale is not None else (1, 1, 1)
    sc = sc + (1,) * (3 - len(sc))
    g = _asm.place(g, at + (0.0,) * (3 - len(at)), tuple(rotation or (0, 0, 0)), sc)
    return g


def arc(*args, **kw):
    """`arc(radius, start_angle, sweep_angle, ...)`: 's GN arc (), called exactly as written."""
    first = args[0] if args else None
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        kw = dict(kw)
        radius = kw.pop("radius", (1.0, 1.0))
        closed = kw.pop("closed", False)
        center = kw.pop("center", False)
        if args[1:] or kw:
            raise TypeError("arc([p1, p2, p3], radius=, closed=, center=)")
        return Spec("arc3", points=[tuple(p) for p in first], radius=radius, closed=closed, center=center)
    from . import cad as _cad
    return _cad.arc(*args, **kw)


_CSMOOTH_OK = ("gf.loft", "gf.fill_grid")


def _check_csmooth(s, consumer):
    if s is not None and consumer not in _CSMOOTH_OK and any(op[0] == "csmooth" for op in s.ops):
        raise TypeError(f"{consumer or 'this consumer'}: a curve with gf.modify(..., 'CORRECTIVE_SMOOTH') is realised "
                        f"only by {' / '.join(_CSMOOTH_OK)} (a section / a filled loop), not here")


def _realize(s, world, consumer=None):
    """Create the MeshCoder curve object for spec s: world (path / section / fill)
    or profile role.  Returns the object name (MeshCoder frame).  `consumer` names the
    caller for the gf-1 CORRECTIVE_SMOOTH rule (_check_csmooth)."""
    _check_csmooth(s, consumer)
    a, n = s.a, _nm("c")
    P = _m if world else _local
    if s.kind == "bezier":
        pts, objkw = _bez_obj(a, P)
        B().create_curve(name=n, control_points=pts, handle_type=_codes(a["handles"], len(pts)), **objkw,
                         points_radius=[float(r) for r in a["radius"]] if isinstance(a["radius"], (list, tuple))
                         else ([float(a["radius"])] * (len(pts) - (str(a["handles"]).upper().count("F")
                                                                   if len(str(a["handles"])) > 1 else 0))
                               if a["radius"] is not None else []),
                         closed=a["closed"], center="MEDIAN" if a["center"] else "POINT", **_bez_res(a))
    elif s.kind == "circle":
        kw = {"radius": float(a["radius"])}
        if a["scale"] is not None:
            sc = [float(v) for v in a["scale"]]
            kw["scale"] = sc + [1.0] * (3 - len(sc))
        if world:
            # an omitted Z-up placement is the identity IN Z-UP: in MeshCoder's frame that is
            # Rx(-90), never bpy_lib's own default
            kw["location"] = _m(a["at"] or (0, 0, 0))
            kw["rotation"] = _q(a["rotation"] or (0, 0, 0))
        B().create_circle(name=n, **kw)
    elif s.kind == "ngon":
        kw = {"sides": int(a["sides"]), "radius": float(a["radius"]),
              "scale": [float(v) for v in a["scale"]] + [1.0] * (3 - len(a["scale"]))}
        if world:
            kw["location"] = _m(a["at"] or (0, 0, 0))
            kw["rotation"] = _q(a["rotation"] or (0, 0, 0))
        B().create_polygon(name=n, **kw)
    elif s.kind == "rect":
        B().create_rectangle(name=n, width=float(a["width"]), length=float(a["length"]),
                             rotation_rad=float(a["angle"]) / math.pi,
                             center="MEDIAN" if a["center"] else "POINT", closed=a["closed"])
    elif s.kind == "arc3":
        B().create_arc_by_3Dpoints(name=n, control_points=[P(p) for p in a["points"]],
                                   points_radius=[float(r) for r in a["radius"]], closed=a["closed"],
                                   center="MEDIAN" if a["center"] else "POINT")
    elif s.kind == "wave":
        B().create_wave(n, shift=a["shift"], frequency=a["frequency"], altitude=a["altitude"], segs=200,
                        length=a["length"], rotation_rad=float(a["angle"]) / math.pi)
    elif s.kind == "oval":
        B().create_oval(n, float(a["a"]), float(a["b"]), rotation_rad=float(a["angle"]) / math.pi,
                        center="MEDIAN" if a["center"] else "POINT")
    else:
        raise ValueError(f"mc: a {s.kind} curve cannot be used here")
    for op in s.ops:
        if op[0] == "bevel":
            B().bevel(n, op[1], op[2])
        elif op[0] == "subsurf":
            B().subsurf(n, int(op[1]), bool(op[2]))
        elif op[0] == "csmooth":       # gf-1: gf.modify(<curve>, 'CORRECTIVE_SMOOTH', ...) (runtime.modify_v0)
            B().corrective_smooth(n, factor=op[1], repeat=op[2], scale=op[3])
    _deselect()
    return n


def _caps(fill_caps):
    return "both" if fill_caps is True else ("none" if not fill_caps else fill_caps)


def _mc_spec(s):
    """A curve only MeshCoder syntax makes: every Spec kind but `circle`, and a
    circle that is placed / scaled or went through pf.shape.bevel / subsurf."""
    return s is not None and (s.kind != "circle" or bool(s.ops)
                              or any(s.a.get(k) is not None for k in ("at", "rotation", "scale")))


# ------------------------------------------------------------------ islands
def _sweep_args(curve, profile=None, fill_caps=False, thickness=0.0, flip=False):
    """The signature `sweep` binds a call to."""


def sweep(*args, **kw):
    """sweep(curve, profile=None, fill_caps=False[, thickness=0.0, flip=False])"""
    from . import asm as _asm
    a = _bound(_sweep_args, args, kw)
    if a is None:
        return _asm.sweep(*args, **kw)
    curve, profile, fill_caps, thickness, flip = (a[k] for k in ("curve", "profile", "fill_caps", "thickness", "flip"))
    cs, ps = _spec_of(curve), _spec_of(profile)
    if not (_mc_spec(cs) or _mc_spec(ps) or isinstance(fill_caps, str)
            or (_num(thickness) and thickness != 0) or flip is True or (_num(flip) and flip != 0)):
        if "thickness" in kw or "flip" in kw or len(args) > 3:
            return _asm.sweep(curve, profile, fill_caps)    # MeshCoder keywords at their no-op values
        return _asm.sweep(*args, **kw)
    if cs is None:
        raise TypeError("pf.shape.sweep: thickness / flip / one-sided caps / a pf.shape profile curve need a "
                        "pf.shape curve path")
    if ps is None:
        raise TypeError("pf.shape.sweep: the profile of a pf.shape curve path must be a pf.shape curve")
    _check_csmooth(cs, "gf.sweep path")
    _begin()
    pn = _realize(ps, world=False, consumer="gf.sweep profile")
    n, a = _nm("s"), cs.a
    bw = [op for op in cs.ops if op[0] == "bevel"]
    bkw = {"bevel_width": bw[-1][1], "bevel_segments": bw[-1][2]} if bw else {}
    caps = _caps(fill_caps)
    thickness = float(thickness or 0.0)
    if cs.kind == "bezier":
        pts, objkw = _bez_obj(a, _m)
        rad = a["radius"]
        B().create_curve(name=n, profile_name=pn, control_points=pts, handle_type=_codes(a["handles"], len(pts)),
                         points_radius=[float(r) for r in rad] if isinstance(rad, (list, tuple)) else [],
                         closed=a["closed"], thickness=thickness, fill_caps=caps, flip_normals=flip,
                         **_bez_res(a), **objkw, **bkw)
        if rad is not None and not isinstance(rad, (list, tuple)):
            raise TypeError("pf.shape.bezier(radius=) must be a per-point list on a sweep path")
    elif cs.kind == "rect":
        B().create_rectangle(name=n, profile_name=pn, width=float(a["width"]), length=float(a["length"]),
                             location=_m(a["at"] or (0, 0, 0)), rotation=_q(a["rotation"] or (0, 0, 0)),
                             closed=a["closed"], thickness=thickness, fill_caps=caps, **bkw)
    elif cs.kind == "arc3":
        B().create_arc_by_3Dpoints(name=n, profile_name=pn, control_points=[_m(p) for p in a["points"]],
                                   points_radius=[float(r) for r in a["radius"]], closed=a["closed"],
                                   thickness=thickness, fill_caps=caps)
    elif cs.kind == "circle":
        ckw = {}
        if a["scale"] is not None:
            sc = [float(v) for v in a["scale"]]
            ckw["scale"] = sc + [1.0] * (3 - len(sc))
        B().create_circle(name=n, location=_m(a["at"] or (0, 0, 0)), profile_name=pn,
                          rotation=_q(a["rotation"] or (0, 0, 0)), radius=float(a["radius"]),
                          thickness=thickness, fill_caps=caps, **ckw)
    elif cs.kind == "spiral":
        t = float(a["turns"])
        B().create_spiral(name=n, profile_name=pn, dif_z=float(a["dif_z"]), radius=float(a["radius"]),
                          turns=int(t) if t == int(t) else t, thickness=thickness, fill_caps=caps,
                          flip_normals=flip, direction=a["direction"], location=_m(a["at"]),
                          rotation=_q(a["rotation"]))
    elif cs.kind == "ngon":
        B().create_polygon(name=n, sides=int(a["sides"]), location=_m(a["at"] or (0, 0, 0)), profile_name=pn,
                           rotation=_q(a["rotation"] or (0, 0, 0)), radius=float(a["radius"]),
                           scale=[float(v) for v in a["scale"]] + [1.0] * (3 - len(a["scale"])),
                           thickness=thickness, fill_caps=caps)
    else:
        raise TypeError(f"pf.shape.sweep: cannot sweep along a {cs.kind}")
    return _finish(n)


def _revolve_args(profile, *, at=(0, 0, 0), rotation=(0, 0, 0), thickness=0.0, star=None):
    """The signature `revolve` binds a pf.shape-curve call to."""


def revolve(*args, **kw):
    """`revolve(profile_curve, at=, rotation=, thickness=)`: MeshCoder's bezier_rotation -- the 2-D profile (x = radius, y = height) revolved about local +Z, then solidified"""
    ps = _spec_of(args[0] if args else kw.get("profile"))
    if ps is None:
        from . import cad as _cad
        return _cad.revolve(*args, **kw)
    a = _bound(_revolve_args, args, kw)
    if a is None:
        raise TypeError("pf.shape.revolve(curve, at=, rotation=, thickness=, star=)")
    at, rotation, thickness, star = a["at"], a["rotation"], a["thickness"], a["star"]
    _begin()
    pn = _realize(ps, world=False, consumer="gf.lathe / revolve profile")
    n = _nm("v")
    if star is None:
        B().bezier_rotation(name=n, profile_name=pn, location=_m(at), rotation=_q(rotation),
                            thickness=float(thickness))
    else:
        npts, r_diff = star
        B().star_curve_rotation(n, pn, num_points=int(npts), r_diff=float(r_diff), location=_m(at),
                                rotation=_q(rotation), thickness=float(thickness))
    return _finish(n)


def loft(sections, cuts=0, smoothness=0, shape=0, twist=0, interp="SURFACE", profile_shape="SMOOTH",
         fill_caps=False, flip=False, thickness=None, smooth=False, samples=8):
    """Bridge edge loops through `sections` (placed curves), then solidify by
    `thickness` if given (MeshCoder's bridge_edge_loops + solidify)."""
    sections = [_as_section(s) for s in sections]
    if smooth:
        return _smooth_loft(sections, fill_caps=fill_caps, flip=flip, thickness=thickness, samples=samples)
    specs = [_spec_of(s) for s in sections]
    if any(s is None for s in specs):
        raise TypeError("pf.shape.loft: sections must be pf.shape curves or closed lists of 3-D points")
    _begin()
    names = [_realize(s, world=True, consumer="gf.loft") for s in specs]
    n = _nm("l")
    B().bridge_edge_loops(name=n, profile_name=names, number_cuts=int(cuts), smoothness=float(smoothness),
                          profile_shape_factor=float(shape), twist=int(twist), interpolation=str(interp).upper(),
                          profile_shape=str(profile_shape).upper(), flip_normals=bool(flip),
                          fill_caps=_caps(fill_caps))
    _canon_order(n)                       # one element order whatever ran before
    if thickness is not None:
        B().solidify(n, float(thickness))
    return _finish(n)


_EPS = 1e-9


def _v3(p):
    p = [float(c) for c in p]
    return tuple(p + [0.0] * (3 - len(p)))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(v, k):
    return (v[0] * k, v[1] * k, v[2] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(v):
    return math.sqrt(_dot(v, v))


def _unit(v):
    n = _len(v)
    if n <= _EPS:
        raise ValueError("pf.shape: near-zero direction")
    return _mul(v, 1.0 / n)


def _dedupe(pts):
    out = [pts[0]]
    for p in pts[1:]:
        if _len(_sub(p, out[-1])) > _EPS:
            out.append(p)
    return out


def _catmull_rom(points, samples, closed, alpha=0.5):
    """Centripetal Catmull-Rom through `points`, `samples` steps per span (the SDK's spline paths)."""
    def interp(a, b, ta, tb, t):
        if abs(tb - ta) <= _EPS:
            return a
        wa, wb = (tb - t) / (tb - ta), (t - ta) / (tb - ta)
        return tuple(wa * x + wb * y for x, y in zip(a, b))

    def segment(p0, p1, p2, p3, steps):
        def tj(ti, pa, pb):
            return ti + max(_len(_sub(pa, pb)), _EPS) ** alpha
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        out = []
        for j in range(steps):
            t = t1 + (t2 - t1) * (j / steps)
            a1, a2, a3 = interp(p0, p1, t0, t1, t), interp(p1, p2, t1, t2, t), interp(p2, p3, t2, t3, t)
            out.append(interp(interp(a1, a2, t0, t2, t), interp(a2, a3, t1, t3, t), t1, t2, t))
        return out
    pts = _dedupe([_v3(p) for p in points])
    steps = max(2, int(samples))
    if closed:
        ring = pts[:-1] if _len(_sub(pts[0], pts[-1])) <= _EPS else pts
        n = len(ring)
        out = []
        for i in range(n):
            out += segment(ring[(i - 1) % n], ring[i], ring[(i + 1) % n], ring[(i + 2) % n], steps)
        return out + [out[0]]
    if len(pts) == 2:
        return [tuple(a + (b - a) * (j / steps) for a, b in zip(*pts)) for j in range(steps)] + [pts[-1]]
    ext = [_sub(_mul(pts[0], 2.0), pts[1])] + pts + [_sub(_mul(pts[-1], 2.0), pts[-2])]
    out = []
    for i in range(len(pts) - 1):
        out += segment(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], steps)
    return out + [pts[-1]]


def _bezier_chain(points, samples):
    """Chained cubic Bezier through control points P0 P1 P2 P3 P4 ... (`samples` steps per segment)."""
    pts = [_v3(p) for p in points]
    steps = max(2, int(samples))
    out = []
    for seg in range((len(pts) - 1) // 3):
        p0, p1, p2, p3 = pts[3 * seg: 3 * seg + 4]
        for j in range(1 if seg else 0, steps):
            t = j / steps
            u = 1.0 - t
            b = (u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t)
            out.append(tuple(b[0] * p0[k] + b[1] * p1[k] + b[2] * p2[k] + b[3] * p3[k] for k in range(3)))
    return out + [pts[-1]]


def _corner(prev, corner, nxt, mode, radius, segments):
    inc, out_ = _sub(corner, prev), _sub(nxt, corner)
    li, lo = _len(inc), _len(out_)
    if li <= _EPS or lo <= _EPS:
        return corner, corner, [corner]
    u, v = _mul(inc, 1 / li), _mul(out_, 1 / lo)
    theta = math.acos(max(-1.0, min(1.0, _dot(_mul(u, -1.0), v))))
    if theta <= 1e-6 or abs(math.pi - theta) <= 1e-6 or mode == "miter" or radius <= 0.0:
        return corner, corner, [corner]
    th = math.tan(theta * 0.5)
    if abs(th) <= _EPS:
        return corner, corner, [corner]
    trim = min(radius * th, 0.49 * min(li, lo))
    if trim <= _EPS:
        return corner, corner, [corner]
    a, b = _sub(corner, _mul(u, trim)), _add(corner, _mul(v, trim))
    if mode == "bevel":
        return a, b, [a, b]
    bis = _add(_mul(u, -1.0), v)
    if _len(bis) <= _EPS:
        return corner, corner, [corner]
    center = _add(corner, _mul(_unit(bis), (trim / th) / math.sin(theta * 0.5)))
    axis = _cross(u, v)
    if _len(axis) <= _EPS:
        return corner, corner, [corner]
    axis = _unit(axis)
    ra, rb = _sub(a, center), _sub(b, center)
    ang = math.acos(max(-1.0, min(1.0, _dot(_unit(ra), _unit(rb)))))
    if _dot(axis, _cross(_unit(ra), _unit(rb))) < 0:
        ang = -ang
    steps = max(2, int(segments))

    def rot(vv, t):
        c, s_ = math.cos(t), math.sin(t)
        return _add(_add(_mul(vv, c), _mul(_cross(axis, vv), s_)), _mul(axis, _dot(axis, vv) * (1.0 - c)))
    arc = [_add(center, rot(ra, ang * i / steps)) for i in range(steps + 1)]
    arc[0], arc[-1] = a, b
    return a, b, arc


def _polyline(points, closed, mode, radius, segments):
    """The SDK's wire centreline: the polyline, corners filleted / bevelled with `radius` (or kept: miter)."""
    pts = _dedupe([_v3(p) for p in points])
    if closed:
        if _len(_sub(pts[0], pts[-1])) <= _EPS:
            pts[-1] = pts[0]
        else:
            pts.append(pts[0])
    out = []

    def put(p):
        if not out or _len(_sub(out[-1], p)) > _EPS:
            out.append(p)
    if not closed:
        if len(pts) <= 2:
            return pts
        put(pts[0])
        for i in range(1, len(pts) - 1):
            a, b, arc = _corner(pts[i - 1], pts[i], pts[i + 1], mode, radius, segments)
            put(a)
            for p in arc[1:]:
                put(p)
        put(pts[-1])
        return out
    ring = pts[:-1]
    n = len(ring)
    cs = [_corner(ring[(i - 1) % n], ring[i], ring[(i + 1) % n], mode, radius, segments) for i in range(n)]
    put(cs[0][1])
    for i in range(n):
        a, b, arc = cs[(i + 1) % n]
        put(a)
        for p in arc[1:]:
            put(p)
    if _len(_sub(out[0], out[-1])) > _EPS:
        out.append(out[0])
    else:
        out[-1] = out[0]
    return out


def _pipe_rings(profile, path, up, closed_path):
    """`profile` (closed 2-D points, made counter-clockwise) carried along `path` by parallel-transport frames
    starting from `up` (the SDK's _pipe_rings)."""
    pts2 = [(float(x), float(y)) for x, y in profile]
    area = sum(pts2[i][0] * pts2[(i + 1) % len(pts2)][1] - pts2[(i + 1) % len(pts2)][0] * pts2[i][1]
               for i in range(len(pts2)))
    if area < 0:
        pts2 = pts2[::-1]
    path = _dedupe([_v3(p) for p in path])
    if closed_path and _len(_sub(path[0], path[-1])) > _EPS:
        path.append(path[0])
    n = len(path)
    tans = [_unit(_sub(path[1], path[0]) if i == 0 else _sub(path[-1], path[-2]) if i == n - 1
                  else _sub(path[i + 1], path[i - 1])) for i in range(n)]
    upv = _unit(_v3(up))
    if abs(_dot(upv, tans[0])) > 0.95:
        upv = (0.0, 1.0, 0.0) if abs(tans[0][1]) < 0.95 else (1.0, 0.0, 0.0)
    nn = _cross(upv, tans[0])
    if _len(nn) <= _EPS:
        nn = _cross((0.0, 0.0, 1.0), tans[0])
    normals = [_unit(nn)]
    binormals = [_unit(_cross(tans[0], normals[0]))]
    for i in range(1, n):
        t = tans[i]
        m = _sub(normals[-1], _mul(t, _dot(normals[-1], t)))
        if _len(m) <= _EPS:
            m = _cross(binormals[-1], t)
        if _len(m) <= _EPS:
            m = _cross((0.0, 1.0, 0.0) if abs(t[1]) < 0.95 else (1.0, 0.0, 0.0), t)
        normals.append(_unit(m))
        binormals.append(_unit(_cross(t, normals[-1])))
    if closed_path:
        normals[-1], binormals[-1] = normals[0], binormals[0]
    return [[_add(p, _add(_mul(normals[i], x), _mul(binormals[i], y))) for x, y in pts2]
            for i, p in enumerate(path)]


def _ring_island(rings, closed, caps, flip=False, tag="t"):
    """Quads between consecutive rings (+ n-gon caps on an open run); a closed run repeats its first ring last.
    Built in MeshCoder's frame (`_m`), oriented outward (signed volume), handed back by `_finish`."""
    import bpy
    _begin()
    m = len(rings[0])
    nr = len(rings) - 1 if closed else len(rings)
    verts = [p for r in rings[:nr] for p in r]
    faces = []
    for i in range(nr if closed else nr - 1):
        j = (i + 1) % nr
        for k in range(m):
            k2 = (k + 1) % m
            faces.append((i * m + k, i * m + k2, j * m + k2, j * m + k))
    if caps and not closed:
        faces.append(tuple(reversed(range(m))))
        faces.append(tuple((nr - 1) * m + k for k in range(m)))
    if caps or closed:       # a closed solid: make it outward (the profile / section winding is the source's)
        vol = 0.0
        for f in faces:
            a = verts[f[0]]
            for q in range(1, len(f) - 1):
                vol += _dot(a, _cross(verts[f[q]], verts[f[q + 1]]))
        if vol < 0:
            faces = [tuple(reversed(f)) for f in faces]
    if flip:
        faces = [tuple(reversed(f)) for f in faces]
    n = _nm(tag)
    me = bpy.data.meshes.new(n)
    me.from_pydata([_m(p) for p in verts], [], faces)
    me.update()
    ob = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(ob)
    return n


def _tube_args(points, radius=None, resolution=16, fill_caps=True, samples=12, closed=False,
               spline="catmull_rom", corner="fillet", corner_radius=0.0, corner_segments=8, profile=None,
               up=(0.0, 0.0, 1.0)):
    """The signature the path form of `tube` binds."""


def _real(c):
    """A plain or numpy real number (numpy float32 is not a `float`)."""
    if isinstance(c, bool):
        return False
    if _num(c):
        return True
    return type(c).__module__ == "numpy" and getattr(c, "shape", None) == () and hasattr(c, "__float__")


def _seq(x):
    return isinstance(x, (list, tuple)) or (type(x).__module__ == "numpy" and getattr(x, "ndim", 0) >= 1)


def _is_point(x):
    if type(x).__name__ == "Vector" and hasattr(x, "to_tuple"):
        # a path may list mathutils Vectors (data-API scripts' curve points); inside Blender the
        # type's __module__ is 'builtins', so the class name + API decide
        x = tuple(x)
    return _seq(x) and 2 <= len(x) <= 3 and all(_real(c) for c in x)


def _is_path(x):
    """A list of 2-D / 3-D points (the path form of `tube`)"""
    return _seq(x) and len(x) >= 2 and all(_is_point(p) for p in x)


def tube(*args, **kw):
    """tube(start, end, radius, resolution=12, fill_caps=True) : a straight tube from `start` to `end` (_asm.tube, unchanged)."""
    first = args[0] if args else kw.get("points", kw.get("start"))
    if not _is_path(first):
        from . import asm as _asm
        return _asm.tube(*args, **kw)
    a = _bound(_tube_args, args, kw)
    if a is None:
        raise TypeError("pf.shape.tube(points, radius, ...): bad arguments")
    sp = str(a["spline"]).lower().replace("-", "_")
    closed = bool(a["closed"])
    if sp in ("catmull_rom", "catmullrom"):
        path = _catmull_rom(a["points"], a["samples"], closed)
    elif sp in ("bezier", "cubic_bezier"):
        path = _bezier_chain(a["points"], a["samples"])
    elif sp == "linear":
        path = _polyline(a["points"], closed, str(a["corner"]).lower(), float(a["corner_radius"]),
                         int(a["corner_segments"]))
    else:
        raise ValueError(f"pf.shape.tube: unknown spline {a['spline']!r}")
    profile = a["profile"]
    if profile is None:
        if a["radius"] is None:
            raise TypeError("pf.shape.tube: radius or profile")
        r, k = float(a["radius"]), int(a["resolution"])
        profile = [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]
    rings = _pipe_rings(profile, path, a["up"], closed)
    return _finish(_ring_island(rings, closed, bool(a["fill_caps"]) and not closed))


def _as_section(s):
    """A loft section: a pf.shape curve as it is; a closed list of 3-D points as its polyline."""
    if _spec_of(s) is None and isinstance(s, (list, tuple)) and len(s) >= 3 and all(_is_point(p) for p in s):
        return Spec("bezier", points=[_v3(p) for p in s], handles="V", radius=None, closed=True, center=False)
    return s


def _section_points(s):
    sp = _spec_of(s)
    if sp is None or sp.kind != "bezier" or str(sp.a["handles"]).upper() != "V" or not sp.a["closed"] or sp.ops:
        raise TypeError("pf.shape.loft(smooth=True): sections must be closed polylines (lists of 3-D points)")
    pts = _dedupe([_v3(p) for p in sp.a["points"]])
    if len(pts) >= 2 and _len(_sub(pts[0], pts[-1])) <= _EPS:
        pts.pop()
    return pts


def _bspline_basis(knots, p, x):
    """All degree-p B-spline basis values at x (clamped knots), Cox-de Boor."""
    nk = len(knots)
    N = [0.0] * (nk - 1)
    if x >= knots[-1]:
        i = nk - p - 2
        while knots[i] == knots[i + 1]:
            i -= 1
        N[i] = 1.0
    else:
        for i in range(nk - 1):
            if knots[i] <= x < knots[i + 1]:
                N[i] = 1.0
                break
    for d in range(1, p + 1):
        M = []
        for i in range(nk - 1 - d):
            a = 0.0 if knots[i + d] == knots[i] else (x - knots[i]) / (knots[i + d] - knots[i]) * N[i]
            b = 0.0 if knots[i + d + 1] == knots[i + 1] else \
                (knots[i + d + 1] - x) / (knots[i + d + 1] - knots[i + 1]) * N[i + 1]
            M.append(a + b)
        N = M
    return N[:nk - p - 1]


def _smooth_loft(sections, fill_caps=False, flip=False, thickness=None, samples=8):
    import numpy as np
    secs = [_section_points(s) for s in sections]
    n, k = len(secs), len(secs[0])
    if n < 2 or any(len(s) != k for s in secs):
        raise ValueError("pf.shape.loft(smooth=True): at least two sections, all with the same number of points")
    P = np.array(secs, dtype=float)                          # (n, k, 3)
    steps = max(1, int(samples))
    ts = [i / ((n - 1) * steps) for i in range((n - 1) * steps + 1)]
    if n == 2:
        rings = [P[0] + (P[1] - P[0]) * t for t in ts]
    else:
        p = min(3, n - 1)
        spans = n - p
        knots = [0.0] * (p + 1) + [j / spans for j in range(1, spans)] + [1.0] * (p + 1)
        A = np.array([_bspline_basis(knots, p, i / (n - 1)) for i in range(n)])
        C = np.linalg.solve(A, P.reshape(n, -1))                 # control points, every column at once
        Bm = np.array([_bspline_basis(knots, p, t) for t in ts])
        rings = list((Bm @ C).reshape(len(ts), k, 3))
    rings = [[tuple(float(c) for c in q) for q in r] for r in rings]
    nm = _ring_island(rings, False, bool(fill_caps), flip=bool(flip), tag="l")
    if thickness is not None:
        B().solidify(nm, float(thickness))
    return _finish(nm)


def rounded_rect_points(width, height, radius, segments=6):
    """The closed outline of a `width` x `height` rectangle centred on the origin with corners rounded by `radius` (each quarter arc `segments` steps), counter-clockwise from (w/2 - r, -h/2): loft sections / tube profiles ('s rounded_rect_profile"""
    w, h, r = float(width), float(height), float(radius)
    segments = max(1, int(segments))
    hw, hh = w / 2, h / 2
    if r <= 1e-12:
        return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    def arc(cx, cy, a0, a1):
        return [(cx + r * math.cos(a0 + (a1 - a0) * i / segments), cy + r * math.sin(a0 + (a1 - a0) * i / segments))
                for i in range(segments + 1)]
    pts = arc(hw - r, -hh + r, -math.pi / 2, 0.0)
    pts += arc(hw - r, hh - r, 0.0, math.pi / 2)[1:]
    pts += arc(-hw + r, hh - r, math.pi / 2, math.pi)[1:]
    pts += arc(-hw + r, -hh + r, math.pi, 1.5 * math.pi)[1:]
    return pts


def superellipse_points(width, height, exponent=2.6, segments=48):
    """|x/a|^n + |y/b|^n = 1 (a, b = half the width, height) at `segments` angles: loft sections / tube profiles ('s superellipse_profile"""
    a, b, q = float(width) / 2, float(height) / 2, 2.0 / float(exponent)
    segments = max(12, int(segments))
    out = []
    for i in range(segments):
        t = 2 * math.pi * i / segments
        c, s_ = math.cos(t), math.sin(t)
        out.append((math.copysign(a * abs(c) ** q, c), math.copysign(b * abs(s_) ** q, s_)))
    return out


def spline_points(points, samples=12, closed=False, spline="catmull_rom"):
    """Points along the curve through 2-D / 3-D `points` (centripetal Catmull-Rom, or a chained cubic Bezier):
    the path a `tube` sweeps along, as data."""
    dim = len(points[0])
    if str(spline).lower().replace("-", "_") in ("bezier", "cubic_bezier"):
        out = _bezier_chain(points, samples)
    else:
        out = _catmull_rom(points, samples, closed)
    return [tuple(p[:dim]) for p in out]


def fill(curve, thickness=None):
    """Grid-fill a closed curve (MeshCoder's fill_grid), then solidify."""
    s = _spec_of(curve)
    if s is None:
        raise TypeError("pf.shape.fill: a pf.shape curve is required")
    _begin()
    n = _realize(s, world=True, consumer="gf.fill_grid")
    B().fill_grid(n, None if thickness is None else float(thickness))
    return _finish(n)


def _mesh_island(x, fn):
    _begin()
    n = _obj_of(x)
    fn(n)
    return _finish(n)


def bevel(x, width, segments=8):
    """Bevel a value in its own frame; on a curve, round its corners (a POLY curve results)."""
    s = _spec_of(x)
    if s is not None:
        return s.with_op(("bevel", float(width), int(segments)))
    return _mesh_island(x, lambda n: B().bevel(n, float(width), int(segments)))


def subsurf(x, levels, simple=False):
    s = _spec_of(x)
    if s is not None:
        return s.with_op(("subsurf", int(levels), bool(simple)))
    return _mesh_island(x, lambda n: B().subsurf(n, int(levels), bool(simple)))


def shell(x, thickness, offset=-1):
    """Solidify (MeshCoder's solidify: rotation / scale applied first)."""
    return _mesh_island(x, lambda n: B().solidify(n, float(thickness), offset))


def mesh(vertices, faces):
    """A mesh from explicit vertices and faces -- Blender's `from_pydata`, exactly (no merge, no validation)."""
    import bpy
    _begin()
    n = _nm("m")
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(float(c) for c in v) for v in vertices], [],
                   [tuple(int(i) for i in f) for f in faces])
    me.update()
    ob = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(ob)
    _, Ci4 = _mats()
    ob.matrix_world = Ci4            # islands live in MeshCoder's frame: _finish maps C4 @ Ci4 = identity
    return _finish(n)


def bend(x, angle, origin=(0, 0, 0), rotation=(0, 0, 0), axis="Z"):
    """Simple Deform BEND by `angle` (radians) about `axis` of the frame at origin / rotation."""
    return _mesh_island(x, lambda n: B().add_simple_deform_modifier(
        n, mode="BEND", angle=float(angle) / math.pi, origin=_m(origin), rotation=_q(rotation), axis=axis))


def taper(x, factor, origin=(0, 0, 0), rotation=(0, 0, 0), axis="Z"):
    """Simple Deform TAPER by `factor` along `axis` of the frame at origin / rotation."""
    return _mesh_island(x, lambda n: B().add_simple_deform_modifier(
        n, mode="TAPER", angle=float(factor) / math.pi, origin=_m(origin), rotation=_q(rotation), axis=axis))


def curve_deform(x, curve, origin=(0, 0, 0), rotation=(0, 0, 0), axis="POS_X"):
    """Curve modifier: deform x along `curve` (placed at origin / rotation)."""
    s = _spec_of(curve)
    if s is None:
        raise TypeError("pf.shape.curve_deform: a pf.shape curve is required")

    def fn(n):
        cn = _realize(s, world=True, consumer="gf.curve_deform")
        B().add_curve_modifier_to_object(n, cn, origin=_m(origin), rotation=_q(rotation), axis=axis)
    return _mesh_island(x, fn)


# ------------------------------------------------------------------ GN steps with provenance
def _array_args(instance, count, start=None, delta=None):
    """The signature `array` binds a call to."""


def array(*args, **kw):
    """array(instance, count, start, delta): 's call, made exactly as written."""
    from . import asm as _asm
    a = _bound(_array_args, args, kw)
    if a is not None and a["start"] is None:
        if a["delta"] is None:
            raise TypeError("pf.shape.array(instance, count, delta=(dx, dy, dz))")
        g = _asm.array(a["instance"], a["count"], (0, 0, 0), a["delta"])
    else:
        g = _asm.array(*args, **kw)
        if a is None or _vec(a["start"]) != (0, 0, 0):
            return g
    if _num(a["count"]) and _vec(a["delta"]) is not None:
        _prov(g, ("array", a["instance"], a["count"], a["delta"]))
    return g


def _assembly_args(parts, shade_smooth=False):
    """The signature `assembly` binds a call to."""


def assembly(*args, **kw):
    """assembly(parts, shade_smooth=False): 's call, made exactly as written"""
    from . import asm as _asm
    g = _asm.assembly(*args, **kw)
    a = _bound(_assembly_args, args, kw)
    if a is None or not isinstance(a["parts"], (list, tuple)) or a["shade_smooth"] is not False:
        return g
    parts = a["parts"]
    if g is not None and all(g is not p for p in parts):
        _prov(g, ("asm", [p for p in parts if p is not None]))
    return g


def weld(*args, **kw):
    """weld(geom, distance=1e-06): merge_by_distance, 's call made exactly as written"""
    from . import asm as _asm
    g = _asm.weld(*args, **kw)
    a = _bound(_asm.weld, args, kw)
    rec = _prov_of(a["geom"]) if a is not None else None
    if rec is not None and rec[0] == "asm" and _num(a["distance"]):
        _prov(g, ("join", rec[1], a["distance"]))
    return g


def _cut_args(body, tools, solver="EXACT"):
    """The signature `cut` binds a call to."""


def cut(*args, **kw):
    """cut(body, tools, solver="EXACT")."""
    from . import cad as _cad
    a = _bound(_cut_args, args, kw)
    if a is None or not (isinstance(a["solver"], str) and a["solver"] == "FLOAT"):
        return _cad.cut(*args, **kw)
    body, tools = a["body"], a["tools"]
    tl = list(tools) if isinstance(tools, (list, tuple)) else [tools]
    if not any(_prov_of(t) is not None or _is_island(t) for t in [body] + tl):
        return _cad.cut(*args, **kw)
    _begin()
    ob = _obj_of(body)
    for t in tl:
        B().boolean_operation(ob, _obj_of(t), operation="DIFFERENCE", solver_mode="FLOAT")
    return _finish(ob)


# names a program sees as pf.shape.*: reused (dispatching) and new
REUSED = ("box", "cylinder", "cone", "sphere", "torus", "circle", "arc", "sweep", "revolve", "array",
          "assembly", "weld", "cut", "tube")
NEW = ("bezier", "rect", "ngon", "oval", "wave", "spiral", "loft", "fill", "bevel", "subsurf", "shell",
       "bend", "taper", "curve_deform", "rounded_rect_points", "superellipse_points", "spline_points")


def install():
    """Bind these helpers into pf.shape (gf_ns._GF_SHAPE) in this process (tests / pilots,
    before pf.shape imports them itself)."""
    from . import gf_ns
    g = globals()
    for k in REUSED + NEW:
        setattr(gf_ns._GF_SHAPE, k, g[k])


# ------------------------------------------------------------------ canonical bridge order
LOFT_ORDER = "canonical-2026-10-27"     # mc.loft's bridged mesh is rebuilt in this order (geofunc_rt/mc.py only)
# hidden attributes the rebuild does not carry: the topology (from_pydata makes it again) and the selection / hide flags;
# UV maps' own selection / pin layers likewise (every other attribute is carried or refused)
_CANON_DROP = frozenset((".edge_verts", ".corner_vert", ".corner_edge", ".select_vert", ".select_edge", ".select_poly",
                         ".hide_vert", ".hide_edge", ".hide_poly"))
_CANON_DROP_UV = (".vs.", ".es.", ".pn.")


def _canon_order(name):
    """Rebuild the bridged mesh of object `name` in a canonical element order."""
    import bpy
    import numpy as np
    me = bpy.data.objects[name].data
    nv, nf, nl, ne = len(me.vertices), len(me.polygons), len(me.loops), len(me.edges)
    if nv == 0:
        return
    co = np.empty(nv * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vperm = np.lexsort((np.arange(nv), co[:, 2], co[:, 1], co[:, 0]))        # new -> old
    vnew = np.empty(nv, dtype=np.int64)
    vnew[vperm] = np.arange(nv)                                               # old -> new
    lv = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    st = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_start", st)
    tt = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_total", tt)
    ev = np.empty(ne * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = vnew[ev.reshape(-1, 2)]
    faces = []
    for p in range(nf):
        ids = vnew[lv[st[p]:st[p] + tt[p]]].tolist()
        k = ids.index(min(ids))
        faces.append((tuple(ids[k:] + ids[:k]), p, ids))        # sort key: from the lowest vertex; corners: as made
    faces.sort()
    fkeys = set()
    for f, _p, _k in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            fkeys.add((min(a, b), max(a, b)))
    ekey = [(int(min(a, b)), int(max(a, b))) for a, b in ev]
    loose = sorted({k for k in ekey if k not in fkeys})
    uv_names = [u.name for u in me.uv_layers]
    kinds = {"FLOAT": ("value", 1, np.float64), "INT": ("value", 1, np.int64), "BOOLEAN": ("value", 1, bool),
             "INT8": ("value", 1, np.int64), "FLOAT_VECTOR": ("vector", 3, np.float64),
             "FLOAT2": ("vector", 2, np.float64), "INT32_2D": ("value", 2, np.int64),
             "FLOAT_COLOR": ("color", 4, np.float64), "BYTE_COLOR": ("color", 4, np.float64),
             "QUATERNION": ("value", 4, np.float64)}
    sizes = {"POINT": nv, "EDGE": ne, "FACE": nf, "CORNER": nl}
    ob = bpy.data.objects[name]
    bad = []
    if len(ob.vertex_groups):
        bad.append(f"{len(ob.vertex_groups)} vertex groups")
    if me.shape_keys is not None:
        bad.append("shape keys")
    if not fkeys <= set(ekey):
        bad.append(f"{len(fkeys - set(ekey))} face edges without a mesh edge")
    if len(set(ekey)) != len(ekey):
        bad.append(f"{len(ekey) - len(set(ekey))} duplicate mesh edges")
    saved = []
    for at in me.attributes:
        if at.name == "position" or at.name in _CANON_DROP or at.name.startswith(_CANON_DROP_UV):
            continue
        if at.name.startswith(".") or at.data_type not in kinds or at.domain not in sizes:
            bad.append(f"attribute {at.name!r} ({at.domain} {at.data_type})")
            continue
        prop, w, dt = kinds[at.data_type]
        buf = np.empty(sizes[at.domain] * w, dtype=dt)
        at.data.foreach_get(prop, buf)
        saved.append((at.name, at.domain, at.data_type, prop, w, buf.reshape(sizes[at.domain], w)))
    if bad:
        raise RuntimeError("gf.loft: the canonical element order cannot carry " + ", ".join(bad) +
                           f" ({_names.PKG}/mc.py _canon_order refuses rather than drop data)")
    me.clear_geometry()
    me.from_pydata(co[vperm].tolist(), loose, [f[2] for f in faces], shade_flat=False)
    order_f = [p for _f, p, _ids in faces]
    corner_idx = np.concatenate([np.arange(st[p], st[p] + tt[p]) for _f, p, _ids in faces]) if faces \
        else np.zeros(0, dtype=np.int64)
    ne2 = len(me.edges)
    ev2 = np.empty(ne2 * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev2)
    pos = {}
    for i, k in enumerate(ekey):
        pos.setdefault(k, i)
    edge_idx = np.array([pos[(int(min(a, b)), int(max(a, b)))] for a, b in ev2.reshape(-1, 2)],
                        dtype=np.int64)
    for nm, dom, dtyp, prop, w, arr in saved:
        idx = {"POINT": vperm, "FACE": np.asarray(order_f, dtype=np.int64), "CORNER": corner_idx,
               "EDGE": edge_idx}[dom]
        new = arr[idx] if len(idx) else arr[:0]
        if dom == "CORNER" and nm in uv_names:
            layer = me.uv_layers.get(nm) or me.uv_layers.new(name=nm)
            layer.data.foreach_set("uv", new.ravel())
            continue
        at = me.attributes.get(nm) or me.attributes.new(nm, dtyp, dom)
        at.data.foreach_set(prop, new.ravel())
    me.update()
