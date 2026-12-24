"""`gf` -- the GeoFunc namespace at run time (spec 4.1).  Runs under Blender's bundled Python: module level
imports only stdlib, procfunc and the runtime's pf-layer modules (which import nothing else).

The module's PUBLIC globals are exactly the registry words and the namespaces x / ops / v0 / gn / sel / tex (V3
checks it); everything else is `_`-private.  Executor hooks live in geofunc_rt/gf_exec.py (install, reset,
prelude_line, entry_mode, run_entry); a text may reach only registry.gf_attr_allowed(spell, layer), never dir(gf).
`gf.gn` forwards to pf.nodes + registry.GN_EXTRA + registry.GN_PROCFUNC only (no blanket procfunc fallback).
"""
import importlib as _importlib
import math as _math
import numbers as _numbers
import sys as _sys
import types as _types

from . import _core as _procfunc
from ._core.nodes import types as _t

from . import modpin as _modpin
from . import registry as _R
from . import units as _units
from . import _names

if _names.CORE not in _sys.modules:
    raise ImportError(f"{_names.GF_NS} runs on the geofunc core only ({_names.mod('runtime')}.select_core first): the procfunc "
                      "layer of the older profiles is not part of this runtime -- they run on the runtime package they were made with")

_SHAPE_FROM = (
    ("cad", ("ARC_RES_FULL", "CIRCLE_RES", "MIN_ARC_RES", "WELD", "arc", "circle", "cut", "face", "intersect", "lathe",
             "line", "polygon", "prism", "revolve", "rounded_rect", "solid", "superellipse", "union")),
    ("asm", ("B", "array", "assembly", "box", "cone", "cylinder", "flip", "hollow_box", "hull", "instances", "legs_grid",
             "lower", "part", "place", "prim", "ring", "sphere", "stack_line", "sweep", "torus", "tube", "tube_bezier",
             "weld")),
    ("mc", ("arc", "array", "assembly", "box", "circle", "cone", "cut", "cylinder", "revolve", "sphere", "sweep", "torus",
            "tube", "weld", "bend", "bevel", "bezier", "curve_deform", "fill", "loft", "ngon", "oval", "rect", "shell",
            "spiral", "subsurf", "taper", "wave", "rounded_rect_points", "spline_points", "superellipse_points",
            "mesh")),
)


def _build_shape():
    """the geofunc dispatch table (the old pf.shape module's role): a module object holding the layer functions under 's names"""
    m = _types.ModuleType(_names.SHAPE, f"geofunc dispatch table: the pf_shape names over {_names.PKG}/{{cad,asm,mc}}")
    for mod, names in _SHAPE_FROM:
        src = _importlib.import_module(_names.mod(mod))
        for n in names:
            setattr(m, n, getattr(src, n))
    m.__all__ = sorted({n for _m, ns in _SHAPE_FROM for n in ns})
    return m


class _NoBridge(_types.ModuleType):
    """gf.x: the imperative bridge of the older profiles (, the frozen v0 bridge) -- never in a gf-1 namespace (registry: gf4 has no bridges)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AttributeError(f"gf.x.{name}: gf.x (an imperative bridge of older program forms) is not part of "
                             "the language")


from . import mc as _mc  # noqa: E402
_GF_SHAPE = _shape = _build_shape()
x = _NoBridge("gf.x")                # -> gf.x (the older profiles' bridge: unavailable here)
ops = _procfunc.ops
_nodes = _procfunc.nodes
v0 = _shape              # -> gf.v0  (the geofunc dispatch table: pf.shape's names over the geofunc layer)

_LAYER_GF = _names.LAYER        # the importable layer modules, one list (_names)


def _layer(name):
    """the pf-layer module `name` ('cad' | 'asm' | 'mc' | 'mc_bpylib' | 'shape'): the geofunc layer geofunc_rt/<name>
    ('shape': the dispatch table _GF_SHAPE) -- the procfunc process's pf_<name> modules are not part of this runtime.
    Every runtime / word / edge_ops call site of the pf layer goes through here."""
    if name == "shape":
        return _shape
    return _importlib.import_module(_LAYER_GF[name])


# ------------------------------------------------------------------------------------------------ gf.gn
class _Facade(_types.ModuleType):
    """attribute access: `extra` names first, then the node-option modules (`mods`, registry GN_NODE_OPTIONS),
    then `target` (pf.nodes); nothing else (no procfunc fallback)"""

    def __init__(self, name, target, extra, mods=None):
        super().__init__(name)
        self._target, self._extra, self._mods = target, dict(extra), dict(mods or {})

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self._extra:
            return _facade_value(self._extra[name])
        if name in self._mods:
            return _facade_value(self._mods[name])
        try:
            v = getattr(self._target, name)
        except AttributeError:
            raise AttributeError(f"gf.gn has no {name!r} (pf.nodes + registry.GN_EXTRA / GN_PROCFUNC)") from None
        return _facade_value(v)

    def __dir__(self):
        return sorted(set(self._extra) | set(self._mods) | set(dir(self._target)))


# exact Blender node OPTIONS the procfunc 0.35.1 binding has
# no parameter for (registry GN_NODE_OPTIONS).  `gf.gn.<mod>` of such a module is a _GnModule: the optioned names are
# the functions below, every other attribute IS the backend module's own (gf.gn.geo.<other> is pf.nodes.geo.<other>);
# an option at its registry default calls the backend's binding itself (Class A: the v0 graph).
class _GnModule(_types.ModuleType):
    """gf.gn.<mod> with node options: `over` names first, then `target` (the backend's module)"""

    def __init__(self, name, target, over):
        super().__init__(name)
        self._target, self._over = target, dict(over)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self._over:
            return self._over[name]
        try:
            return getattr(self._target, name)
        except AttributeError:
            raise AttributeError(f"{self.__name__} has no {name!r}") from None

    def __dir__(self):
        return sorted(set(self._over) | set(dir(self._target)))


def _opt_input_normal(base):
    """gf.gn.geo.input_normal(*, legacy_corner_normals=True) over `base` (the backend's own binding): True (default, written or not) = base() -- the v0 node, legacy normals (the executor's shim)"""
    def input_normal(*, legacy_corner_normals=True):
        if _flag("gn.geo.input_normal", "legacy_corner_normals", legacy_corner_normals):
            return base()
        from .words import field as _field
        return _field.input_normal_50()
    input_normal.__name__ = "input_normal"
    input_normal.__qualname__ = "gf.gn.geo.input_normal"
    input_normal.__doc__ = (f"{_opt_input_normal.__doc__}\n\n(the backend binding: "
                            f"{getattr(base, '__module__', '?')}.{getattr(base, '__name__', '?')})")
    input_normal._gf_base = base
    return input_normal


_GN_OPTION_IMPLS = {("geo", "input_normal"): _opt_input_normal}
assert set(_GN_OPTION_IMPLS) == {tuple(k.split(".")) for k in _R.GN_NODE_OPTIONS}, \
    "gf_ns: _GN_OPTION_IMPLS != registry.GN_NODE_OPTIONS"


def _gn_option_modules(target):
    """{mod: _GnModule over target.<mod>} for every module registry.GN_NODE_OPTIONS names (target: procfunc.nodes or
    geofunc_rt/gn_v0)"""
    out = {}
    for (mod, name), make in sorted(_GN_OPTION_IMPLS.items()):
        tm = getattr(target, mod)
        over = dict(out[mod]._over) if mod in out else {}
        over[name] = make(getattr(tm, name))
        out[mod] = _GnModule(f"gf.gn.{mod}", tm, over)
    return out


_GN_EXTRA = {
    "fn": _nodes.node_function,
    "Vector": _procfunc.Vector, "Euler": _procfunc.Euler, "Color": getattr(_procfunc, "Color", None),
}
_GN_EXTRA.update({_n: getattr(_procfunc, _n) for _n in _R.GN_PROCFUNC})
_GN_TYPE_NAMES = {
    "Node": _procfunc.ProcNode, "Value": _t.SocketOrVal, "Mesh": _procfunc.MeshObject,
    "Curve": _procfunc.CurveObject, "Volume": _procfunc.VolumeObject, "PointCloud": _procfunc.PointCloudObject,
    "Instances": _t.Instances,
}
assert not set(_GN_TYPE_NAMES) & set(_GN_EXTRA), "gf_ns: a geofunc type name shadows a gf.gn name"
_GN_EXTRA.update(_GN_TYPE_NAMES)
assert set(_GN_EXTRA) == set(_R.GN_EXTRA) | set(_R.GN_PROCFUNC), "gf_ns: _GN_EXTRA != registry.GN_EXTRA"
gn = _Facade("gf.gn", _nodes, _GN_EXTRA, _gn_option_modules(_nodes))


# ------------------------------------------------------------------------------------------------ stubs
def _stub(word):
    w = _R.WORDS[word]

    def f(*a, **k):
        if w.hold:
            raise NotImplementedError(f"gf.{word}: held out of training text (registry hold: {w.hold}); not bound in "
                                      f"the static namespace -- {w.milestone}")
        raise NotImplementedError(f"gf.{word}: status {w.status}, spelling {w.stage}; not in the v0 runtime yet "
                                  f"-- {w.milestone}")
    f.__name__ = word
    f.__qualname__ = f"gf.{word}"
    f.__doc__ = f"gf.{word}({w.signature}) -- stub ({w.milestone})"
    return f


def _sel_stub(name):
    def f(*a, **k):
        raise NotImplementedError(f"gf.sel.{name}: selectors are served by the gf runtime ({_names.PKG}/edge_ops.py), not by this static namespace")
    f.__name__ = name
    return f


sel = _types.SimpleNamespace(**{n: _sel_stub(n) for n in _R.SELECTORS})


class _TexStub(_types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _stub("tex")


tex = _TexStub("gf.tex")


# ------------------------------------------------------------------------------------------------ wrappers
class _Unset:
    def __repr__(self):
        return "<unset>"


_U = _Unset()


def _given(**kw):
    return {k: v for k, v in kw.items() if v is not _U}


def _no(word, **feat):
    for k, v in feat.items():
        if v is not _U:
            w = _R.WORDS[word]
            st = w.features.get(k, ("N", w.stage))
            raise NotImplementedError(f"gf.{word}({k}=): spelling {st[1]} feature, not in the v0 runtime yet "
                                      f"-- {w.milestone or _R.M11}")


def _num(v):
    return isinstance(v, _numbers.Real) and not isinstance(v, bool)


def _socket(v):
    return isinstance(v, _t.ProcNode)


def _zero_vec(v, lengths=(2, 3)):
    """a tuple / list of numbers, all 0 (by value: G5), of one of `lengths`"""
    return isinstance(v, (tuple, list)) and len(v) in lengths and all(_num(c) and c == 0 for c in v)


def _flag(word, name, v):
    """a bool (or the ints 0 / 1) -> bool, else TypeError"""
    if isinstance(v, bool):
        return v
    if isinstance(v, _numbers.Integral) and v in (0, 1):
        return bool(v)
    raise TypeError(f"gf.{word}({name}=): True or False, got {v!r}")


def _real(word, name, v, lo=None):
    """a finite number (>= lo when given) -> float; a procfunc socket passes through"""
    if _socket(v):
        return v
    if not _num(v):
        raise TypeError(f"gf.{word}({name}=): a number, got {type(v).__name__}")
    f = float(v)
    if not _math.isfinite(f) or (lo is not None and f < lo):
        raise ValueError(f"gf.{word}({name}=): {v!r} must be finite" + ("" if lo is None else f" and >= {lo}"))
    return f


def _count(word, name, v, lo=1):
    if _socket(v):
        return v
    if isinstance(v, bool) or not isinstance(v, _numbers.Integral):
        raise TypeError(f"gf.{word}({name}=): an integer, got {v!r}")
    if v < lo:
        raise ValueError(f"gf.{word}({name}=): {v!r} must be >= {lo}")
    return int(v)


def _vec3(word, name, v):
    if _socket(v):
        return v
    if not (isinstance(v, (tuple, list)) or type(v).__name__ == "Vector") or len(v) != 3:
        raise TypeError(f"gf.{word}({name}=): 3 numbers, got {v!r}")
    return tuple(_real(word, name, c) for c in v)


def _node(node_type, inputs, attrs=None):
    """one Blender node with the inputs / properties given ( lowerings: every input the node reads is written"""
    return _t.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=dict(attrs or {}))


def _matrix_node(M):
    """Combine Matrix with all 16 entries (M[i][j] = row i, column j)"""
    return _node("FunctionNodeCombineMatrix", {f"Column {j + 1} Row {i + 1}": float(M[i][j])
                                               for j in range(4) for i in range(4)})


def _by_matrix(g, mat):
    """Transform Geometry in Matrix mode (procfunc writes the 4.2 attr `mode`"""
    return _node("GeometryNodeTransform", {"Geometry": g, "Transform": mat}, {"mode": "MATRIX"})


def _curve_value(v, word, what):
    """one GN curve value (the GN lowerings of sweep(radius=) / instances(path=) / round_corners(mode='radius')): a
    list of CAD pieces or a MeshCoder curve Spec has no single GN curve form here -> TypeError"""
    if isinstance(v, (list, tuple)):
        raise TypeError(f"gf.{word}: {what} must be ONE curve value, not a list of {len(v)} pieces (a CAD profile "
                        "list; a point list is a different form)")
    sp = _mc._spec_of(v)
    if isinstance(v, _mc.Spec) or (sp is not None and _mc._mc_spec(sp)):
        raise TypeError(f"gf.{word}: {what} is a MeshCoder {(sp or v).kind} curve, which has no GN curve form on "
                        "this route")
    return v


_PROFILES = {}           # id(value) -> (value, kind, args, kwargs): fresh 2-D profiles a later place() may lift to 3-D
_NGON2D = {}             # id(Spec) -> Spec: ngon values placed in the sketch plane by at= / angle=: never a
#                          sweep / lathe profile (MeshCoder draws a profile unplaced), never placed again


def _remember(v, kind, args, kw):
    _PROFILES[id(v)] = (v, kind, args, kw)
    return v


def _fresh_profile(v):
    e = _PROFILES.get(id(v))
    return e if e is not None and e[0] is v else None


def _ngon2d(v):
    e = _NGON2D.get(id(v))
    return e is not None and e is v


def _no_ngon2d(word, v, what="profile"):
    if _ngon2d(v):
        raise TypeError(f"gf.{word}: this gf.ngon is placed in the sketch plane (at= / angle=); MeshCoder draws a "
                        f"{what} in the path's own frame and ignores that placement -- write the {what} unplaced")


def circle(r, *, at=_U, segments=_U):
    """2-D circle (.circle via the pf.shape dispatcher's 2-D branch)."""
    kw = _given(at=at)
    if segments is not _U:
        kw["resolution"] = segments
    return _remember(_shape.circle(r, **kw), "circle", (r,), kw)


def arc(r, start, sweep, *, at=_U):
    if isinstance(r, (list, tuple)):
        raise TypeError("gf.arc is the centre form arc(r, start, sweep); a three-point MC arc is gf.v0.arc")
    return _shape.arc(r, start, sweep, **_given(at=at))


def rect(w, h, *, at=_U, radius=0, angle=_U):
    """the CAD rectangle (.rounded_rect: four lines [+ four quarter arcs], centred on `at`)."""
    a = 0.0 if angle is _U else angle
    if _num(a) and a == 0:
        return _shape.rounded_rect(w, h, radius, **_given(at=at))
    cx, cy = (tuple(at) + (0.0, 0.0))[:2] if at is not _U else (0.0, 0.0)
    if _num(radius) and radius == 0:
        ca, sa = _math.cos(a), _math.sin(a)
        hw, hd = w / 2.0, h / 2.0
        pts = [(cx + ca * x - sa * y, cy + sa * x + ca * y) for x, y in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))]
        return _shape.polygon(pts)
    return [_shape.place(p, translation=(cx, cy, 0.0), rotation=(0.0, 0.0, a)) for p in _shape.rounded_rect(w, h, radius)]


def ngon(n, r=_U, *, at=_U, angle=_U):
    """the MeshCoder regular polygon (.ngon Spec), first vertex at (0, r)."""
    kw = _given(radius=r)
    a = 0.0 if angle is _U else angle
    if (at is _U or _zero_vec(at, (2,))) and _num(a) and a == 0:
        return _remember(_shape.ngon(n, **kw), "ngon", (n,), kw)
    if at is not _U and not (isinstance(at, (tuple, list)) and len(at) == 2 and all(_num(c) for c in at)):
        raise TypeError("gf.ngon(at=): a 2-D point (x, y) in the sketch plane; a 3-D placement is "
                        "gf.place(gf.ngon(n, r), at=(x, y, z), rotation=...)")
    x0, y0 = (0.0, 0.0) if at is _U else (float(at[0]), float(at[1]))
    s = _shape.ngon(n, at=(x0, y0, 0.0), rotation=(0.0, 0.0, _real("ngon", "angle", a)), **kw)
    _NGON2D[id(s)] = s
    return s


def spiral(r=_U, dz=_U, turns=_U, *, direction=_U, at=_U, rotation=_U):
    return _shape.spiral(**_given(radius=r, dif_z=dz, turns=turns, direction=direction, at=at, rotation=rotation))


def qbezier(p0, p1, p2, *, segments=12):
    """GN Quadratic Bezier with an explicit resolution: the node call .tube_bezier makes."""
    def tup(v):
        return tuple(v) if isinstance(v, list) else v
    return _nodes.geo.curve_bezier(start=tup(p0), middle=tup(p1), end=tup(p2), resolution=segments)


def _axis_turn(g, axis):
    """the exact cyclic axis permutation of lathe(axis=) (registry.AXIS_PERMUTATION; Transform Geometry, Matrix mode)"""
    P = _R.AXIS_PERMUTATION[axis]
    return _by_matrix(g, _matrix_node([list(P[0]) + [0.0], list(P[1]) + [0.0], list(P[2]) + [0.0],
                                       [0.0, 0.0, 0.0, 1.0]]))


def _lathe_placed(g, axis, at, rotation):
    """lathe's axis permutation, then rotation= / at= through gf.place's own transform (.transform)"""
    if axis != "Z":
        g = _axis_turn(g, axis)
    kw = {}
    if at is not _U and not _zero_vec(at, (3,)):
        kw["translation"] = at
    if rotation is not _U and not _zero_vec(rotation, (3,)):
        kw["rotation"] = rotation
    return _shape.place(g, **kw) if kw else g



def _lathe_pieces_of(profile):
    """lathe.pieces: a non-empty list whose items are GN curves (gf.line / gf.arc /
    gf.circle) or non-empty lists of them (gf.polygon) -> the list, else None (points / MeshCoder routes)"""
    if not isinstance(profile, (list, tuple)) or not profile:
        return None

    def piece(e):
        if isinstance(e, (list, tuple)):
            return len(e) > 0 and all(_socket(x) for x in e)
        return _socket(e)
    return list(profile) if all(piece(e) for e in profile) else None


def _lathe_pieces_transform(pieces, R):
    """the joined pieces brought back to the sweep frame ((r, z) -> (r - R, -z), one Transform Geometry), cyclic splines
    reversed after the mirror (their winding stays v0's counter-clockwise sweep-frame circle)"""
    geo = _procfunc.nodes.geo
    _cad = _layer("cad")
    prof = geo.transform(geometry=geo.join_geometry(_cad.loops(pieces)), translation=(-R, 0.0, 0.0),
                         scale=(1.0, -1.0, 1.0))
    return [geo.reverse_curve(prof, selection=geo.input_spline_cyclic())]


def _lathe_num(v):
    return isinstance(v, _numbers.Real) and not isinstance(v, bool) and _math.isfinite(float(v))


def _lathe_vec3(v):
    return isinstance(v, (tuple, list)) and len(v) == 3 and all(_lathe_num(c) for c in v)


def _lathe_piece_v0(e, R):
    """lathe.pieces exact route: a FRESH CAD piece -- 's Curve Line (POINTS) / Arc (RADIUS, no centre, not inverted) / Circle (RADIUS) with literal inputs, at most moved by one translation-only Transform Geometry (._at of its at=) -- re-drawn in the sweep frame from those inputs: (r, z) -> (r - R, -z) in Python float64, the arc's start / sweep negated (v0's own pieces, point for point)"""
    from ._core import compute_graph as _cg
    _cad = _layer("cad")
    n = e.item() if hasattr(e, "item") else e
    tx = ty = 0.0
    if isinstance(n, _cg.ProceduralNode) and n.node_type == "GeometryNodeTransform":
        k = n.kwargs
        if (n.attrs or {}).get("mode", "COMPONENTS") != "COMPONENTS":
            return None
        t, rot, sc = k.get("Translation", (0, 0, 0)), k.get("Rotation", (0, 0, 0)), k.get("Scale", (1, 1, 1))
        if not (_lathe_vec3(t) and _lathe_vec3(rot) and _lathe_vec3(sc)) or any(c != 0 for c in rot) \
                or any(c != 1 for c in sc) or t[2] != 0:
            return None
        tx, ty = float(t[0]), float(t[1])
        n = k.get("Geometry")
    if not isinstance(n, _cg.ProceduralNode):
        return None
    k, mode = n.kwargs, (n.attrs or {}).get("mode")
    if n.node_type == "GeometryNodeCurvePrimitiveLine" and mode == "POINTS" and tx == 0 and ty == 0:
        s, f = k.get("Start"), k.get("End")
        if not (_lathe_vec3(s) and _lathe_vec3(f)) or s[2] != 0 or f[2] != 0:
            return None
        return _cad.line((float(s[0]) - R, 0.0 - float(s[1])), (float(f[0]) - R, 0.0 - float(f[1])))
    if n.node_type == "GeometryNodeCurveArc" and mode == "RADIUS":
        vals = [k.get(x) for x in ("Resolution", "Radius", "Start Angle", "Sweep Angle")]
        if not all(_lathe_num(v) for v in vals) or k.get("Connect Center", False) is not False \
                or k.get("Invert Arc", False) is not False:
            return None
        res, r, s, w = vals
        return _cad.arc(r, 0.0 - s, 0.0 - w, at=(tx - R, 0.0 - ty), resolution=res)
    if n.node_type == "GeometryNodeCurvePrimitiveCircle" and mode == "RADIUS":
        res, r = k.get("Resolution"), k.get("Radius")
        if not (_lathe_num(res) and _lathe_num(r)):
            return None
        return _cad.circle(r, at=(tx - R, 0.0 - ty), resolution=res)
    return None


def _lathe_pieces_exact(pieces, R):
    """every piece re-drawn by _lathe_piece_v0 (nesting kept: the revolve flattens it as v0 did), else None"""
    def v0(p):
        if isinstance(p, (list, tuple)):
            out = [v0(x) for x in p]
            return None if any(x is None for x in out) else out
        return _lathe_piece_v0(p, R)
    out = [v0(p) for p in pieces]
    return None if any(x is None for x in out) else out


# The pieces of the transform route must be CURVE values.  A curve source node, or a curve /
# geometry op whose geometry input is (recursively) one; anything else -- a mesh primitive (the box's edges would be
# revolved through Mesh to Curve), a float field, an instancer, an unknown node -- is refused with TypeError naming the
# piece (refuse rather than approximate; a node missing here is added with a test).  The exact route accepts only fresh
# Curve Line / Arc / Circle nodes by construction (_lathe_piece_v0).
_LATHE_CURVE_SOURCES = frozenset((
    "GeometryNodeCurvePrimitiveLine", "GeometryNodeCurveArc", "GeometryNodeCurvePrimitiveCircle",
    "GeometryNodeCurvePrimitiveBezierSegment", "GeometryNodeCurveQuadraticBezier",
    "GeometryNodeCurvePrimitiveQuadrilateral", "GeometryNodeCurveSpiral", "GeometryNodeCurveStar",
    "GeometryNodeMeshToCurve", "GeometryNodePointsToCurves"))
_LATHE_CURVE_OPS = frozenset((
    "GeometryNodeTransform", "GeometryNodeSetPosition", "GeometryNodeJoinGeometry", "GeometryNodeReverseCurve",
    "GeometryNodeResampleCurve", "GeometryNodeFilletCurve", "GeometryNodeSubdivideCurve", "GeometryNodeTrimCurve",
    "GeometryNodeCurveSplineType", "GeometryNodeCurveSetHandles", "GeometryNodeSetSplineCyclic",
    "GeometryNodeSetSplineResolution", "GeometryNodeSetCurveRadius", "GeometryNodeSetCurveTilt",
    "GeometryNodeSetCurveNormal", "GeometryNodeSetCurveHandlePositions", "GeometryNodeMergeByDistance",
    "GeometryNodeDeleteGeometry"))
_LATHE_GEO_INPUTS = ("Curve", "Curves", "Geometry")


def _lathe_curve_node(n, depth=0):
    """None when the graph node n yields curve geometry (see above), else what it is (for the error)"""
    from ._core import compute_graph as _cg
    if depth > 64:
        return "a curve chain deeper than 64 nodes"
    if isinstance(n, _cg.GetAttributeNode):
        if str(n.attribute_name).lower() not in ("curve", "curves", "geometry"):
            return f"output {n.attribute_name!r} of a node"
        n = n.args[0] if n.args else None
    if not isinstance(n, _cg.ProceduralNode):
        return type(n).__name__
    if n.node_type in _LATHE_CURVE_SOURCES:
        return None
    if n.node_type not in _LATHE_CURVE_OPS:
        return n.node_type
    srcs = []
    for k, v in n.kwargs.items():
        if (k if isinstance(k, str) else k[0]) in _LATHE_GEO_INPUTS:
            srcs.extend(v if isinstance(v, (list, tuple)) else [v])
    if not srcs:
        return f"{n.node_type} without a geometry input"
    for x in srcs:
        bad = _lathe_curve_node(x, depth + 1)
        if bad is not None:
            return f"{n.node_type} of {bad}"
    return None


def _lathe_check_curves(pieces):
    for i, p in enumerate(pieces):
        for j, e in enumerate(p if isinstance(p, (list, tuple)) else [p]):
            bad = _lathe_curve_node(e.item())
            if bad is not None:
                where = f"piece {i}" + (f"[{j}]" if isinstance(p, (list, tuple)) else "")
                raise TypeError(f"gf.lathe of CAD pieces: {where} is not a curve ({bad}); a piece is gf.line / gf.arc "
                                "/ gf.circle (or a curve op of one), or a gf.polygon list of them")


def _lathe_radius(radius):
    """lathe.pieces' R: required, a finite number > 0 (R <= 0 moved the profile by -2R / gave no
    faces)"""
    if radius is _U or radius is None:
        raise TypeError("gf.lathe of CAD pieces: radius= (the v0 path radius R) is required")
    if not _num(radius):
        raise TypeError(f"gf.lathe of CAD pieces: radius= is a number, got {type(radius).__name__}")
    R = float(radius)
    if not _math.isfinite(R) or R <= 0.0:
        raise ValueError(f"gf.lathe of CAD pieces: radius= (the v0 path radius R) must be a finite number > 0, got "
                         f"{radius!r}")
    return R


def _lathe_of_pieces(pieces, angle, radius, segments):
    """lathe.pieces lowering: v0's revolve (.revolve) of the pieces brought back to the sweep frame, (r, z) -> (r - R, -z)."""
    _cad = _layer("cad")
    R = _lathe_radius(radius)
    prof = _lathe_pieces_exact(pieces, R)
    if prof is None:
        _lathe_check_curves(pieces)
        prof = _lathe_pieces_transform(pieces, R)
    kw = {}
    if angle is not _U:
        kw["angle"] = _units.v0_degrees(angle)
    if segments is not _U:
        kw["resolution"] = segments
    return _cad.revolve(prof, R, **kw)


def _lathe_has_node(v, depth=0):
    if _socket(v):
        return True
    return depth < 4 and isinstance(v, (list, tuple)) and any(_lathe_has_node(x, depth + 1) for x in v)


def _lathe_check_profile(profile):
    """an empty profile (an empty list / tuple / array) is refused on every route (ValueError;
    the point route made a 0-face ring of R)"""
    if _socket(profile):
        return
    if isinstance(profile, (list, tuple)):
        n = len(profile)
    elif hasattr(profile, "shape") and hasattr(profile, "size"):     # a numpy array of (r, z) rows
        n = int(profile.size)
    else:
        return
    if n == 0:
        raise ValueError("gf.lathe: the profile is empty; a profile is (r, z) points, CAD pieces (gf.line / gf.arc / "
                         "gf.circle, gf.polygon lists) or a MeshCoder curve")


def _lathe_check_points(profile):
    """a list profile that is not all CAD pieces (_lathe_pieces_of) takes the point route,
    which reads every item as (r, z) numbers: an item that is a CAD piece, or holds a GN value, is refused here with
    the word's message (TypeError naming the item) instead of a raw error from inside the point route"""
    if not isinstance(profile, (list, tuple)):
        return
    first = None
    for i, e in enumerate(profile):
        if _socket(e) or (isinstance(e, (list, tuple)) and len(e) > 0 and all(_socket(x) for x in e)):
            kind = "CAD piece"
        elif _lathe_has_node(e):
            raise TypeError(f"gf.lathe: profile item {i} mixes GN values into an (r, z) point; a profile is (r, z) "
                            "points or CAD pieces (gf.line / gf.arc / gf.circle, gf.polygon lists), not a mix")
        else:
            kind = "point"
        if first is None:
            first = kind
        elif kind != first:
            raise TypeError(f"gf.lathe: a profile is (r, z) points or CAD pieces, not a mix (item {i} is a {kind}, "
                            f"item 0 a {first})")


def lathe(profile, *, angle=_U, axis=_U, radius=_U, at=_U, rotation=_U, segments=_U):
    """GN lathe of (r, z) points (.lathe, angle in radians -> v0 degrees), or a MC curve profile revolved by MC bezier_rotation (.revolve, thickness 0)."""
    ax = "Z" if axis is _U else axis
    if ax not in ("X", "Y", "Z"):
        raise ValueError(f"gf.lathe(axis=): 'X', 'Y' or 'Z', got {axis!r}")
    if _mc._spec_of(profile) is not None:
        _no("lathe", angle=angle, radius=radius, segments=segments)
        _no_ngon2d("lathe", profile)
        if ax == "Z":
            return _shape.revolve(profile, **_given(at=at, rotation=rotation))
        return _lathe_placed(_shape.revolve(profile), ax, at, rotation)
    _lathe_check_profile(profile)
    pieces = _lathe_pieces_of(profile)
    if pieces is not None:
        g = _lathe_of_pieces(pieces, angle, radius, segments)
        if ax == "Z" and (at is _U or _zero_vec(at, (3,))) and (rotation is _U or _zero_vec(rotation, (3,))):
            return g
        return _lathe_placed(g, ax, at, rotation)
    _lathe_check_points(profile)
    kw = _given(radius=radius)
    if angle is not _U:
        # v0 takes degrees and segments = ceil(res * deg / 360): math.degrees(17 * math.pi / 12) = 255.00000000000003
        # would give 18 segments instead of 17 at resolution 24; v0_degrees snaps to 9 decimals
        kw["angle"] = _units.v0_degrees(angle)
    if segments is not _U:
        kw["resolution"] = segments
    g = _shape.lathe(profile, **kw)
    if ax == "Z" and (at is _U or _zero_vec(at, (3,))) and (rotation is _U or _zero_vec(rotation, (3,))):
        return g
    return _lathe_placed(g, ax, at, rotation)


LATHE_V1_TOL = 1e-9        # flip when the signed volume < -TOL x (bbox diagonal)^3 (the measured prototype's bar)
LATHE_V1_FLAT = 1e-9       # a point profile whose |shoelace area| <= FLAT x extent^2 keeps v0's faces (lobes cancel)


def _lathe_flat_points(profile):
    """True for an (r, z) point profile whose signed (shoelace) area is ~0 relative to its extent: lobes of opposite turn that cancel (a program: -2e-16), where the sign of the whole volume says nothing about the faces."""
    if not isinstance(profile, (list, tuple)) or len(profile) < 3:
        return False
    try:
        if any(len(p) != 2 for p in profile):
            return False
        pts = [(float(p[0]), float(p[1])) for p in profile]
    except (TypeError, ValueError, IndexError):
        return False
    area = 0.5 * sum(r0 * z1 - r1 * z0 for (r0, z0), (r1, z1) in zip(pts, pts[1:] + pts[:1]))
    ext = max(max(r for r, _ in pts) - min(r for r, _ in pts), max(z for _, z in pts) - min(z for _, z in pts))
    return abs(area) <= LATHE_V1_FLAT * ext * ext


LATHE_V1_VERSION = "lathe_v1-2026-11-09b"
LATHE_V1_TREE = f".gf_lathe_v1_outward {LATHE_V1_VERSION}"
_LV1 = {}


def _lathe_v1_sock(sockets, name):
    """the first ENABLED socket called `name` (Attribute Statistic / Compare keep one socket per data type)"""
    return next(s for s in sockets if s.name == name and s.enabled)


def _lathe_v1_build(ng):
    """the group's nodes: Geometry -> Flip Faces (selection = signed volume < -3 x TOL x diag^3 AND closed) -> Geometry.
    Every node property and every input the graph reads is set here (spec 5: no Blender default inherited)."""
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    geo = gi.outputs["Geometry"]

    def vmath(op, a, b=(0.0, 0.0, 0.0), scale=1.0):
        n = N("ShaderNodeVectorMath")
        n.operation = op
        for i, v in ((0, a), (1, b)):
            if isinstance(v, tuple):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        n.inputs[2].default_value = (0.0, 0.0, 0.0)
        n.inputs[3].default_value = scale
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else n.outputs["Vector"]

    def math(op, a, b):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, False
        for i, v in ((0, a), (1, b)):
            if isinstance(v, float):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        n.inputs[2].default_value = 0.0
        return n.outputs["Value"]

    def compare(dtype, op, a, b):
        n = N("FunctionNodeCompare")
        n.data_type, n.operation, n.mode = dtype, op, "ELEMENT"
        ins = {s.identifier: s for s in n.inputs}
        for k, v in (("A", a), ("B", b)):
            key = k + ("_INT" if dtype == "INT" else "")
            sock = ins[key] if key in ins else ins[k]       # Blender 5.2 (the opt-in runtime): one A / B by data type
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                L(v, sock)
        return n.outputs["Result"]

    def both(a, b):
        n = N("FunctionNodeBooleanMath")
        n.operation = "AND"
        L(a, n.inputs[0])
        L(b, n.inputs[1])
        return n.outputs[0]

    def stat(domain, field, out):
        n = N("GeometryNodeAttributeStatistic")
        n.data_type, n.domain = "FLOAT", domain
        L(geo, n.inputs["Geometry"])
        n.inputs["Selection"].default_value = True
        L(field, _lathe_v1_sock(n.inputs, "Attribute"))
        return _lathe_v1_sock(n.outputs, out)

    bb = N("GeometryNodeBoundBox")
    L(geo, bb.inputs["Geometry"])
    lo, hi = bb.outputs["Min"], bb.outputs["Max"]
    mid = vmath("SCALE", vmath("ADD", lo, hi), scale=0.5)
    rel = vmath("SUBTRACT", N("GeometryNodeInputPosition").outputs["Position"], mid)
    nrm = N("GeometryNodeInputNormal")
    nrm.legacy_corner_normals = False             # read on the FACE domain: the face normal either way
    term = math("MULTIPLY", vmath("DOT_PRODUCT", rel, nrm.outputs["Normal"]),
                N("GeometryNodeInputMeshFaceArea").outputs["Area"])
    v3 = stat("FACE", term, "Sum")
    bar = math("MULTIPLY", math("POWER", vmath("LENGTH", vmath("SUBTRACT", hi, lo)), 3.0), -3.0 * LATHE_V1_TOL)
    neg = compare("FLOAT", "LESS_THAN", v3, bar)
    fc = N("GeometryNodeInputMeshEdgeNeighbors").outputs["Face Count"]
    bad = both(compare("INT", "NOT_EQUAL", fc, 0), compare("INT", "NOT_EQUAL", fc, 2))
    closed = compare("FLOAT", "LESS_THAN", stat("EDGE", bad, "Max"), 0.5)
    flip = N("GeometryNodeFlipFaces")
    L(geo, flip.inputs["Mesh"])
    L(both(neg, closed), flip.inputs["Selection"])
    L(flip.outputs["Mesh"], go.inputs["Geometry"])


def _lathe_v1_tree():
    """the bpy node group of lathe@v1's test (its name carries the version): found by name when it carries the build
    stamp, else (absent, or a half-built leftover: removed first) built"""
    import bpy
    ng = bpy.data.node_groups.get(LATHE_V1_TREE)
    if ng is not None and ng.get("gf_version") == LATHE_V1_VERSION:
        return ng
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(LATHE_V1_TREE, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _lathe_v1_build(ng)
    ng["gf_version"] = LATHE_V1_VERSION                # stamped last: a build that raised is never reused
    return ng


def _lathe_v1_asset():
    if "asset" not in _LV1:
        from ._core import types as pt

        class LatheV1Tree(pt.BlenderAsset):
            """lathe@v1's node group, resolved when the Group node is constructed (construct_standard
            _set_node_attribute calls .item() on a BlenderAsset attr): no datablock exists before a graph needs it"""

            def __init__(self):            # no bpy item yet (BlenderAsset.__init__ would need one)
                pass

            def item(self):
                return _lathe_v1_tree()

            def __repr__(self):
                return f"<gf node group {LATHE_V1_TREE} {LATHE_V1_VERSION}>"

        _LV1["asset"] = LatheV1Tree()
    return _LV1["asset"]


def _lathe_outward(g):
    """g through ONE Group node (_lathe_v1_tree): Flip Faces whose selection is a single GN test on g itself
    (evaluated with the geometry, nothing realised here):
      v3   = Attribute Statistic (FACE, FLOAT) Sum of ((Position - bbox centre) . Normal) x Face Area  (= 3 x volume;
             the centre keeps the float32 terms small; every lathe face is planar, so the face's own normal and any
             point of it give its exact term)
      open = Attribute Statistic (EDGE, FLOAT) Max of (Edge Neighbors' Face Count not 0 and not 2)
      flip = v3 < -3 x TOL x |bbox max - bbox min|^3  AND  open < 0.5
    An open or non-manifold result (an edge with 1 or > 2 faces) keeps v0's faces."""
    return _node("GeometryNodeGroup", {"Geometry": g}, {"node_tree": _lathe_v1_asset()})._output_socket("Geometry")


def lathe_v1(profile, *, angle=_U, axis=_U, radius=_U, at=_U, rotation=_U, segments=_U):
    """gf.lathe@v1: v0's lathe (every route, check and placement as v0) with its faces turned OUTWARD
    whatever the profile's point order -- _lathe_outward's Flip Faces after the placement.  Left as v0: a MeshCoder
    curve profile (a sheet), a point profile whose shoelace area is ~0 (_lathe_flat_points), and (inside the GN test)
    a result with an open or non-manifold edge."""
    g = lathe(profile, angle=angle, axis=axis, radius=radius, at=at, rotation=rotation, segments=segments)
    if _mc._spec_of(profile) is not None or _lathe_flat_points(profile):
        return g
    return _lathe_outward(g)


def sweep(path, profile, *, caps=_U, frame=_U, tilt=_U, radius=_U):
    """pf.shape.sweep ( curve_to_mesh, or the MeshCoder bevel-object island for MeshCoder curves)."""
    _no("sweep", frame=frame, tilt=tilt)
    _no_ngon2d("sweep", profile)
    if radius is _U or radius is None:
        return _shape.sweep(path, profile, **_given(fill_caps=caps))
    _curve_value(path, "sweep(radius=)", "the path")
    _curve_value(profile, "sweep(radius=)", "the profile")
    if caps is not _U and not isinstance(caps, bool):
        raise TypeError(f"gf.sweep(radius=): caps True / False (one-sided caps {caps!r} are the MeshCoder island's)")
    rad = _radius_field(radius, path)
    c = _node("GeometryNodeSetCurveRadius", {"Curve": path, "Selection": True, "Radius": rad})
    return _node("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": profile,
                                             "Scale": _node("GeometryNodeInputRadius", {}),
                                             "Fill Caps": False if caps is _U else caps})


def _radius_field(radius, path):
    """sweep's radius= as the Set Curve Radius input (evaluated on the path's CONTROL points, Blender's domain for
    that node): a number (>= 0), a GN socket as it is, fn(t) on the Spline Parameter Factor field (geofunc_rt/words/
    field.py's field class: + - * / and gf.gn.math; Python truth tests and math.* raise, _call_on_field), or a
    per-control-point list -> sum_i (Index == i) * r_i (its length checked against the path's control points by an
    immediate probe, geofunc_rt/words/query._probe).  Every form is >= 0 at every control point: numbers and
    list values as written, a socket / fn(t) field by _radius_min, else ValueError."""
    if _socket(radius):
        return _radius_nonneg(path, radius, "the radius field")
    if _num(radius):
        return _real("sweep", "radius", radius, lo=0.0)
    if callable(radius):
        from .words import field as _F
        t = _F._field_class()(_node("GeometryNodeSplineParameter", {})._output_socket("factor").item())
        t._gf_kind = _F._FLT
        out = _call_on_field(radius, t, "sweep(radius=fn)")
        if _socket(out):
            if _F._kind(out) == _F._VEC:
                raise TypeError("gf.sweep(radius=fn): fn(t) returned a vector field; a radius is a scalar")
            return _radius_nonneg(path, out, "fn(t)")
        if _num(out):
            return _real("sweep", "radius fn(t)", out, lo=0.0)
        raise TypeError(f"gf.sweep(radius=fn): fn(t) must return a number or a scalar field, got {type(out).__name__}")
    if _mc._seq(radius):
        vals = [_real("sweep", "radius", r, lo=0.0) for r in radius]
        if any(_socket(v) for v in vals) or not vals:
            raise TypeError("gf.sweep(radius=[...]): a list of numbers, one per control point of the path")
        from .words import query as _Q
        n = _Q._scoped(_Q._probe)(path)["curve_point"]
        if n != len(vals):
            raise ValueError(f"gf.sweep(radius=[...]): {len(vals)} values for a path of {n} control points")
        idx = _node("GeometryNodeInputIndex", {})
        acc = None
        for i, r in enumerate(vals):
            # ("A", 0) = the first ENABLED socket named A: the INT one once data_type INT is set (procfunc binds by
            # enabled sockets; the float A / B are disabled)
            eq = _node("FunctionNodeCompare", {("A", 0): idx, ("B", 0): i},
                       {"data_type": "INT", "operation": "EQUAL", "mode": "ELEMENT"})
            term = _node("ShaderNodeMath", {("Value", 0): eq, ("Value", 1): r, ("Value", 2): 0.0},
                         {"operation": "MULTIPLY", "use_clamp": False})
            acc = term if acc is None else _node("ShaderNodeMath", {("Value", 0): acc, ("Value", 1): term,
                                                                    ("Value", 2): 0.0},
                                                 {"operation": "ADD", "use_clamp": False})
        return acc
    raise TypeError(f"gf.sweep(radius=): a number, a per-point list or fn(t), got {type(radius).__name__}")


def _radius_min(path, rad):
    """the smallest value of the scalar field `rad` on the CONTROL points of the GN curve `path` (Set Curve Radius's
    domain), evaluated NOW: Attribute Statistic (FLOAT, POINT) on the path -> its Min as the position of a one-point
    Mesh Line, read by geofunc_rt/words/query._probe (its bounding box; float32).  The probe nodes are a separate
    evaluation: the word's own graph is unchanged."""
    from .words import query as _Q
    st = _node("GeometryNodeAttributeStatistic", {"Geometry": path, "Selection": True, "Attribute": rad},
               {"domain": "POINT", "data_type": "FLOAT"})
    at = _node("ShaderNodeCombineXYZ", {"X": st._output_socket("min"), "Y": 0.0, "Z": 0.0})
    carrier = _node("GeometryNodeMeshLine", {"Count": 1, "Start Location": at, "Offset": (0.0, 0.0, 0.0)},
                    {"mode": "OFFSET", "count_mode": "TOTAL"})
    return float(_Q._scoped(_Q._probe)(carrier)["min"][0])


def _radius_nonneg(path, rad, what):
    """a field radius below 0 at a control point is refused like a negative number (Curve to Mesh
    would scale that ring by a negative factor: a ring through 0 / turned inside out)"""
    lo = _radius_min(path, rad)
    if lo < 0.0:
        raise ValueError(f"gf.sweep(radius=): {what} is {lo:.6g} at a control point of the path; a radius must be "
                         ">= 0.0 at every control point (as a number / list radius)")
    return rad


_FIELD_MSG = ("gf.{word}: fn(t) got a GN FIELD (t = the Spline Parameter Factor: one value per control point, known only "
              "when Blender evaluates the node tree), not a number: {what} -- write it as field math (+ - * /, "
              "gf.gn.math.minimum / maximum / sin / power ..., gf.gn.math.less_than(t, 0.5) as 1.0 / 0.0 times the "
              "values, gf.gn.math.mix), or use tube(path, r=fn), whose fn(t) gets a float")
_FN_GUARD = {"depth": 0, "word": None}
_LIB_ROOTS = []


def _lib_roots():
    if not _LIB_ROOTS:
        import os
        import site
        import sys
        here = os.path.dirname(os.path.realpath(__file__))                      # the runtime package dir
        roots = {os.path.dirname(os.path.realpath(_procfunc.__file__)), here,
                 os.path.join(os.path.dirname(here), "tools"),
                 os.path.dirname(os.path.realpath(os.__file__)), os.path.realpath(sys.prefix),
                 os.path.realpath(sys.base_prefix)}
        try:
            roots |= {os.path.realpath(p) for p in site.getsitepackages()}
        except AttributeError:  # pragma: no cover  (a virtualenv's old site module)
            pass
        try:
            import bpy
            roots.add(os.path.realpath(bpy.utils.system_resource("SCRIPTS")))
        except (ImportError, AttributeError, TypeError):
            pass
        _LIB_ROOTS.extend(sorted(r.rstrip(os.sep) + os.sep for r in roots if r and r != os.sep))
    return _LIB_ROOTS


_LIB_FILE = {}


def _lib_frame(filename):
    v = _LIB_FILE.get(filename)
    if v is None:
        import os
        if filename.startswith("<"):
            v = filename.startswith("<frozen")
        else:
            rp = os.path.realpath(filename)
            v = any(rp.startswith(r) for r in _lib_roots())
        _LIB_FILE[filename] = v
    return v


import operator as _op  # noqa: E402


def _guard_wrap(v):
    """a value handed to fn's code while the guard runs: ProcNodes -> _Guarded; modules -> _GuardedNS; functions /
    bound methods -> a wrapper (args unwrapped, result wrapped); tuples / lists element-wise (named tuples keep their
    type); classes and every other value unchanged"""
    if isinstance(v, _Guarded) or isinstance(v, type):
        return v
    if isinstance(v, _t.ProcNode):
        return _Guarded(v)
    if isinstance(v, _types.ModuleType):
        return _GuardedNS(v)
    if isinstance(v, tuple):
        out = [_guard_wrap(x) for x in v]
        return type(v)(*out) if hasattr(v, "_fields") else tuple(out)
    if isinstance(v, list):
        return [_guard_wrap(x) for x in v]
    if callable(v):
        return _guard_fn(v)
    return v


def _guard_unwrap(v):
    """the real value behind a guarded one (deep through tuples / lists / dicts)"""
    if isinstance(v, _Guarded):
        return object.__getattribute__(v, "_gf_real")
    if isinstance(v, _GuardedNS):
        return object.__getattribute__(v, "_gf_real")
    if isinstance(v, (_StoredList, _StoredDict)):     # a guarded copy of a stored list / dict: the program's own object
        return v._gf_orig
    if isinstance(v, tuple):
        out = [_guard_unwrap(x) for x in v]
        return type(v)(*out) if hasattr(v, "_fields") else tuple(out)
    if isinstance(v, list):
        return [_guard_unwrap(x) for x in v]
    if isinstance(v, dict):
        return {k: _guard_unwrap(x) for k, x in v.items()}
    return getattr(v, "_gf_guard_real", v)


def _guard_fn(f):
    def g(*a, **k):
        return _guard_wrap(f(*_guard_unwrap(a), **_guard_unwrap(k)))
    g._gf_guard_real = f
    g.__name__ = getattr(f, "__name__", "fn")
    g.__doc__ = getattr(f, "__doc__", None)
    return g


def _guard_raise(what):
    raise TypeError(_FIELD_MSG.format(word=_FN_GUARD["word"], what=what))


_GN_MODS = ("procfunc", _names.ROOT)
_STORED_DEPTH = 6
_WRITE_MSG = ("gf.{word}: {fn} {what}; inside fn(t) the program's globals and its closure values that hold gf.gn "
              "values are guarded views (a truth test on a stored gf.gn value raises), so the write would not reach "
              "the program -- return the value from fn, or compute it before the call (refused rather than lost)")
_STORED_MSG = ("gf.{word}: fn(t) changes ({op}) a stored {kind} that holds gf.gn values; inside fn(t) it is a guarded "
               "copy, so the change would not reach the program -- build a new {kind}, or change it before the call "
               "(refused rather than lost)")


def _gn_module(name):
    return isinstance(name, str) and any(name == m or name.startswith(m + ".") for m in _GN_MODS)


def _gf_namespace(v):
    """the gf namespaces themselves (runtime GfNamespace / its facades, this module, gf_ns's gf.gn facade): they hand
    out guarded gf.gn values on their own while the guard runs"""
    import sys
    if v is sys.modules.get(__name__) or isinstance(v, _Facade):
        return True
    n = getattr(v, "__name__", None)
    if isinstance(n, str) and (n == "gf" or n.startswith("gf.")):
        return True
    return type(v).__name__ in ("GfNamespace", "_Facade", "_SelNamespace", "_TexFacade", "_TexNamespace")


def _stored_kind(v, depth=0):
    """how _guard_stored treats a stored value v: None = v itself (nothing in it needs guarding), else its route --
    the ONE classification _guard_stored and _guard_user_fn's cell rule both use"""
    if isinstance(v, (_Guarded, _GuardedNS, _StoredList, _StoredDict)) or isinstance(v, type) or v is None:
        return None
    if isinstance(v, _t.ProcNode):
        return "node"
    if isinstance(v, (bool, int, float, complex, str, bytes)):
        return None
    if isinstance(v, _types.FunctionType):
        if "_gf_guard_real" in v.__dict__:             # already a guard's function (_guard_fn / _guard_user_fn)
            return None
        if not _lib_frame(v.__code__.co_filename):
            return "user_fn"
        return "gn_fn" if _gn_module(getattr(v, "__module__", None)) else None
    if isinstance(v, _types.MethodType):
        f = v.__func__
        if isinstance(f, _types.FunctionType) and not _lib_frame(f.__code__.co_filename):
            return "user_method"
        return "gn_fn" if _gn_module(getattr(f, "__module__", None)) else None
    if isinstance(v, _types.ModuleType):
        return None if _gf_namespace(v) or not _gn_module(v.__name__) else "gn_module"
    if depth >= _STORED_DEPTH:
        return None
    if isinstance(v, (tuple, list)):
        return "seq" if any(_stored_kind(x, depth + 1) is not None for x in v) else None
    if isinstance(v, dict) and type(v) is dict:
        return "dict" if any(_stored_kind(x, depth + 1) is not None for x in v.values()) else None
    if callable(v) and not _gf_namespace(v) and _gn_module(getattr(v, "__module__", None)):
        return "gn_fn"
    return None


def _guard_stored(v, memo, depth=0):
    """a value fn (or a program helper it calls) reads from its globals / closure cells / defaults while the guard runs
    (see above); the same object when nothing in it needs guarding.  A list / dict copy is made once per guard call
    (memo: two names of one stored list see one copy, `is` holds) and refuses every change (_StoredList /
    _StoredDict)"""
    k = _stored_kind(v, depth)
    if k is None:
        return v
    if k == "node":
        return _Guarded(v)
    if k == "user_fn":
        return _guard_user_fn(v, memo)
    if k == "user_method":
        return _types.MethodType(_guard_user_fn(v.__func__, memo), _guard_stored(v.__self__, memo, depth + 1))
    if k == "gn_fn":
        return _guard_fn(v)
    if k == "gn_module":
        return _GuardedNS(v)
    hit = memo.get(("obj", id(v)))
    if hit is not None and hit[0] is v:
        return hit[1]
    if k == "seq":
        out = [_guard_stored(x, memo, depth + 1) for x in v]
        if isinstance(v, list):
            c = _StoredList(out, v)
        else:
            c = type(v)(*out) if hasattr(v, "_fields") else tuple(out)
    else:
        c = _StoredDict({kk: _guard_stored(x, memo, depth + 1) for kk, x in v.items()}, v)
    memo[("obj", id(v))] = (v, c)                     # v kept alive by the memo: its id is not reused during the call
    return c


def _stored_refuse(self, op):
    kind = "list" if isinstance(self, list) else "dict"
    raise TypeError(_STORED_MSG.format(word=_FN_GUARD["word"] or "sweep(radius=fn)", op=op, kind=kind))


def _stored_mutator(op):
    def f(self, *a, **k):
        _stored_refuse(self, op)
    f.__name__ = op
    return f


class _StoredList(list):
    """a guarded COPY of a stored list that holds gf.gn values: reads see the guarded
    elements; every change raises TypeError (it would be lost with the copy); _guard_unwrap gives the program's own
    list back"""
    __slots__ = ("_gf_orig",)

    def __init__(self, items, orig):
        list.__init__(self, items)
        self._gf_orig = orig

    def __copy__(self):
        return list(self)

    __hash__ = None


class _StoredDict(dict):
    """the dict counterpart of _StoredList"""
    __slots__ = ("_gf_orig",)

    def __init__(self, items, orig):
        dict.__init__(self, items)
        self._gf_orig = orig

    def __copy__(self):
        return dict(self)

    __hash__ = None


for _op_name in ("__setitem__", "__delitem__", "__iadd__", "__imul__", "append", "extend", "insert", "remove", "pop",
                 "clear", "sort", "reverse"):
    setattr(_StoredList, _op_name, _stored_mutator(_op_name))
for _op_name in ("__setitem__", "__delitem__", "__ior__", "pop", "popitem", "clear", "update", "setdefault"):
    setattr(_StoredDict, _op_name, _stored_mutator(_op_name))
del _op_name


class _GuardedGlobals(dict):
    """a program function's globals seen while the guard runs: reads go to the REAL module dict and are guarded
    (_guard_stored); item writes (`globals()[k] = v`) go through to it, unwrapped.  Only __builtins__ is stored here (the
    interpreter reads it raw when the function object is made; LOAD_GLOBAL on a dict subclass calls __getitem__).
    STORE_GLOBAL / DELETE_GLOBAL would write this dict's own storage and be lost: a function with them is refused
    before it runs (_write_lost)."""
    __slots__ = ("_gf_real", "_gf_memo")

    def __init__(self, real, memo):
        super().__init__()
        self._gf_real, self._gf_memo = real, memo
        b = real.get("__builtins__")
        if b is not None:
            dict.__setitem__(self, "__builtins__", b)

    def __getitem__(self, k):
        if dict.__contains__(self, k):                 # __builtins__
            return dict.__getitem__(self, k)
        return _guard_stored(self._gf_real[k], self._gf_memo)

    def __setitem__(self, k, v):
        self._gf_real[k] = _guard_unwrap(v)

    def __delitem__(self, k):
        del self._gf_real[k]

    def __contains__(self, k):
        return dict.__contains__(self, k) or k in self._gf_real

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default


def _write_lost(code, live):
    """the first write in `code` (or a code object nested in it: lambdas, inner functions,
    class bodies, comprehensions) that the guarded call would lose -- STORE_GLOBAL / DELETE_GLOBAL (they write the
    _GuardedGlobals storage), STORE_DEREF / DELETE_DEREF on a free variable whose cell is a guarded copy (`live`, the
    copied names; a nested code's free variable of that name is the same cell) -- as text, else None"""
    import dis
    for ins in dis.get_instructions(code):
        if ins.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
            act = "assigns" if ins.opname == "STORE_GLOBAL" else "deletes"
            return f"{act} the global `{ins.argval}` (`global {ins.argval}` in {code.co_name})"
        if ins.opname in ("STORE_DEREF", "DELETE_DEREF") and ins.argval in live:
            act = "assigns" if ins.opname == "STORE_DEREF" else "deletes"
            return (f"{act} the closure variable `{ins.argval}` (`nonlocal {ins.argval}` in {code.co_name}), whose "
                    "value holds gf.gn values")
    for c in code.co_consts:
        if isinstance(c, _types.CodeType):
            hit = _write_lost(c, live & frozenset(c.co_freevars))
            if hit is not None:
                return hit
    return None


def _write_refuser(f, what):
    """what the guard calls instead of program function f when f would make a write the guard loses (_write_lost):
    raises TypeError when called (a function fn only reads, or never calls, does not raise)"""
    def refused(*a, **k):
        raise TypeError(_WRITE_MSG.format(word=_FN_GUARD["word"] or "sweep(radius=fn)",
                                          fn=f"`{f.__qualname__}`", what=what))
    refused.__name__, refused.__qualname__, refused.__doc__ = f.__name__, f.__qualname__, f.__doc__
    refused._gf_guard_real = f
    return refused


def _guard_user_fn(f, memo):
    """program function f as the guard calls it: the same code over _GuardedGlobals, its closure cells -- the
    program's own cell when empty or when its value needs no guarding (`nonlocal` writes land), else a guarded
    copy, filled after the memo entry (recursion and mutual references end) -- and guarded defaults; f is untouched.
    A function that would make a write the guard loses is replaced by _write_refuser"""
    hit = memo.get(id(f))
    if hit is not None and hit[0] is f:
        return hit[1]
    cells, copied = None, set()
    if f.__closure__:
        cells = []
        for name, old in zip(f.__code__.co_freevars, f.__closure__):
            try:
                val = old.cell_contents
            except ValueError:                         # an empty cell (a name bound later in the enclosing scope)
                cells.append(old)
                continue
            if _stored_kind(val) is None:
                cells.append(old)
            else:
                cells.append(_types.CellType())
                copied.add(name)
        cells = tuple(cells)
    bad = _write_lost(f.__code__, frozenset(copied))
    if bad is not None:
        g = _write_refuser(f, bad)
        memo[id(f)] = (f, g)
        return g
    gl = memo.get(("globals", id(f.__globals__)))
    if gl is None or gl[0] is not f.__globals__:
        gl = (f.__globals__, _GuardedGlobals(f.__globals__, memo))
        memo[("globals", id(f.__globals__))] = gl
    g = _types.FunctionType(f.__code__, gl[1], f.__name__, None, cells)
    memo[id(f)] = (f, g)
    if cells:
        for new, old in zip(cells, f.__closure__):
            if new is not old:
                new.cell_contents = _guard_stored(old.cell_contents, memo)
    if f.__defaults__:
        g.__defaults__ = tuple(_guard_stored(d, memo) for d in f.__defaults__)
    if f.__kwdefaults__:
        g.__kwdefaults__ = {k: _guard_stored(d, memo) for k, d in f.__kwdefaults__.items()}
    g.__qualname__, g.__module__, g.__doc__ = f.__qualname__, f.__module__, f.__doc__
    g.__dict__.update(f.__dict__)
    g._gf_guard_real = f
    return g


def _guarded_callee(fn, memo):
    """fn as _call_on_field calls it: a program function / bound method rebuilt by _guard_user_fn; anything else
    (a library function, a callable object) as it is"""
    if isinstance(fn, _types.FunctionType) and not _lib_frame(fn.__code__.co_filename):
        return _guard_user_fn(fn, memo)
    if isinstance(fn, _types.MethodType) and isinstance(fn.__func__, _types.FunctionType) \
            and not _lib_frame(fn.__func__.__code__.co_filename):
        return _types.MethodType(_guard_user_fn(fn.__func__, memo), _guard_stored(fn.__self__, memo))
    return fn


class _GuardedNS:
    """a module (gf.gn.math, gf.gn.geo ...) seen from inside fn: attribute values wrapped"""
    __slots__ = ("_gf_real",)

    def __init__(self, real):
        object.__setattr__(self, "_gf_real", real)

    def __getattr__(self, name):
        return _guard_wrap(getattr(object.__getattribute__(self, "_gf_real"), name))

    def __dir__(self):
        return dir(object.__getattribute__(self, "_gf_real"))


def _binop(op, reflected=False):
    if reflected:
        def f(self, other):
            return _guard_wrap(op(_guard_unwrap(other), object.__getattribute__(self, "_gf_real")))
    else:
        def f(self, other):
            return _guard_wrap(op(object.__getattribute__(self, "_gf_real"), _guard_unwrap(other)))
    return f


def _refuse(what, conv):
    """a number conversion of a _Guarded value: refused while a guard runs; afterwards (a value a kept write stored)
    the real value's own conversion"""
    def f(self, *a):
        if _FN_GUARD["depth"]:
            _guard_raise(what)
        return conv(object.__getattribute__(self, "_gf_real"), *a)
    return f


_TRUTH = "Python if / and / or / not / min() / max() / bool() on it would pick ONE branch for every point"
_NUMBER = "math.* / float() / int() / round() cannot read it"


class _Guarded(_t.ProcNode):
    """t (and every value derived from it) inside sweep's fn(t): the same graph node as the real value (`_node`, so
    procfunc unwraps it to that node), operators computed on the real value and wrapped again; truth tests from the
    caller's code and number conversions raise TypeError (_FIELD_MSG) while a guard runs -- after it (a value a kept
    write stored) they are the real value's"""

    def __init__(self, real):                       # ProcNode.__init__ is not called: no node is made
        object.__setattr__(self, "_node", object.__getattribute__(real, "_node"))
        object.__setattr__(self, "_gf_real", real)

    def __getattribute__(self, name):
        if name in ("_node", "_gf_real", "__class__", "__dict__"):
            return object.__getattribute__(self, name)
        return _guard_wrap(getattr(object.__getattribute__(self, "_gf_real"), name))

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_gf_real"), name, _guard_unwrap(value))

    def __repr__(self):
        return f"_Guarded({object.__getattribute__(self, '_gf_real')!r})"

    def __bool__(self):
        import sys
        if not _FN_GUARD["depth"]:                    # a value a kept write stored, read after the guard returned
            return bool(object.__getattribute__(self, "_gf_real"))
        if _lib_frame(sys._getframe(1).f_code.co_filename):
            return True                               # procfunc's own truth value (no __bool__: an object is true)
        _guard_raise(_TRUTH)

    def __neg__(self):
        return _guard_wrap(-object.__getattribute__(self, "_gf_real"))

    __hash__ = None                                   # as ProcNode (it defines __eq__)
    __add__, __radd__ = _binop(_op.add), _binop(_op.add, True)
    __sub__, __rsub__ = _binop(_op.sub), _binop(_op.sub, True)
    __mul__, __rmul__ = _binop(_op.mul), _binop(_op.mul, True)
    __truediv__, __rtruediv__ = _binop(_op.truediv), _binop(_op.truediv, True)
    __pow__, __rpow__ = _binop(_op.pow), _binop(_op.pow, True)
    __mod__, __rmod__ = _binop(_op.mod), _binop(_op.mod, True)
    __lt__, __le__, __gt__, __ge__ = _binop(_op.lt), _binop(_op.le), _binop(_op.gt), _binop(_op.ge)
    __eq__, __ne__ = _binop(_op.eq), _binop(_op.ne)
    __float__, __int__, __index__ = _refuse(_NUMBER, float), _refuse(_NUMBER, int), _refuse(_NUMBER, _op.index)
    __complex__, __round__ = _refuse(_NUMBER, complex), _refuse(_NUMBER, round)
    __trunc__, __floor__, __ceil__ = _refuse(_NUMBER, _math.trunc), _refuse(_NUMBER, _math.floor), \
        _refuse(_NUMBER, _math.ceil)


def _call_on_field(fn, t, word):
    """fn(t) with t guarded (_Guarded: truth tests from the caller's code and number conversions refused, see
    _FIELD_MSG); the gf.gn facades wrap their values while it runs; a program fn is called over guarded globals /
    closure cells / defaults (_guarded_callee), every write it makes kept with Python's meaning or
    refused (_write_lost / _StoredList); the result is unwrapped.  No class is mutated."""
    g = _FN_GUARD
    g["depth"] += 1
    prev, g["word"] = g["word"], word
    try:
        return _guard_unwrap(_guarded_callee(fn, {})(_Guarded(t)))
    finally:
        g["depth"] -= 1
        g["word"] = prev


def _facade_value(v):
    """what a gf.gn facade hands out: guarded while a fn(t) guard runs (_call_on_field), else the value itself"""
    return _guard_wrap(v) if _FN_GUARD["depth"] else v


def tube(path, r=_U, *, segments=_U, caps=_U, closed=_U, samples=_U, interp=_U, corner=_U, corner_radius=_U,
         corner_segments=_U, profile=_U, up=_U):
    """the path form of .tube"""
    if not _mc._is_path(path):
        raise TypeError("gf.tube(path, r): `path` must be a list of points (two points: gf.cylinder(r, along=))")
    if r is _U and profile is _U:
        raise TypeError("gf.tube(path, r): r is required unless profile= is given")
    if callable(r) or _mc._seq(r):
        return _tube_var(path, r, segments, caps, closed, samples, interp, corner, corner_radius, corner_segments,
                         profile, up)
    args = (path,) if r is _U else (path, r)
    return _shape.tube(*args, **_given(resolution=segments, fill_caps=caps, closed=closed, samples=samples,
                                       spline=interp, corner=corner, corner_radius=corner_radius,
                                       corner_segments=corner_segments, profile=profile, up=up))


def _lerp_runs(R, n_spans, steps, closed):
    """the radius of every evaluated point of _mc._catmull_rom's spans (steps samples each, linear in the span
    parameter), + the end point"""
    out = []
    for i in range(n_spans):
        a, b = R[i], R[(i + 1) % len(R)] if closed else R[i + 1]
        out += [a + (b - a) * (j / steps) for j in range(steps)]
    return out + [R[0] if closed else R[-1]]


def _polyline_radii(points, closed, mode, radius, segments, R):
    """_mc._polyline's points with a radius each (its own logic, tracked: a corner's trim points and arc take that
    corner's value); the points are checked equal to _mc._polyline's by the caller"""
    pts = _mc._dedupe([_mc._v3(p) for p in points])
    if len(pts) != len(R):
        raise ValueError(f"gf.tube(r=[...]): {len(R)} radii for {len(pts)} distinct path points")
    if closed:
        if _mc._len(_mc._sub(pts[0], pts[-1])) <= _mc._EPS:
            pts[-1] = pts[0]
        else:
            pts.append(pts[0])
            R = list(R) + [R[0]]
    out, rad = [], []

    def put(p, r):
        if not out or _mc._len(_mc._sub(out[-1], p)) > _mc._EPS:
            out.append(p)
            rad.append(r)
    if not closed:
        if len(pts) <= 2:
            return pts, list(R)
        put(pts[0], R[0])
        for i in range(1, len(pts) - 1):
            a, b, arc = _mc._corner(pts[i - 1], pts[i], pts[i + 1], mode, radius, segments)
            put(a, R[i])
            for q in arc[1:]:
                put(q, R[i])
        put(pts[-1], R[-1])
        return out, rad
    ring, rr = pts[:-1], R[:-1]
    n = len(ring)
    cs = [_mc._corner(ring[(i - 1) % n], ring[i], ring[(i + 1) % n], mode, radius, segments) for i in range(n)]
    put(cs[0][1], rr[0])
    for i in range(n):
        a, b, arc = cs[(i + 1) % n]
        put(a, rr[(i + 1) % n])
        for q in arc[1:]:
            put(q, rr[(i + 1) % n])
    if _mc._len(_mc._sub(out[0], out[-1])) > _mc._EPS:
        out.append(out[0])
        rad.append(rad[0])
    else:
        out[-1] = out[0]
    return out, rad


def _tube_var(points, r, segments, caps, closed, samples, interp, corner, corner_radius, corner_segments, profile, up):
    """tube with a per-point list / fn(t) radius: .tube's centreline and frames (its own helpers, its defaults), the unit-circle rings scaled about the centreline point by each radius"""
    if profile is not _U and profile is not None:
        raise TypeError("gf.tube: a per-point / fn(t) radius scales the circle section; profile= cannot be combined "
                        "with it")
    k = 16 if segments is _U else _count("tube", "segments", segments, 3)
    fill_caps = True if caps is _U else _flag("tube", "caps", caps)
    smp = 12 if samples is _U else samples
    cl = False if closed is _U else _flag("tube", "closed", closed)
    sp = "catmull_rom" if interp is _U else str(interp).lower().replace("-", "_")
    cmode = "fillet" if corner is _U else str(corner).lower()
    crad = 0.0 if corner_radius is _U else float(corner_radius)
    cseg = 8 if corner_segments is _U else int(corner_segments)
    upv = (0.0, 0.0, 1.0) if up is _U else up
    R = None
    if not callable(r):
        R = [_real("tube", "r", v, lo=0.0) for v in r]
        if any(_socket(v) for v in R):
            raise TypeError("gf.tube(r=[...]): numbers (a tube is an island: no GN fields)")
    if sp in ("catmull_rom", "catmullrom"):
        path = _mc._catmull_rom(points, smp, cl)
        if R is not None:
            pts = _mc._dedupe([_mc._v3(p) for p in points])
            if len(pts) != len(points) or len(R) != len(points):
                raise ValueError(f"gf.tube(r=[...]): one radius per path point ({len(points)} points, {len(R)} "
                                 f"radii, {len(points) - len(pts)} repeated points)")
            steps = max(2, int(smp))
            if cl:
                if _mc._len(_mc._sub(pts[0], pts[-1])) <= _mc._EPS:
                    R = R[:-1]
                rad = _lerp_runs(R, len(R), steps, True)
            else:
                rad = _lerp_runs(R, len(R) - 1, steps, False)
    elif sp in ("bezier", "cubic_bezier"):
        path = _mc._bezier_chain(points, smp)
        if R is not None:
            nseg = (len(points) - 1) // 3
            if len(R) != nseg + 1:
                raise ValueError(f"gf.tube(r=[...], interp='bezier'): one radius per anchor (P0, P3, ...): {nseg + 1} "
                                 f"anchors, {len(R)} radii")
            steps = max(2, int(smp))
            rad = []
            for seg in range(nseg):
                rad += [R[seg] + (R[seg + 1] - R[seg]) * (j / steps) for j in range(1 if seg else 0, steps)]
            rad.append(R[-1])
    elif sp == "linear":
        path = _mc._polyline(points, cl, cmode, crad, cseg)
        if R is not None:
            p2, rad = _polyline_radii(points, cl, cmode, crad, cseg, R)
            if [tuple(q) for q in p2] != [tuple(q) for q in path]:
                raise RuntimeError("gf.tube(r=[...]): the tracked polyline differs from mc._polyline")
    else:
        raise ValueError(f"gf.tube: unknown interp {interp!r}")
    if R is not None and len(rad) != len(path):
        raise RuntimeError(f"gf.tube(r=[...]): {len(rad)} radii for {len(path)} centreline points")
    # the centreline _pipe_rings uses: deduplicated, a closed run ending on its first point
    pp, rr = [], []
    for i, q in enumerate(path):
        q = _mc._v3(q)
        if not pp or _mc._len(_mc._sub(q, pp[-1])) > _mc._EPS:
            pp.append(q)
            rr.append(None if R is None else rad[i])
    if cl and _mc._len(_mc._sub(pp[0], pp[-1])) > _mc._EPS:
        pp.append(pp[0])
        rr.append(rr[0])
    if R is None:                           # fn(t): t = the arc-length fraction along the centreline
        L = [0.0]
        for i in range(1, len(pp)):
            L.append(L[-1] + _mc._len(_mc._sub(pp[i], pp[i - 1])))
        if L[-1] <= _mc._EPS:
            raise ValueError("gf.tube(r=fn): the path has no length")
        rr = []
        for li in L:
            v = r(li / L[-1])
            if not _num(v):
                raise TypeError(f"gf.tube(r=fn): fn(t) must return a number, got {type(v).__name__}")
            rr.append(_real("tube", "r fn(t)", v, lo=0.0))
    unit = [(_math.cos(2 * _math.pi * i / k), _math.sin(2 * _math.pi * i / k)) for i in range(k)]
    rings = _mc._pipe_rings(unit, pp, upv, cl)
    if len(rings) != len(rr):
        raise RuntimeError(f"gf.tube: {len(rings)} rings for {len(rr)} radii")
    rings = [[tuple(c + ri * (q[j] - c) for j, c in enumerate(cen)) for q in ring]
             for ring, cen, ri in zip(rings, pp, rr)]
    return _mc._finish(_mc._ring_island(rings, cl, bool(fill_caps) and not cl))


def loft(sections, *, caps=_U, smooth=_U, samples=_U, cuts=_U, smoothness=_U, shape=_U, twist=_U, interp=_U,
         profile_shape=_U, flip=_U, ruled=_U):
    """.loft (bridge / smooth modes)."""
    if ruled is not _U and _flag("loft", "ruled", ruled):
        d = _R.WORDS["loft"].defaults()
        mixed = [k for k, v in (("smooth", smooth), ("samples", samples), ("cuts", cuts), ("smoothness", smoothness),
                                ("shape", shape), ("twist", twist), ("interp", interp),
                                ("profile_shape", profile_shape)) if v is not _U and v != d.get(k)]
        if mixed:
            raise TypeError(f"gf.loft(ruled=True): {', '.join(mixed)} belong to the bridge / smooth lofts")
        try:
            secs = [_mc._section_points(_mc._as_section(s_)) for s_ in sections]
        except TypeError:
            raise TypeError("gf.loft(ruled=True): sections must be closed lists of 3-D points") from None
        if len(secs) < 2 or any(len(s_) != len(secs[0]) for s_ in secs):
            raise ValueError("gf.loft(ruled=True): at least two sections, all with the same number of points")
        rings = [[tuple(float(c) for c in q) for q in s_] for s_ in secs]
        cp = False if caps is _U else _flag("loft", "caps", caps)
        fl = False if flip is _U else _flag("loft", "flip", flip)
        return _mc._finish(_mc._ring_island(rings, False, cp, flip=fl, tag="l"))
    return _shape.loft(sections, **_given(fill_caps=caps, smooth=smooth, samples=samples, cuts=cuts,
                                          smoothness=smoothness, shape=shape, twist=twist, interp=interp,
                                          profile_shape=profile_shape, flip=flip))


def _seq3(v):
    """a plain sequence (list / tuple / numpy array / mathutils Vector) -- never a procfunc socket, which supports
    indexing without a length"""
    return isinstance(v, (list, tuple)) or type(v).__module__ == "numpy" and getattr(v, "ndim", 0) >= 1 \
        or type(v).__name__ == "Vector"


def _point3(p):
    return _seq3(p) and len(p) == 3 and all(_num(c) or (type(c).__module__ == "numpy" and getattr(c, "shape", 1) == ())
                                           for c in p)


def _loops3d(v):
    """a 3-D point loop (a sequence of (x, y, z)) or a list of such loops: the 3-D form of gf.fill (a planar profile is
    GN curves / a CAD piece list, never numbers)"""
    if not _seq3(v) or len(v) == 0:
        return False
    first = v[0]
    if _point3(first):
        return True
    return _seq3(first) and len(first) > 0 and _point3(first[0])


def fill(profile, *, mode=_U):
    """planar profile: GN Fill Curve N-gons (.face)."""
    if _loops3d(profile):
        from .words import seledit as _SE
        return _SE.fill3d(profile, mode="ngon" if mode is _U else mode)
    if mode is not _U and mode != "ngon":
        raise ValueError(f"gf.fill(profile, mode={mode!r}): a planar profile fills with N-gons; mode='tris' is the "
                         "3-D loop form (a list of (x, y, z) points)")
    return _shape.face(profile)


def fill_grid(loop, *, span=_U):
    """MeshCoder grid fill (.fill)."""
    if _mc._spec_of(loop) is None:
        # gf-1 only: under the value-type rule a gf.circle / CAD sketch / GN curve carries no
        # MeshCoder Spec -- grid-fill the curve value itself (its polyline), never a MeshCoder reading of the word
        return _fill_grid_curve(loop, None if span is _U or span is None else _count("fill_grid", "span", span))
    if span is _U or span is None:
        return _shape.fill(loop)
    return _fill_grid_island(loop, _count("fill_grid", "span", span))


FILL_GRID_WELD = 1e-4


def _fill_grid_curve(loop, span):
    """gf-1 only: gf.fill_grid on a curve VALUE (no MeshCoder Spec: gf.circle / gf.rect / a CAD
    sketch / a GN curve): the curve realised as its polyline in the world frame (GN Curve to Mesh, no profile), welded
    at FILL_GRID_WELD as MeshCoder's curve2mesh does, every element selected, bpy.ops.mesh.fill_grid(use_interp_simple=
    True[, span=k, offset=0]) -- the operator sequence of the MeshCoder island on the value's own points; handed back
    as a mesh value (edge_ops.handback, no provenance)"""
    import bpy
    from . import edge_ops as _EO
    from . import rt_base as _RB
    pf = _EO._pf()
    try:
        src = loop if not isinstance(loop, (list, tuple)) else pf.nodes.geo.join_geometry(list(loop))
        ob = _RB.item(pf.nodes.execute.execute.to_mesh_object(pf.nodes.geo.curve_to_mesh(curve=src)))
    except Exception as e:  # noqa: BLE001
        raise TypeError(f"gf.fill_grid: the loop must be a curve value or a MeshCoder curve ({type(e).__name__}: "
                        f"{e})"[:300]) from None
    _EO._bake(ob)
    ob.name = _EO._nm()
    if not len(ob.data.edges):
        _EO._drop_obj(ob)
        raise TypeError("gf.fill_grid: the loop has no edge (a curve value or a MeshCoder curve is required)")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    try:
        m = ob.modifiers.new("Weld", "WELD")
        _modpin.pin(m)                    # Blender 5.0.1's defaults first
        m.merge_threshold = FILL_GRID_WELD
        with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
            bpy.ops.object.modifier_apply(modifier=m.name)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        if span is None:
            bpy.ops.mesh.fill_grid(use_interp_simple=True)
        else:
            bpy.ops.mesh.fill_grid(span=int(span), offset=0, use_interp_simple=True)
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(False)
    except Exception:
        if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        _EO._drop_obj(ob)
        raise
    return _EO.handback(ob, like=None)


def _fill_grid_island(loop, span):
    """.fill + .fill_grid's own sequence (realise the Spec in the world, curve -> mesh + weld, select all, grid fill) with the operator's span / offset written"""
    import bpy
    s_ = _mc._spec_of(loop)
    if s_ is None:
        raise TypeError("gf.fill_grid: a MeshCoder curve (pf.shape curve) is required")
    _mc._begin()
    n = _mc._realize(s_, world=True, consumer="gf.fill_grid")
    obj = bpy.data.objects[n]
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if obj.type != "MESH":
        assert obj.type == "CURVE", f"the type of obj is {obj.type} rather than 'CURVE' or 'MESH'"
        _mc.B().curve2mesh(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if span is None:
        bpy.ops.mesh.fill_grid(use_interp_simple=True)
    else:
        bpy.ops.mesh.fill_grid(span=int(span), offset=0, use_interp_simple=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    return _mc._finish(n)


def round_corners(curve, r, *, segments=_U, mode="radius"):
    """mode='offset': the MeshCoder curve bevel (.bevel on a Spec)."""
    if mode == "offset":
        if _mc._spec_of(curve) is None:
            raise TypeError("gf.round_corners(mode='offset') takes a MC curve (bezier / ngon / circle ...)")
        out = _shape.bevel(curve, r, **_given(segments=segments))
        if _ngon2d(curve):
            _NGON2D[id(out)] = out
        return out
    if mode != "radius":
        raise ValueError(f"gf.round_corners(mode={mode!r}): 'radius' (GN Fillet Curve) or 'offset' (MeshCoder)")
    _curve_value(curve, "round_corners(mode='radius')", "the curve")
    return _node("GeometryNodeFilletCurve", {"Curve": curve, "Radius": _real("round_corners", "r", r, lo=0.0),
                                             "Limit Radius": False,
                                             "Count": 8 if segments is _U else _count("round_corners", "segments",
                                                                                      segments)},
                 {"mode": "POLY"})


def bevel(x, w, *, segments=_U):
    """transitional word (deprecated: -> fillet): Bevel modifier on a mesh island (.bevel)"""
    if _mc._spec_of(x) is not None:
        raise TypeError("gf.bevel takes a mesh; a curve's corners are gf.round_corners(..., mode='offset')")
    return _shape.bevel(x, w, **_given(segments=segments))


def thicken(x, t, *, offset=_U, even=_U, rim=_U):
    """the Solidify island (.shell)."""
    ev = False if even is _U else _flag("thicken", "even", even)
    rm = True if rim is _U else _flag("thicken", "rim", rim)
    if not ev and rm:
        return _shape.shell(x, t, **_given(offset=offset))
    return _solidify(x, t, -1 if offset is _U else offset, ev, rm)


def _solidify(x, t, offset, even, rim):
    """MeshCoder's solidify (.solidify: OBJECT mode, rotation / scale applied, a zero thickness adds nothing) with every SOLIDIFY property written, on 's island of x (._mesh_island)"""
    def fn(n):
        import bpy
        ob = bpy.data.objects[n]
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        ob.select_set(False)
        if abs(float(t)) <= 1e-10:
            return
        m = ob.modifiers.new("Solidify", "SOLIDIFY")
        _modpin.pin(m)                        # Blender 5.0.1's defaults first, then SOLIDIFY_PINNED + the call
        for k, v in _R.SOLIDIFY_PINNED.items():
            setattr(m, k, v)
        m.thickness = float(t)
        m.offset = float(offset)
        m.use_even_offset = bool(even)
        m.use_rim = bool(rim)
        name = m.name                         # the modifier is freed by modifier_apply
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier=name)
    return _mc._mesh_island(x, fn)


def cylinder(r, h=_U, *, at=_U, rotation=_U, scale=_U, segments=_U, along=_U, tag=_U, bevel=_U, **legacy):
    _no("cylinder", tag=tag)
    if along is not _U:
        if h is not _U or at is not _U or rotation is not _U or scale is not _U or bevel is not _U or legacy:
            raise TypeError("gf.cylinder(r, along=(a, b), segments=): no h / at / rotation / scale / bevel")
        a, b = along
        return _shape.tube(a, b, r, resolution=64 if segments is _U else segments)
    args = (r,) if h is _U else (r, h)
    return _shape.cylinder(*args, **_given(at=at, rotation=rotation, scale=scale, vertices=segments, bevel=bevel),
                           **legacy)


def cone(r1, r2, h=_U, *, at=_U, rotation=_U, scale=_U, segments=_U, along=_U, tag=_U, bevel=_U, **legacy):
    _no("cone", tag=tag)
    if along is not _U and along is not None:
        if h is not _U or at is not _U or rotation is not _U or scale is not _U or bevel is not _U or legacy:
            raise TypeError("gf.cone(r1, r2, along=(a, b), segments=): no h / at / rotation / scale / bevel")
        try:
            a, b = along
        except (TypeError, ValueError):
            raise TypeError("gf.cone(along=(a, b)): two 3-D points") from None
        a, b = _vec3("cone", "along", a), _vec3("cone", "along", b)
        ra, rb = _real("cone", "r1", r1, lo=0.0), _real("cone", "r2", r2, lo=0.0)
        tip = [k for k, r in ((0, ra), (1, rb)) if _num(r) and r == 0.0]
        if len(tip) == 2:
            raise ValueError("gf.cone(0, 0, along=): both radii are 0 -- a line, not a solid")
        seg = 64 if segments is _U else _count("cone", "segments", segments, 3)
        line = _node("GeometryNodeCurvePrimitiveLine", {"Start": a, "End": b}, {"mode": "POINTS"})
        fac = _node("GeometryNodeSplineParameter", {})._output_socket("factor")
        rad = _node("ShaderNodeMix", {("Factor", 0): fac, ("A", 0): ra, ("B", 0): rb},
                    {"data_type": "FLOAT", "factor_mode": "UNIFORM", "blend_type": "MIX", "clamp_factor": True,
                     "clamp_result": False})
        c = _node("GeometryNodeSetCurveRadius", {"Curve": line, "Selection": True, "Radius": rad})
        prof = _node("GeometryNodeCurvePrimitiveCircle", {"Resolution": seg, "Radius": 1.0}, {"mode": "RADIUS"})
        m = _node("GeometryNodeCurveToMesh", {"Curve": c, "Profile Curve": prof._output_socket("curve"),
                                              "Scale": _node("GeometryNodeInputRadius", {}), "Fill Caps": True})
        if not tip:
            return m
        # A literal 0 radius makes that end's ring `seg` coincident points plus a zero-area
        # cap; Curve to Mesh is ring-major (the ring at a = Index < seg, at b = Index >= seg), so Merge by Distance on
        # that ring alone gives one apex and drops the cap (the primitive cone's counts; Blender 5.0.1 does not merge
        # at distance 0, the selected points coincide exactly: registry.CONE_TIP_MERGE)
        sel = _node("FunctionNodeCompare", {("A", 0): _node("GeometryNodeInputIndex", {}), ("B", 0): seg},
                    {"data_type": "INT", "operation": "LESS_THAN" if tip[0] == 0 else "GREATER_EQUAL",
                     "mode": "ELEMENT"})
        return _node("GeometryNodeMergeByDistance", {"Geometry": m, "Selection": sel, "Distance": _R.CONE_TIP_MERGE},
                     {"mode": "ALL"})
    args = (r1, r2) if h is _U else (r1, r2, h)
    return _shape.cone(*args, **_given(at=at, rotation=rotation, scale=scale, vertices=segments, bevel=bevel),
                       **legacy)


def torus(R, r, *, at=_U, rotation=_U, scale=_U, segments=_U, rings=_U, tag=_U, bevel=_U):
    _no("torus", tag=tag)
    return _shape.torus(R, r, **_given(at=at, rotation=rotation, scale=scale, major_segments=segments,
                                       minor_segments=rings, bevel=bevel))


def place(x, *, at=_U, rotation=_U, scale=_U, matrix=_U):
    """scale, rotate (XYZ Euler), translate (.transform)."""
    if matrix is not _U and matrix is not None:
        return _place_matrix(x, at, rotation, scale, matrix)
    prof = _fresh_profile(x)
    if prof is not None and prof[1] == "circle" and "at" not in prof[3]:
        kw = dict(prof[3])
        kw.update(_given(at=at, rotation=rotation, scale=scale))
        if rotation is _U and scale is _U:
            kw["rotation"] = (0, 0, 0)
        return _shape.circle(*prof[2], **kw)
    spec = _mc._spec_of(x)
    if spec is not None and spec.kind == "ngon" and isinstance(x, _mc.Spec) and prof is not None:
        kw = dict(prof[3])
        kw.update(_given(at=at, rotation=rotation, scale=scale))
        return _shape.ngon(*prof[2], **kw)
    if isinstance(x, _mc.Spec):
        raise TypeError(f"gf.place on a MC {x.kind} curve: not in the v0 runtime (write its points in 3-D)")
    return _shape.place(x, **_given(translation=at, rotation=rotation, scale=scale))


def _matrix4(m):
    """a 4 x 4 affine matrix (rows) of finite numbers, last row (0, 0, 0, 1)"""
    try:
        rows = [[m[i][j] for j in range(4)] for i in range(4)]
        if len(m) != 4 or any(len(m[i]) != 4 for i in range(4)):
            raise TypeError
    except (TypeError, IndexError, KeyError):
        raise TypeError("gf.place(matrix=): a 4 x 4 matrix (rows: nested sequences, mathutils Matrix, numpy (4, 4)) "
                        "or a GN matrix socket") from None
    vals = [[_real("place", "matrix", v) for v in row] for row in rows]
    if any(_socket(v) for row in vals for v in row):
        raise TypeError("gf.place(matrix=): numbers (or one GN matrix socket for the whole matrix)")
    if vals[3] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError(f"gf.place(matrix=): an affine placement has the last row (0, 0, 0, 1), got {vals[3]}")
    return vals


def _place_matrix(x, at, rotation, scale, matrix):
    if at is not _U or rotation is not _U or scale is not _U:
        raise TypeError("gf.place(matrix=): at / rotation / scale cannot be combined with a matrix")
    if isinstance(x, _mc.Spec):
        raise TypeError(f"gf.place(matrix=) on a MC {x.kind} curve: no GN form (write its points / a placement)")
    mat = matrix if _socket(matrix) else _matrix_node(_matrix4(matrix))
    if isinstance(x, list):
        return [_by_matrix(p, mat) for p in x]
    return _by_matrix(x, mat)


def array(x, count, step):
    return _shape.array(x, count, delta=step)


def instances(item, *, at=_U, path=_U, rotation=_U, scale=_U):
    """GN Instance on Points + Realize at points (.instances)."""
    if path is not _U and path is not None:
        if at is not _U and at is not None:
            raise TypeError("gf.instances: at= (points) or path= (a curve), not both")
        _curve_value(path, "instances(path=)", "the path")
        rot = (0.0, 0.0, 0.0) if rotation is _U else (tuple(rotation) if isinstance(rotation, list) else rotation)
        sc = (1.0, 1.0, 1.0) if scale is _U else (tuple(scale) if isinstance(scale, list) else scale)
        pts = _node("GeometryNodeCurveToPoints", {"Curve": path}, {"mode": "EVALUATED"})._output_socket("points")
        inst = _node("GeometryNodeInstanceOnPoints", {"Points": pts, "Selection": True, "Instance": item,
                                                      "Pick Instance": False, "Instance Index": 0, "Rotation": rot,
                                                      "Scale": sc})
        return _node("GeometryNodeRealizeInstances", {"Geometry": inst, "Selection": True, "Realize All": True,
                                                      "Depth": 0})
    if at is _U:
        raise TypeError("gf.instances(item, at=points)")
    return _shape.instances(at, item, **_given(rotation=rotation, scale=scale))


def bend(x, angle, *, axis=_U, at=_U, rotation=_U):
    return _shape.bend(x, angle, **_given(axis=axis, origin=at, rotation=rotation))


def taper(x, factor, *, axis=_U, at=_U, rotation=_U):
    return _shape.taper(x, factor, **_given(axis=axis, origin=at, rotation=rotation))


def curve_deform(x, path, *, axis=_U, at=_U, rotation=_U):
    return _shape.curve_deform(x, path, **_given(axis=axis, origin=at, rotation=rotation))


def mesh(V, F, *, edges=_U, tag=_U):
    """explicit mesh: pf.shape.mesh(V, F) (from_pydata, no merge"""
    _no("mesh", tag=tag)
    if edges is _U or edges is None:
        return _shape.mesh(V, F)
    return _mesh_edges(V, F, edges)


def _int_index(v):
    return isinstance(v, _numbers.Integral) and not isinstance(v, bool)


def _mesh_edges(V, F, E):
    """.mesh's island with from_pydata(V, E, []) (FEATURE_LOWERINGS mesh.edges): vertices float(V) in order, the edges in order as written, no face, Mesh.update(), the object in MeshCoder's frame handed back by ._finish"""
    import bpy
    try:
        nf = len(F)
    except TypeError:
        raise TypeError(f"gf.mesh(V, F, edges=E): F takes a list (F = [] with edges=), got {type(F).__name__}") \
            from None
    if nf:
        raise ValueError("gf.mesh(V, F, edges=E): F must be [] -- a mesh with faces gets its edges from its faces "
                         "(write gf.mesh(V, F)); edges= is the edge-only mesh")
    try:
        verts = [tuple(float(c) for c in v) for v in V]
    except TypeError:
        raise TypeError("gf.mesh(V, [], edges=E): V takes 3-D points") from None
    if any(len(v) != 3 or not all(_math.isfinite(c) for c in v) for v in verts):
        raise ValueError("gf.mesh(V, [], edges=E): every vertex is 3 finite numbers")
    if isinstance(E, (str, bytes)) or not hasattr(E, "__len__"):
        raise TypeError(f"gf.mesh(V, [], edges=E): E takes a list of (i, j) vertex index pairs, got {E!r}")
    if not len(E):
        # gf-1 only: an EMPTY edge list (a program's own edge computation that found no
        # edge) is the vertex-only mesh gf.mesh(V, []) itself
        return _shape.mesh(V, F)
    eds = []
    for k, e in enumerate(E):
        try:
            pair = tuple(e)
        except TypeError:
            raise TypeError(f"gf.mesh(edges=): edge {k} = {e!r} is not an (i, j) pair") from None
        if len(pair) != 2 or not all(_int_index(i) for i in pair):
            raise TypeError(f"gf.mesh(edges=): edge {k} = {e!r} is not a pair of integer vertex indices")
        i, j = int(pair[0]), int(pair[1])
        if not (0 <= i < len(verts) and 0 <= j < len(verts)):
            raise ValueError(f"gf.mesh(edges=): edge {k} = {e!r} indexes outside the {len(verts)} vertices")
        if i == j:
            raise ValueError(f"gf.mesh(edges=): edge {k} = {e!r} is a loop (i == j)")
        eds.append((i, j))
    _MESH_EDGES_CALLS[0] += 1            # an edge-only final result is refused at the entry (_refuse_edge_only)
    _mc._begin()
    n = _mc._nm("m")
    me = bpy.data.meshes.new(n)
    me.from_pydata(verts, eds, [])
    me.update()
    ob = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(ob)
    _, Ci4 = _mc._mats()
    ob.matrix_world = Ci4            # islands live in MeshCoder's frame: _finish maps C4 @ Ci4 = identity
    return _mc._finish(n)


_WRAPPERS = {f.__name__: f for f in (
    circle, arc, rect, ngon, spiral, qbezier, lathe, sweep, tube, loft, fill, fill_grid, round_corners, bevel,
    thicken, cylinder, cone, torus, place, array, instances, bend, taper, curve_deform, mesh)}

def _native_words():
    """{word: the v1 function} of the wired word modules (registry.WORD_MODULES)"""
    out = {}
    for m in _R.WORD_MODULES:
        mod = _importlib.import_module(_names.mod("words." + m))
        for n, vs in mod.IMPLEMENTATIONS.items():
            out[n] = vs["v1"]
    return out


_NATIVE = _native_words()

# words: same objects, wrappers, native v1 words, stubs (registry-driven); a held word is a stub here
_WORDS_SAME, _WORDS_WRAPPED, _WORDS_NATIVE, _WORDS_STUB = [], [], [], []
for _w in _R.WORDS.values():
    if _w.kind in ("namespace", "deferred") and _w.name in ("gn", "tex"):
        continue
    if _w.pf_alias == "same" and _w.delegate is not None:
        globals()[_w.name] = getattr(_shape, _w.delegate["pf"].split(".")[-1])
        _WORDS_SAME.append(_w.name)
    elif _w.name in _WRAPPERS:
        _WORDS_WRAPPED.append(_w.name)
    elif _w.name in _NATIVE and not _w.hold:
        globals()[_w.name] = _NATIVE[_w.name]
        _WORDS_NATIVE.append(_w.name)
    else:
        globals()[_w.name] = _stub(_w.name)
        _WORDS_STUB.append(_w.name)
del _w
if "tex" in _NATIVE and not _R.WORDS["tex"].hold:
    tex = _NATIVE["tex"]


PRELUDE = (
    "from typing import Any, NamedTuple, Annotated\n"
    "import math\n"
    "import mathutils\n"
    "import numpy\n"
    "import numpy as np\n"
    "import bpy\n"
    "import bmesh\n"
    f"from {_names.CORE}.nodes.types import ProcNode, SocketOrVal\n"
    f"from {_names.CORE}.nodes.util.bpy_node_info import NodeDataType\n"
    "import hashlib\n"
    "from collections.abc import Sized\n"
    "from mathutils import Euler, Matrix, Vector\n"
    f"from {_names.PKG} import _core as procfunc\n"
    f"from {_names.CORE}.nodes import types as t\n"
    "import random\n"
    "import itertools\n"
    "import functools\n"
    "import collections\n"
    "import statistics\n"
    "import dataclasses\n"
    "import types\n"
    "import copy\n"
    "import bisect\n"
    "import colorsys\n"
    "import string\n"
    "import operator\n"
    "import contextlib\n"
    "import cmath\n"
    f"from {_names.PKG} import gf_prelude as _gf_prelude\n"
    "gf = _gf_prelude.pf_program(globals())\n"
)
# the STRICT program namespace -- the default of the
# geofunc API and of data builds.  The same lines run (the same imports: the same modules loaded, no line of a program
# moves); the last line then drops every global that is not a program name (registry.PROGRAM_NAMES: gf math np random
# itertools mathutils Vector Matrix Euler bmesh), a dunder or _gf_prelude (gf_prelude.strict_names).  "permissive" =
# PRELUDE as it was (the evaluation of model predictions).
PRELUDE_STRICT = PRELUDE[:-1] + "; _gf_prelude.strict_names(globals())\n"
NAMESPACES = {"strict": PRELUDE_STRICT, "permissive": PRELUDE}


def ensure_prelude(text, namespace="strict"):
    """= the pf prelude's ensure_prelude for the gf-1 profile with PRELUDE (tools/exec_worker.py calls this under gf-1 instead of importing ): the gf text's per-program runtime line and implicit entry from geofunc_rt/gf_prelude.wrap, exactly as ensure_prelude adds them"""
    if namespace not in NAMESPACES:
        raise ValueError(f"program namespace {namespace!r}: one of {sorted(NAMESPACES)}")
    from . import gf_prelude
    try:
        gf_prelude.note_executor()
        pro, epi = gf_prelude.wrap(text)
    except Exception as e:  # noqa: BLE001
        # the program's own error -- it never runs without its runtime line and implicit
        # entry (before: pro = epi = "" and the program ran with no entry: an empty or whole-scene export)
        raise RuntimeError(f"prelude: {type(e).__name__}: {e}") from e
    return NAMESPACES[namespace] + "\n" + pro + text + epi


def _reset():
    """per program: forget the fresh-profile records and the sketch-plane ngon table (.reset clears the pf side, 's registries)."""
    _PROFILES.clear()
    _NGON2D.clear()
    _mc.reset()


class _IslandEntryRefused(RuntimeError):
    """gf.island ran in a program whose implicit entry is 'call' (registry ISLAND_ENTRY, )"""


class _EdgeOnlyResultRefused(RuntimeError):
    """gf.mesh(V, [], edges=E) or gf.circle_ring ran and the program's final result has no face (registry FEATURE_LOWERINGS mesh.edges, ): an edge-only mesh is an intermediate, its export would be an empty GLB"""


class _EmptyScatterResultRefused(RuntimeError):
    """gf.scatter ran and the program's final result has no vertex: no copy landed
    (a surface too small for the density), its export would be an empty GLB -- refuse:scatter(empty_result)"""


# the counters of this process (never reset; compared around a run by _run_entry):
_MESH_EDGES_CALLS = [0]              # gf.mesh(V, [], edges=E) calls
_RING_CALLS = [0]
_SCATTER_CALLS = [0]                 # gf.scatter calls
#                                      (geofunc_rt/words/points.py increments the last two)


def _entry_counts():
    """the edge-only / scatter counters at the start of a run (_refuse_edge_only compares against them)"""
    return (_MESH_EDGES_CALLS[0], _RING_CALLS[0], _SCATTER_CALLS[0])


def _entry_reason(geometry):
    """the 'call' entry's triggers for the refusal message: escape.entry_call_reason_text on the program's own source
    (the file runpy ran, read through linecache; 'unknown' for a text without a file, e.g. an in-process exec)"""
    import linecache as _lc
    import sys as _sys
    m = _sys.modules.get(_names.mod("words.escape"))
    f = getattr(m, "entry_call_reason_text", None) if m is not None else None
    if f is None:
        return "entry reason unknown"
    try:
        fn = geometry.__code__.co_filename
        lines = _lc.getlines(fn) if fn and not fn.startswith("<") else []
        return f(_program_text(lines))
    except Exception as e:  # noqa: BLE001  (a message, never a second failure)
        return f"entry reason unknown ({type(e).__name__})"


def _program_text(lines):
    """the program's own text inside an executor's run file (lines): what follows the per-program runtime line
    `gf = _gf_prelude.begin(globals(), ...)` that geofunc_rt/gf_prelude.wrap puts after the prelude, without the entry
    line wrap appends -- so the reasons' line numbers are the program's; a file without that line is used whole"""
    i = max((k for k, ln in enumerate(lines) if ln.startswith("gf = _gf_prelude.begin(globals(), ")), default=-1)
    body = list(lines[i + 1:])
    while body and not body[-1].strip():
        body.pop()
    if body and body[-1].startswith("_gf_prelude.entry(globals(), "):
        body.pop()
    return "".join(body)


def _faceless(res):
    """True when `res` is a mesh object -- a procfunc asset (to_mesh_object's pt.MeshObject) or a bpy object -- or a
    list of them, with no face at all; anything else -> False (an unrealised value under 'call' is the exporter's
    business)"""
    from ._core import types as _pft
    objs = list(res) if isinstance(res, (list, tuple)) else [res]
    objs = [o.item() if isinstance(o, _pft.BlenderAsset) else o for o in objs]
    if not objs or not all(getattr(o, "type", None) == "MESH" and getattr(o, "data", None) is not None
                           and hasattr(o.data, "polygons") for o in objs):
        return False
    return all(len(o.data.polygons) == 0 for o in objs)


def _empty_result(res):
    """True when `res` is a mesh object (or a list of them, as _faceless) that holds no geometry: no vertex at all, or
    procfunc's placeholder for an EMPTY realised geometry (to_mesh_object returns mesh_single_vertex(): one vertex at
    the origin, no edge, no face, its mesh named after that function) -- the executor would export that one vertex"""
    from ._core import types as _pft
    objs = list(res) if isinstance(res, (list, tuple)) else [res]
    objs = [o.item() if isinstance(o, _pft.BlenderAsset) else o for o in objs]
    if not objs or not all(getattr(o, "type", None) == "MESH" and getattr(o, "data", None) is not None
                           and hasattr(o.data, "vertices") for o in objs):
        return False

    def empty(me):
        if len(me.vertices) == 0:
            return True
        return (len(me.vertices) == 1 and len(me.edges) == 0 and len(me.polygons) == 0
                and me.name.startswith("mesh_single_vertex") and tuple(me.vertices[0].co) == (0.0, 0.0, 0.0))
    return all(empty(o.data) for o in objs)


def _refuse_edge_only(res, e0):
    """the shared entry's empty-export refusals (e0 = _entry_counts() before the run)."""
    mesh, ring, scat = (_MESH_EDGES_CALLS[0] != e0[0], _RING_CALLS[0] != e0[1], _SCATTER_CALLS[0] != e0[2])
    if (mesh or ring) and _faceless(res):
        if ring:
            raise _EdgeOnlyResultRefused(
                "gf.circle_ring ran and the program's final result has no face: a ring is an edge-only intermediate "
                "(mesh to curve, extrude edges, a fill island, ...), its export would be an empty GLB -- refused "
                "(registry FEATURE_LOWERINGS mesh.edges; refuse:circle_ring(edge_only_result))")
        raise _EdgeOnlyResultRefused(
            "gf.mesh(V, [], edges=E) ran and the program's final result has no face: an edge-only mesh is an "
            "intermediate (mesh to curve, extrude_mesh mode='EDGES', ...), its export would be an empty GLB -- refused "
            "(registry FEATURE_LOWERINGS mesh.edges)" + " (refuse:mesh(edge_only_result))")
    if scat and _empty_result(res):
        raise _EmptyScatterResultRefused(
            "gf.scatter ran and the program's final result is empty (no vertex): no copy landed on the surface "
            "(density x area too small), its export would be an empty GLB (procfunc's one-vertex placeholder) -- "
            "refused (refuse:scatter(empty_result))")


def _island_calls():
    """geofunc_rt/words/escape.island_calls() when that module is loaded (0 otherwise: no island can have run)"""
    import sys as _sys
    m = _sys.modules.get(_names.mod("words.escape"))
    f = getattr(m, "island_calls", None) if m is not None else None
    return f() if f is not None else 0


def _run_entry(namespace, mode):
    """Bind namespace['asset_result'] exactly as the stripped pf entry line did."""
    geometry = namespace["geometry"]
    e0 = _entry_counts()
    if mode == "node_function":
        res = _nodes.execute.execute.to_mesh_object(_nodes.node_function(geometry)())
        _refuse_edge_only(res, e0)
        namespace["asset_result"] = res
    elif mode == "call":
        n0 = _island_calls()
        res = geometry()
        if _island_calls() != n0:
            raise _IslandEntryRefused(
                "gf.island ran in a program whose implicit entry is 'call' -- " + _entry_reason(geometry) + " -- its "
                "result cannot be exported: refused (registry ISLAND_ENTRY: bmesh only inside the island fn itself; no "
                "bpy, gf.x / gf.ops or object maker anywhere in an island text)")
        _refuse_edge_only(res, e0)
        namespace["asset_result"] = res
    else:
        raise ValueError(mode)
    return namespace["asset_result"]


# DEPRECATED aliases for an older executor that calls gf_ns.reset() / gf_ns.run_entry(): they
# resolve through __getattr__ only (not module globals, not in dir(gf), never in the lint allow-list) until that
# worker moves to geofunc_rt.gf_exec -- then delete this table.
_COMPAT = {"reset": _reset, "run_entry": _run_entry}


def __getattr__(name):
    if name in _COMPAT:
        return _COMPAT[name]
    if name in _R.RETIRED:
        alt = _R.RETIRED[name]
        raise AttributeError(f"gf.{name} is retired (spec 5.13)" + (f": use {alt}" if alt else "")
                             + f"; the frozen pf form is gf.v0.{name}")
    raise AttributeError(f"gf has no word {name!r} ({_names.PKG}/registry.py)")
