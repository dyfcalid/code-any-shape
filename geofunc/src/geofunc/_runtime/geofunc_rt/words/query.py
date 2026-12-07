"""GeoFunc words: attributes and queries (spec 5.8 `attr` / `parts` / `largest`, 5.9).
New words, NATIVE from birth (op version v1).

    attr(x, name, value, *, domain='point')     Store Named Attribute (GN) -- or a mesh island for a field function /
                                                 a selector value; crease_edge / crease_vert are what SUBSURF reads
    bounds(x)                -> (lo, hi)         IMMEDIATE: GN Bounding Box (Use Radius off) of the realised value
    count(x, *, domain='point') -> int           IMMEDIATE: GN Domain Size
    align(x, *, center=None, floor=False)        bounds now -> GN Transform Geometry by the literal translation
    fit(x, size)                                 bounds now -> GN Transform Geometry by the literal scale (about 0)
    parts(x)                 -> [Mesh, ...]      IMMEDIATE: GN Mesh Island on the realised value -> one concrete mesh
                                                 (island exit, canonical order) -> GN Separate Geometry per island,
                                                 sorted by bounding-box min corner (lexicographic)
    largest(x)               -> Mesh             IMMEDIATE: the part of greatest volume (every part with faces closed)
                                                 or area

Immediate evaluation (spec 3: queries evaluate the value now).  `_probe` builds a NEW node graph that READS the value
(Realize Instances -> Bounding Box / Domain Size per component -> Store Named Attribute on a one-vertex Mesh Line
carrier), lets procfunc build a node group from it and apply it to a temporary one-vertex object
(`to_mesh_object`), reads the stored numbers and deletes the object and its mesh.  procfunc ProcNodes are immutable
compute-graph nodes: a probe adds consumer nodes to a separate graph and never changes the value's own nodes, so the
value's later geometry (the program's export, any later word) is unchanged -- checked by A/B test cases
(a program with and without the queries exports identical geometry, element order
included).  The probe sees the value as evaluated at query time: for a value whose evaluation is itself not
deterministic (a FLOAT boolean, registered nondet rows, spec 8.1) the numbers describe that evaluation.  A gf.x
object is read through a temporary world-frame copy (edge_ops.realize's copy: matrix baked, modifiers dropped), deleted
after the read.  `bounds` is the WORLD axis-aligned box of that geometry: equal to bpy's `.dimensions` / `bound_box`
only for an object with identity rotation / scale (`.dimensions` is the object-local box times the scale).
`parts` realises the value ONCE into a concrete island object and separates from that object, so its parts never
depend on a later re-evaluation (an EXACT boolean's element order varies between evaluations: spec 8.1).

Scene hygiene.  Every word runs in `_scoped`: the Blender context it found -- the active
object and the selection, which procfunc's to_mesh_object and edge_ops.realize change -- is restored when it returns
or raises, and the node groups its own evaluations made (procfunc's `wrapper` / `to_mesh_object`, user-less once
applied) are removed.  Objects: bounds / count leave none; align / fit / attr keep exactly one hand-back copy per gf.x
object they consume (none for a GN value, except attr's island route: one); parts / largest keep the one island
object.  Kept objects are left unselected and inactive.

Lowering never inherits Blender defaults (spec 5): every node input is set (NODE_INPUTS); notably Bounding Box's
`Use Radius` (5.0 default True: point clouds / curves would grow by their radius) is set False.

Island exits canonicalise element order (spec 8.1; `canon_exit`): faces sorted by their rotation-invariant vertex
key (the vertex tuple started at its lowest vertex, compat50's UV-sphere rule), edges by vertex pair, vertices kept;
each face keeps its OWN corner order (rotating it would change the triangulation of a non-planar quad, i.e. the
exported geometry); every generic attribute is carried.  A mesh the rebuild cannot carry exactly (string / byte-colour
attributes, shape keys, vertex groups, duplicate edges, faces repeating a vertex) is left as it is (event
`canon_skipped`).

Error semantics (spec 8.4): illegal arguments raise (ValueError / TypeError) before any geometry is built; attr on a
domain the (non-empty) value has no element of raises ValueError (Blender's Store Named Attribute would be a silent
no-op); Blender's builtin names have a fixed domain / type (IMPLIED: written like the crease names) or are refused
(RESERVED_NAMES); an empty selector value in attr = no-op (input returned) + `empty_sel` event, an empty value = no-op +
`empty_value`; bounds / align / fit / largest of an empty value raise ValueError; count of an empty value is 0; parts
of an empty value is []; largest of a value with no faces raises.  Events go to the runtime recorder
(runtime.STATE.recorder.event -> program_stats()).

Module level: stdlib + numpy + geofunc_rt.sel / edge_ops (stdlib + numpy at import); bpy / bmesh / procfunc / the
runtime are imported lazily (Blender's bundled Python).
"""
from __future__ import annotations

import functools
import math
import numbers
import re

import numpy as np

from .. import edge_ops as E
from .. import sel as S

VERSION = "gf_words_query-2026-10-17"

DOMAINS = {"point": "POINT", "edge": "EDGE", "face": "FACE", "corner": "CORNER", "curve": "CURVE",
           "instance": "INSTANCE"}
MESH_DOMAINS = ("POINT", "EDGE", "FACE", "CORNER")
# Names whose domain and type Blender fixes: a Store Named Attribute / attributes.new with another domain
# or type is silently dropped (material_index FLOAT, sharp_edge on POINT) or fails (sharp_face from a field function).
# name -> (domain, data_type, value range or None).  The registry default domain 'point' means "the name's own
# domain" (G5: writing the default changes nothing); another domain raises.  Numbers are stored as the fixed type
# (an int crease as FLOAT); a bool is never a number here and a number never a bool.  spec 5.8: SUBSURF reads
# crease_edge / crease_vert (Blender 4.0+), BEVEL bevel_weight_edge / bevel_weight_vert (4.3+); material_index /
# sharp_face / sharp_edge are the mesh builtins; radius / tilt the curve / point-cloud builtins.
IMPLIED = {"crease_edge": ("EDGE", "FLOAT", (0.0, 1.0)), "crease_vert": ("POINT", "FLOAT", (0.0, 1.0)),
           "bevel_weight_edge": ("EDGE", "FLOAT", (0.0, 1.0)), "bevel_weight_vert": ("POINT", "FLOAT", (0.0, 1.0)),
           "material_index": ("FACE", "INT", (0, None)), "sharp_face": ("FACE", "BOOLEAN", None),
           "sharp_edge": ("EDGE", "BOOLEAN", None), "radius": ("POINT", "FLOAT", (0.0, None)),
           "tilt": ("POINT", "FLOAT", None)}
RESERVED_PREFIXES = (".", "gf_")      # Blender internals; runtime attributes (gf_tag, gf_role, ... edge_ops ATTR)
# moving points is deform / place, not attr; the rest are Blender builtins that DEFINE geometry (instance placement,
# curve type / handles / knots / resolution / cyclic) or shading normals: written by their own words, never by attr
RESERVED_NAMES = ("position", "instance_transform", "handle_left", "handle_right", "handle_type_left",
                  "handle_type_right", "curve_type", "normal_mode", "knots_mode", "nurbs_order", "nurbs_weight",
                  "resolution", "cyclic", "custom_normal", "surface_uv_coordinate")
_PROC_NG = re.compile(r"^(wrapper|to_mesh_object)(\.\d+)?$")   # procfunc's to_mesh_object node groups
NAME_MAX = 63
INT32 = (-2 ** 31, 2 ** 31 - 1)
ISLAND_ATTR = "gf_q_island"          # transient POINT INT on a parts island object (removed from every part)


# ================================================================================================ small helpers
def _event(op, kind, detail=None):
    try:
        from .. import runtime as RT
        RT.STATE.recorder.event(op, kind, detail)
    except Exception:  # noqa: BLE001  (outside the runtime: no recorder)
        pass


def _num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _nt():
    from .._core.nodes import types as nt
    return nt


def _geo():
    from .. import _core as pf
    return pf.nodes.geo


def _node(node_type, inputs, attrs):
    """one GN node with EVERY input / property given (spec 5: no inherited Blender default)"""
    return _nt().ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=attrs)


def _is_gn(x):
    try:
        return isinstance(x, _nt().ProcNode)
    except ImportError:  # pragma: no cover
        return False


def _is_obj(x):
    try:
        import bpy
        if isinstance(x, bpy.types.Object):
            return True
    except ImportError:  # pragma: no cover
        pass
    return hasattr(x, "_item")


def _spec_only(x):
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        return isinstance(x, _mc.Spec)
    except ImportError:  # pragma: no cover
        return False


def _check_value(word, x):
    """TypeError unless x is a gf geometry value (or a non-empty list of them)"""
    if isinstance(x, (list, tuple)):
        if not x:
            raise TypeError(f"gf.{word}: an empty list is not a value")
        for p in x:
            _check_value(word, p)
        return
    if _is_gn(x) or _is_obj(x):
        return
    if _spec_only(x):
        raise TypeError(f"gf.{word}: a MeshCoder curve spec (gf.ngon / gf.bezier / ... in v0) has no GN geometry; "
                        "query the mesh made from it")
    raise TypeError(f"gf.{word}: needs a gf value (Mesh / Group / Profile / Path / Points), got {type(x).__name__}")


def _as_gn(x):
    """the GN socket of a checked value: a list joins its pieces (Join Geometry), a gf.x object is copied + baked and
    handed back (edge_ops.realize / handback: Object Info, RELATIVE)"""
    if isinstance(x, (list, tuple)):
        parts = [_as_gn(p) for p in x]
        return parts[0] if len(parts) == 1 else _node("GeometryNodeJoinGeometry", {"Geometry": parts}, {})
    if _is_gn(x):
        return x
    return E.handback(E.realize(x))


def _realized(g):
    return _node("GeometryNodeRealizeInstances", {"Geometry": g, "Selection": True, "Realize All": True, "Depth": 0},
                 {})


def _store(g, name, value, domain, data_type):
    """Store Named Attribute with every input set (Selection True, Name, Value, domain, data_type); data_type None =
    procfunc resolves it from the value socket's type at construction (a gf.gn field), never Blender's FLOAT default"""
    if data_type is None:
        return _geo().store_named_attribute(g, name=name, selection=True, value=value, domain=domain, data_type=None)
    return _node("GeometryNodeStoreNamedAttribute",
                 {"Geometry": g, "Selection": True, "Name": name, "Value": value},
                 {"domain": domain, "data_type": data_type})


def _to_object(g):
    """evaluate a GN mesh value into a temporary bpy object (procfunc to_mesh_object: a NODES modifier applied to a
    one-vertex object); the caller deletes it or keeps it as an island object"""
    from .. import _core as pf
    from .. import rt_base
    return rt_base.item(pf.nodes.execute.execute.to_mesh_object(g))


# ================================================================================================ scene hygiene
def _scoped(fn):
    """Run a word so that the Blender state a program can see is as the word found it:
    the active object and the selection are restored (procfunc's to_mesh_object makes its result active and
    selected, edge_ops.realize deselects every object; a later active() / selected() / bpy.context
    read must not see that), and the procfunc node groups the word's evaluations made (`wrapper` / `to_mesh_object`,
    user-less once their modifier is applied) are removed.  Outside Blender (static tests) it is a plain call."""
    @functools.wraps(fn)
    def word(*a, **k):
        try:
            import bpy
            vl = bpy.context.view_layer
        except (ImportError, AttributeError):
            return fn(*a, **k)
        saved = (vl, vl.objects.active, {o.as_pointer() for o in vl.objects if o is not None and o.select_get()},
                 {g.as_pointer() for g in bpy.data.node_groups})
        try:
            return fn(*a, **k)
        finally:
            _restore(*saved)
    return word


def _restore(vl, active, selected, groups):
    import bpy
    for o in vl.objects:
        if o is None:          # a base of an object removed since the view layer last synced (a probe object)
            continue
        want = o.as_pointer() in selected
        if o.select_get() != want:
            try:
                o.select_set(want)
            except RuntimeError:  # pragma: no cover  (an object outside the view layer)
                pass
    try:
        if vl.objects.active != active:
            vl.objects.active = active
    except (ReferenceError, RuntimeError, TypeError):  # pragma: no cover
        pass
    made = [g for g in bpy.data.node_groups if g.as_pointer() not in groups and _PROC_NG.match(g.name)]
    for g in sorted(made, key=lambda g: not g.name.startswith("wrapper")):      # the wrapper holds to_mesh_object
        if g.users == 0:
            bpy.data.node_groups.remove(g)


def _temp_copy(x):
    """a world-frame copy of a gf.x object for an immediate read (edge_ops.realize's copy -- matrix baked, modifiers
    dropped -- without its island bookkeeping); the caller deletes it"""
    from .. import rt_base
    src = rt_base.item(x)
    if getattr(src, "type", "") != "MESH":
        raise TypeError(f"gf query words need a mesh, got a {getattr(src, 'type', type(src).__name__)} object")
    return E._bake(E._copy_obj(src))


def _obj_geometry(ob):
    """GN geometry of a concrete object (Object Info, RELATIVE: world frame on the identity-matrix carrier)"""
    return _node("GeometryNodeObjectInfo", {"Object": _wrap(ob), "As Instance": False},
                 {"transform_space": "RELATIVE"})._output_socket("geometry")


def _with_source(x, fn):
    """fn(the GN socket of a checked value) for an IMMEDIATE read: a list joins its pieces (Join Geometry), a gf.x
    object is read through a temporary copy that is deleted afterwards -- no object outlives the read"""
    temps = []

    def src(v):
        if isinstance(v, (list, tuple)):
            gs = [src(p) for p in v]
            return gs[0] if len(gs) == 1 else _node("GeometryNodeJoinGeometry", {"Geometry": gs}, {})
        if _is_gn(v):
            return v
        ob = _temp_copy(v)
        temps.append(ob)
        return _obj_geometry(ob)
    try:
        return fn(src(x))
    finally:
        for ob in temps:
            E._drop_obj(ob)


# ================================================================================================ the probe
_PROBE_FIELDS = (("min", "FLOAT_VECTOR"), ("max", "FLOAT_VECTOR"), ("mesh_point", "INT"), ("mesh_edge", "INT"),
                 ("mesh_face", "INT"), ("mesh_corner", "INT"), ("curve_point", "INT"), ("curve_spline", "INT"),
                 ("cloud_point", "INT"), ("instance", "INT"))


def _probe(g):
    """Evaluate the GN value g NOW (see the module doc): its realised bounding box and its domain sizes per component.
    Returns {'min': (3,), 'max': (3,), 'mesh_point': n, ..., 'instance': n (top-level, before realising),
    'points': mesh + curve + point-cloud points}.  The value's own nodes are only read."""
    gr = _realized(g)
    bb = _node("GeometryNodeBoundBox", {"Geometry": gr, "Use Radius": False}, {})
    ds = {c: _node("GeometryNodeAttributeDomainSize", {"Geometry": gr}, {"component": c})
          for c in ("MESH", "CURVE", "POINTCLOUD")}
    di = _node("GeometryNodeAttributeDomainSize", {"Geometry": g}, {"component": "INSTANCES"})
    socks = {"min": bb._output_socket("min"), "max": bb._output_socket("max"),
             "mesh_point": ds["MESH"]._output_socket("point_count"),
             "mesh_edge": ds["MESH"]._output_socket("edge_count"),
             "mesh_face": ds["MESH"]._output_socket("face_count"),
             "mesh_corner": ds["MESH"]._output_socket("face_corner_count"),
             "curve_point": ds["CURVE"]._output_socket("point_count"),
             "curve_spline": ds["CURVE"]._output_socket("spline_count"),
             "cloud_point": ds["POINTCLOUD"]._output_socket("point_count"),
             "instance": di._output_socket("instance_count")}
    carrier = _node("GeometryNodeMeshLine", {"Count": 1, "Start Location": (0.0, 0.0, 0.0), "Offset": (0.0, 0.0, 0.0)},
                    {"mode": "OFFSET", "count_mode": "TOTAL"})
    for k, dt in _PROBE_FIELDS:
        carrier = _store(carrier, "gf_q_" + k, socks[k], "POINT", dt)
    ob = _to_object(carrier)
    try:
        attrs = ob.data.attributes
        out = {}
        for k, dt in _PROBE_FIELDS:
            a = attrs.get("gf_q_" + k)
            if a is None or len(a.data) != 1:
                raise RuntimeError(f"gf query probe: attribute gf_q_{k} missing from the probe result")
            out[k] = np.array(a.data[0].vector, dtype=np.float64) if dt == "FLOAT_VECTOR" else int(a.data[0].value)
    finally:
        E._drop_obj(ob)
    out["points"] = out["mesh_point"] + out["curve_point"] + out["cloud_point"]
    return out


# ================================================================================================ canonical exit
_ATTR_IO = {"FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
            "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, np.float32),
            "FLOAT2": ("vector", 2, np.float32), "FLOAT_COLOR": ("color", 4, np.float32),
            "QUATERNION": ("value", 4, np.float32), "FLOAT4X4": ("value", 16, np.float32),
            "INT16_2D": ("value", 2, np.int32), "INT32_2D": ("value", 2, np.int32)}


def _read_attr(a, n):
    key, w, dt = _ATTR_IO[a.data_type]
    if dt is bool:
        buf = [False] * n
        a.data.foreach_get(key, buf)
        return np.array(buf, dtype=bool)
    buf = np.empty(n * w, dtype=dt)
    a.data.foreach_get(key, buf)
    return buf.reshape(n, w) if w > 1 else buf


def _write_raw(a, vals):
    key = _ATTR_IO[a.data_type][0]
    if vals.dtype == bool:
        a.data.foreach_set(key, vals.tolist())
    else:
        a.data.foreach_set(key, np.ascontiguousarray(vals).ravel())


def canon_exit(me):
    """Canonical element order at an island exit (spec 8.1): faces sorted by the rotation-invariant vertex key, edges
    by vertex pair, vertices and each face's own corner order kept, every generic attribute carried (POINT as is,
    EDGE by vertex pair, FACE / CORNER by the face permutation).  Returns True when rebuilt; False (+ event
    canon_skipped) when the mesh holds data the rebuild cannot carry exactly."""
    nv, ne, nf, nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    if nf == 0 and ne == 0:
        return False
    why = None
    if me.shape_keys is not None:
        why = "shape_keys"
    attrs = []
    for a in me.attributes:
        if a.name.startswith(".") or a.name == "position":
            continue
        if a.data_type not in _ATTR_IO:
            why = why or f"attribute {a.name!r} {a.data_type}"
            continue
        attrs.append((a.name, a.domain, a.data_type))
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    ev = np.empty(ne * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(ne, 2)
    lv = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    st = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_start", st)
    tt = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_total", tt)
    if why is None and nv and any(len(v.groups) for v in me.vertices):     # deform weights: not attributes
        why = "vertex_groups"
    ekey = np.sort(ev, axis=1)
    if why is None and ne and len(np.unique(ekey, axis=0)) != ne:
        why = "duplicate_edges"
    faces = []
    for p in range(nf):
        ids = lv[st[p]:st[p] + tt[p]].tolist()
        if len(set(ids)) != len(ids):
            why = why or "face_repeats_vertex"
            break
        k = ids.index(min(ids))
        faces.append((tuple(ids[k:] + ids[:k]), p, ids))
    if why is not None:
        _event("canon_exit", "canon_skipped", why)
        return False
    faces.sort(key=lambda f: (f[0], f[1]))
    forder = np.array([f[1] for f in faces], dtype=np.int64)
    eorder = np.lexsort((ekey[:, 1], ekey[:, 0])) if ne else np.zeros(0, dtype=np.int64)
    corner_src = np.concatenate([np.arange(st[p], st[p] + tt[p]) for p in forder]) if nf else np.zeros(0, np.int64)
    saved = {}
    for name, dom, dt in attrs:
        a = me.attributes[name]
        n = {"POINT": nv, "EDGE": ne, "FACE": nf, "CORNER": nl}.get(dom)
        if n is None:
            _event("canon_exit", "canon_skipped", f"attribute {name!r} on {dom}")
            return False
        saved[name] = (dom, dt, _read_attr(a, n))
    uv_active = me.uv_layers.active.name if me.uv_layers.active is not None else None
    me.clear_geometry()
    me.from_pydata(co.reshape(nv, 3).tolist(), ekey[eorder].tolist(), [f[2] for f in faces], shade_flat=False)
    if len(me.edges) != ne or len(me.polygons) != nf or len(me.loops) != nl:
        raise RuntimeError(f"gf canon_exit: rebuild changed the element counts ({ne}/{nf}/{nl} -> "
                           f"{len(me.edges)}/{len(me.polygons)}/{len(me.loops)})")
    ev2 = np.empty(ne * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev2)
    ek2 = np.sort(ev2.reshape(ne, 2), axis=1)
    pos2 = {(int(a), int(b)): i for i, (a, b) in enumerate(ek2.tolist())}
    edge_new = np.array([pos2[(int(a), int(b))] for a, b in ekey.tolist()], dtype=np.int64) if ne else \
        np.zeros(0, dtype=np.int64)                         # old edge -> new edge
    for name, (dom, dt, vals) in saved.items():
        old = me.attributes.get(name)
        if old is not None:
            me.attributes.remove(old)
        a = me.attributes.new(name, dt, dom)
        if dom == "POINT":
            new = vals
        elif dom == "EDGE":
            new = np.empty_like(vals)
            new[edge_new] = vals
        elif dom == "FACE":
            new = vals[forder]
        else:
            new = vals[corner_src]
        _write_raw(a, new)
    if uv_active is not None and me.uv_layers.get(uv_active) is not None:
        me.uv_layers.active = me.uv_layers[uv_active]
    me.update()
    return True


# ================================================================================================ attr
def _domain(word, domain):
    if not isinstance(domain, str) or domain not in DOMAINS:
        raise ValueError(f"gf.{word}: domain {domain!r}; one of {sorted(DOMAINS)}")
    return DOMAINS[domain]


def _check_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError(f"gf.attr: name must be a non-empty string, got {name!r}")
    if len(name) > NAME_MAX:
        raise ValueError(f"gf.attr: name {name!r} longer than {NAME_MAX} characters")
    if name in RESERVED_NAMES or name.startswith(RESERVED_PREFIXES):
        raise ValueError(f"gf.attr: {name!r} is reserved (Blender internals '.', runtime attributes 'gf_', "
                         "'position': move points with gf.deform / gf.place; Blender builtins that define geometry "
                         "-- instance_transform, curve type / handles / knots / resolution / cyclic -- or shading "
                         "normals are written by their own words)")


def _range_ok(name, vals, rng):
    """ValueError unless every value lies in the builtin name's range (lo, hi); hi None = no upper bound"""
    if rng is None:
        return
    lo, hi = rng
    a = np.asarray(vals, dtype=np.float64)
    if a.size and ((lo is not None and a.min() < lo) or (hi is not None and a.max() > hi)):
        span = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"gf.attr: {name!r} values must lie in {span} (Blender clamps them), got "
                         f"[{a.min()}, {a.max()}]")


def _builtin_const(value, spec, name):
    """(data_type, value) of a constant written to a builtin name: its fixed type, never a bool for a number or a
    number for a bool; an int becomes FLOAT for a FLOAT name; ranges checked"""
    _dom, dt, rng = spec
    if isinstance(value, (bool, np.bool_)):
        if dt != "BOOLEAN":
            raise ValueError(f"gf.attr: {name!r} takes a number, not a bool")
        return dt, bool(value)
    if dt == "BOOLEAN":
        raise ValueError(f"gf.attr: {name!r} takes a bool (True / False), got {value!r}")
    if dt == "INT":
        if not isinstance(value, numbers.Integral):
            raise ValueError(f"gf.attr: {name!r} takes an integer, got {value!r}")
        v = int(value)
        if not INT32[0] <= v <= INT32[1]:
            raise ValueError(f"gf.attr: integer value {v} outside int32")
    else:
        if not isinstance(value, numbers.Real):
            raise ValueError(f"gf.attr: {name!r} takes one number, got {value!r}")
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"gf.attr: value {value!r} is not finite")
    _range_ok(name, [v], rng)
    return dt, v


def _const_type(value, spec, name="the name"):
    """(data_type, socket value) of a constant attribute value, or None when value is not a constant.  spec: the
    name's IMPLIED (domain, data_type, range), or None for a generic name (the type follows the value)"""
    if spec is not None and not isinstance(value, (tuple, list, np.ndarray)) and not isinstance(value, str):
        return _builtin_const(value, spec, name)
    if spec is not None and isinstance(value, (tuple, list, np.ndarray)):
        raise ValueError(f"gf.attr: {name!r} takes one {spec[1].lower()} value, not a vector / per-element values")
    if isinstance(value, (bool, np.bool_)):
        return "BOOLEAN", bool(value)
    if isinstance(value, numbers.Integral):
        v = int(value)
        if not INT32[0] <= v <= INT32[1]:
            raise ValueError(f"gf.attr: integer value {v} outside int32")
        return "INT", v
    if isinstance(value, numbers.Real):
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"gf.attr: value {value!r} is not finite")
        return "FLOAT", v
    if isinstance(value, (tuple, list)) or (isinstance(value, np.ndarray) and value.shape == (3,)):
        vals = list(value)
        if len(vals) != 3 or not all(_num(c) or isinstance(c, np.floating) for c in vals):
            raise TypeError("gf.attr: a vector value is three numbers (FLOAT_VECTOR); per-element values are a "
                            "field function p -> array, never a list / array indexed by element")
        vv = tuple(float(c) for c in vals)
        if not all(math.isfinite(c) for c in vv):
            raise ValueError(f"gf.attr: value {value!r} is not finite")
        return "FLOAT_VECTOR", vv
    if isinstance(value, np.ndarray):
        raise TypeError("gf.attr: per-element arrays are index-dependent (spec 3: Sel / Field carry no indices); "
                        "write a field function p -> array or use gf.with_vertices")
    return None


_DOM_SIZE = {"POINT": "points", "EDGE": "mesh_edge", "FACE": "mesh_face", "CORNER": "mesh_corner",
             "CURVE": "curve_spline", "INSTANCE": "instance"}


def _is_empty(info):
    return info["points"] == 0 and info["instance"] == 0


def _domain_present(word, info, dom):
    """ValueError when the (non-empty) value has no element on dom (Blender's Store Named Attribute on an
    absent domain -- curve / instance on a mesh, face on a curve or a wire mesh -- is a silent no-op)"""
    if info[_DOM_SIZE[dom]] == 0:
        have = ", ".join(f"{k} {info[v]}" for k, v in (("points", "points"), ("edges", "mesh_edge"),
                                                      ("faces", "mesh_face"), ("corners", "mesh_corner"),
                                                      ("curves", "curve_spline"), ("instances", "instance")))
        raise ValueError(f"gf.{word}: the value has no {dom.lower()} elements ({have}); an attribute there would be "
                         "a silent no-op")


@_scoped
def attr(x, name, value, *, domain="point"):
    """Store a numeric named attribute on every element of `domain` (spec 5.8).  value: a number (bool -> BOOLEAN,
    int -> INT, float -> FLOAT), three numbers (FLOAT_VECTOR) or a gf.gn field socket -> GN Store Named Attribute on
    the value (lazy); a field function fn(p) -> array (p.x / p.y / p.z / p.center, p.length on edges, p.area on faces,
    as gf.sel.where) or a gf.sel selector (BOOLEAN) -> a mesh island that evaluates it on the value's own elements.
    Builtin names (IMPLIED: crease_edge / crease_vert -- what SUBSURF reads --, bevel weights, material_index,
    sharp_face / sharp_edge, radius, tilt) are stored on their fixed domain with their fixed type and range.  The
    value is probed now: a domain it has no element of raises ValueError; an empty value is a no-op (event
    empty_value)."""
    _check_name(name)
    dom = _domain("attr", domain)
    spec = IMPLIED.get(name)
    if spec is not None:
        if dom not in ("POINT", spec[0]):        # 'point' is the registry default: G5, writing it changes nothing
            raise ValueError(f"gf.attr: {name!r} lives on {spec[0].lower()}, not on {domain!r}")
        dom = spec[0]
    _check_value("attr", x)
    if isinstance(x, (list, tuple)):
        return type(x)(attr(p, name, value, domain=domain) for p in x)
    if isinstance(value, S.Sel) or (callable(value) and not _is_gn(value)):
        return _attr_island(x, name, value, dom, spec)
    if _is_gn(value):
        dt, v = (spec[1] if spec is not None else None), value
    else:
        ct = _const_type(value, spec, name)
        if ct is None:
            raise TypeError(f"gf.attr: value must be a number, three numbers, a gf.gn field, a field function or a "
                            f"gf.sel selector, got {type(value).__name__}")
        dt, v = ct
    info = _with_source(x, _probe)
    if _is_empty(info):
        _event("attr", "empty_value", name)
        return x
    _domain_present("attr", info, dom)
    return _store(_as_gn(x), name, v, dom, dt)


def _field_positions(md, dom):
    if dom == "POINT":
        return S._Pos(md.V)
    if dom == "EDGE":
        return S._Pos(md.edge_mid, length=md.edge_len)
    if dom == "FACE":
        return S._Pos(md.face_center, area=S._face_areas(md))
    return S._Pos(md.V[md.corner_vert])


def _field_type(name, out, n, dom, spec):
    """(data_type, values) of a field function's result on n elements of dom; a builtin name's fixed type"""
    if out.dtype == object or out.dtype.kind not in "biuf":
        raise TypeError(f"gf.attr: the field function returned {out.dtype} values; numbers / bools expected")
    if out.shape == ():
        out = np.full(n, out.item(), dtype=out.dtype)
    if out.shape == (n,):
        dt = "BOOLEAN" if out.dtype.kind == "b" else ("INT" if out.dtype.kind in "iu" else "FLOAT")
    elif out.shape == (n, 3) and out.dtype.kind in "iuf":
        dt = "FLOAT_VECTOR"
    else:
        raise ValueError(f"gf.attr: the field function returned shape {out.shape}, expected ({n},) or "
                         f"({n}, 3) on {dom.lower()}")
    if dt in ("FLOAT", "FLOAT_VECTOR") and not np.isfinite(out).all():
        raise ValueError("gf.attr: the field function returned non-finite values")
    if dt == "INT" and out.size and (out.min() < INT32[0] or out.max() > INT32[1]):
        raise ValueError("gf.attr: integer field values outside int32")
    if spec is not None:
        want = spec[1]
        if want == "BOOLEAN" and dt != "BOOLEAN":
            raise ValueError(f"gf.attr: {name!r} takes one bool per element, the field function returned {dt}")
        if want != "BOOLEAN" and dt == "BOOLEAN":
            raise ValueError(f"gf.attr: {name!r} takes numbers, the field function returned bools")
        if dt == "FLOAT_VECTOR":
            raise ValueError(f"gf.attr: {name!r} takes one number per element, not a vector")
        if want == "INT" and dt != "INT":
            raise ValueError(f"gf.attr: {name!r} takes integers, the field function returned {dt}")
        dt = want
        _range_ok(name, out, spec[2])
    if dt == "BOOLEAN":
        return dt, out.astype(bool)
    return dt, (out.astype(np.float64) if dt in ("FLOAT", "FLOAT_VECTOR") else out)


def _attr_island(x, name, value, dom, spec):
    if dom not in MESH_DOMAINS:
        raise ValueError(f"gf.attr: a field function / selector value is evaluated on a mesh's point / edge / face / "
                         f"corner elements, not on {dom.lower()}")
    if isinstance(value, S.Sel) and dom == "CORNER":
        raise ValueError("gf.attr: a selector selects points / edges / faces, not corners")
    if isinstance(value, S.Sel) and spec is not None and spec[1] != "BOOLEAN":
        raise ValueError(f"gf.attr: {name!r} takes numbers, not a selector")
    info = _with_source(x, _probe)
    if info["curve_point"] or info["cloud_point"]:
        raise TypeError("gf.attr: a field function / selector value needs a mesh value (this value has curve / "
                        "point-cloud geometry)")
    if info["mesh_point"] == 0:
        _event("attr", "empty_value", name)
        return x
    _domain_present("attr", info, dom)
    ob = E.realize(x)                            # the one object this word keeps: the island's hand-back
    try:
        md = E.MeshData(ob.data)
        n = {"POINT": md.n_verts, "EDGE": md.n_edges, "FACE": md.n_faces, "CORNER": len(md.corner_vert)}[dom]
        if isinstance(value, S.Sel):
            mask = S.evaluate(value, md, dom, tag_ids=dict(E._TAGS))
            if not mask.any():
                _event("attr", "empty_sel", repr(value))
                E._drop_obj(ob)
                return x
            dt, vals = "BOOLEAN", mask.astype(bool)
        else:
            dt, vals = _field_type(name, np.asarray(value(_field_positions(md, dom))), n, dom, spec)
        E._write_attr(ob.data, name, dom, dt, vals)
        canon_exit(ob.data)
    except Exception:
        E._drop_obj(ob)
        raise
    return E.handback(ob)                        # no `like`: a MeshCoder replay would drop the attribute


# ================================================================================================ bounds / count
@_scoped
def bounds(x):
    """(lo, hi): the realised value's WORLD axis-aligned bounding box, numpy float64 (3,) arrays (spec 5.9,
    immediate).  For a gf.x object: the box of its world-space geometry (= bpy .dimensions / bound_box only with
    identity rotation / scale); no object is left behind"""
    _check_value("bounds", x)
    info = _with_source(x, _probe)
    if info["points"] == 0:
        raise ValueError("gf.bounds: the value is empty (no points)")
    return info["min"].copy(), info["max"].copy()


_COUNT_KEYS = {"POINT": None, "EDGE": "mesh_edge", "FACE": "mesh_face", "CORNER": "mesh_corner",
               "CURVE": "curve_spline", "INSTANCE": "instance"}


@_scoped
def count(x, *, domain="point"):
    """the number of elements of `domain` (spec 5.9, immediate): point = mesh + curve control + point-cloud points of
    the realised value; edge / face / corner = its mesh; curve = its splines; instance = the value's top-level
    instances (before realising)"""
    dom = _domain("count", domain)
    _check_value("count", x)
    info = _with_source(x, _probe)
    k = _COUNT_KEYS[dom]
    return int(info["points"] if k is None else info[k])


# ================================================================================================ parts / largest
def _island_object(word, x):
    """the realised value as ONE concrete island object carrying the GN Mesh Island index (ISLAND_ATTR, POINT INT),
    canonical order; None when the value has no mesh points.  TypeError for curve / point-cloud geometry.  A gf.x
    object is read through a temporary copy (deleted): the island object is the only object parts / largest keep."""
    _check_value(word, x)

    def build(g):
        info = _probe(g)
        if info["curve_point"] or info["cloud_point"]:
            raise TypeError(f"gf.{word}: needs a mesh value (this value has curve / point-cloud geometry)")
        if info["mesh_point"] == 0:
            return None
        isl = _node("GeometryNodeInputMeshIsland", {}, {})._output_socket("island_index")
        ob = _to_object(_store(_realized(g), ISLAND_ATTR, isl, "POINT", "INT"))
        try:
            if ob.data.attributes.get(ISLAND_ATTR) is None or len(ob.data.vertices) != info["mesh_point"]:
                raise RuntimeError(f"gf.{word}: the island realisation lost its points or the island index")
            canon_exit(ob.data)
            ob.name = E._nm("q")
        except Exception:
            E._drop_obj(ob)
            raise
        return ob
    return _with_source(x, build)


def _winding(md, ids, n):
    """per island: the number of two-face edges that both faces run in the SAME direction (inconsistent winding;
    0 = every two-face edge is run once each way, the condition for a signed volume to be the volume)"""
    out = np.zeros(n, dtype=np.int64)
    if not md.n_edges or not md.n_faces:
        return out
    ce = md.corner_edge
    order = np.argsort(ce, kind="stable")
    cnt = md.edge_nfaces
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    two = np.nonzero(cnt == 2)[0]
    c0, c1 = order[start[two]], order[start[two] + 1]
    same = md.corner_vert[c0] == md.corner_vert[c1]
    if same.any():
        out += np.bincount(ids[md.E[two[same], 0]], minlength=n)
    return out


def _measures(md, ids, n, vmin):
    """per island: surface area and |signed fan-tetrahedron volume| (coordinates relative to each island's min corner)"""
    area = np.zeros(n)
    vol = np.zeros(n)
    if not md.n_faces:
        return area, vol
    P = md.V - vmin[ids]
    fisl = ids[md.corner_vert[md.loop_start]]
    cv, cf, nxt = md.corner_vert, md.corner_face, md.corner_next
    cr = np.cross(P[cv], P[cv[nxt]])
    fvec = np.stack([np.bincount(cf, weights=cr[:, i], minlength=md.n_faces) for i in range(3)], axis=1)
    area = np.bincount(fisl, weights=0.5 * np.linalg.norm(fvec, axis=1), minlength=n)
    first = md.loop_start[cf]
    pos = np.arange(len(cv)) - first
    tri = (pos >= 1) & (pos <= md.loop_total[cf] - 2)
    a, b, c = P[cv[first[tri]]], P[cv[tri]], P[cv[nxt[tri]]]
    vol = np.abs(np.bincount(fisl[cf[tri]], weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0, minlength=n))
    return area, vol


def _reoriented(me, ids, fisl, n, vmin, fix):
    """(volume, still-inconsistent count) per island after bmesh recalc_face_normals made the winding of the islands
    in `fix` consistent on a TEMPORARY copy of the mesh (the island object -- the parts' geometry -- is unchanged)"""
    import bmesh
    import bpy
    want = {int(k) for k in fix}
    bm = bmesh.new()
    tmp = None
    try:
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        faces = [f for f in bm.faces if int(fisl[f.index]) in want]
        bmesh.ops.recalc_face_normals(bm, faces=faces)
        tmp = bpy.data.meshes.new("gf_q_orient")
        bm.to_mesh(tmp)
        bm.free()
        bm = None
        md2 = E.MeshData(tmp)
        if md2.n_verts != len(ids) or md2.n_faces != len(fisl):
            raise RuntimeError("gf.largest: re-orienting changed the element counts")
        _a, vol2 = _measures(md2, ids, n, vmin)
        return vol2, _winding(md2, ids, n)
    finally:
        if bm is not None:
            bm.free()
        if tmp is not None:
            bpy.data.meshes.remove(tmp)


def _island_table(me, measure=False):
    """per island: min / max corner, vertex / face counts, sorted coordinates (tie key); with measure=True also the
    closed flag (every edge in two faces AND consistently wound, after re-orienting a closed island whose winding is
    not: events reoriented / nonorientable), area and volume"""
    md = E.MeshData(me)
    ids = np.empty(md.n_verts, dtype=np.int64)
    me.attributes[ISLAND_ATTR].data.foreach_get("value", ids)
    n = int(ids.max()) + 1
    V = md.V
    order = np.lexsort((V[:, 2], V[:, 1], V[:, 0], ids))
    cnt = np.bincount(ids, minlength=n)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    Vs = V[order]
    vmin = np.minimum.reduceat(Vs, start, axis=0)
    vmax = np.maximum.reduceat(Vs, start, axis=0)
    fisl = ids[md.corner_vert[md.loop_start]] if md.n_faces else np.zeros(0, dtype=np.int64)
    nF = np.bincount(fisl, minlength=n)
    rows = []
    for k in range(n):
        sl = Vs[start[k]:start[k] + cnt[k]]
        rows.append({"island": k, "min": tuple(float(v) for v in vmin[k]), "max": tuple(float(v) for v in vmax[k]),
                     "n_verts": int(cnt[k]), "n_faces": int(nF[k]), "key": sl.astype(np.float64).tobytes(),
                     "first": int(order[start[k]])})
    if not measure:
        return rows
    eisl = ids[md.E[:, 0]] if md.n_edges else np.zeros(0, dtype=np.int64)
    bad = md.edge_nfaces != 2
    nbad = np.bincount(eisl[bad], minlength=n) if md.n_edges else np.zeros(n, dtype=np.int64)
    closed = (nF > 0) & (nbad == 0)
    area, vol = _measures(md, ids, n, vmin)
    wind = _winding(md, ids, n)
    fix = np.nonzero(closed & (wind > 0))[0]
    if len(fix):
        vol2, wind2 = _reoriented(me, ids, fisl, n, vmin, fix)
        for k in fix:
            if wind2[k] == 0:
                vol[k] = vol2[k]
                _event("largest", "reoriented", int(k))
            else:                                  # no consistent winding: no volume (not a solid)
                closed[k] = False
                _event("largest", "nonorientable", int(k))
    for k, r in enumerate(rows):
        r.update(closed=bool(closed[k]), area=float(area[k]), volume=float(vol[k]))
    return rows


def _sorted_islands(rows):
    """parts order: bounding-box min corner (lexicographic, exact), then max corner, vertex / face counts, the
    sorted coordinates, the first vertex (geometry first: element order decides only exact duplicates)"""
    return sorted(rows, key=lambda r: (r["min"], r["max"], r["n_verts"], r["n_faces"], r["key"], r["first"]))


def _separate(ob, k):
    src = _obj_geometry(ob)
    ia = _node("GeometryNodeInputNamedAttribute", {"Name": ISLAND_ATTR},
               {"data_type": "INT"})._output_socket("attribute")
    sel = _node("FunctionNodeCompare", {"A": ia, "B": int(k)},
                {"data_type": "INT", "operation": "EQUAL", "mode": "ELEMENT"})
    part = _node("GeometryNodeSeparateGeometry", {"Geometry": src, "Selection": sel},
                 {"domain": "POINT"})._output_socket("selection")
    return _node("GeometryNodeRemoveAttribute", {"Geometry": part, "Name": ISLAND_ATTR}, {"pattern_mode": "EXACT"})


def _wrap(ob):
    from .. import rt_base
    return rt_base.wrap(ob)


def _parts(word, x, measure=False):
    ob = _island_object(word, x)
    if ob is None:
        return [], []
    rows = _sorted_islands(_island_table(ob.data, measure=measure))
    return [_separate(ob, r["island"]) for r in rows], rows


@_scoped
def parts(x):
    """The connected pieces of a mesh value (GN Mesh Island -> Separate Geometry; spec 5.8, immediate), sorted by
    bounding-box min corner, lexicographically (ties: max corner, vertex / face counts, the sorted coordinates).
    Every attribute rides along; [] for an empty value."""
    return _parts("parts", x)[0]


# ================================================================================================ exports
IMPLEMENTATIONS = {w: {"v1": f} for w, f in (("attr", attr), ("bounds", bounds), ("count", count),
                                              ("parts", parts))}
for _w, _vs in IMPLEMENTATIONS.items():
    for _f in _vs.values():
        _f._gf_impl = f"gf_words.query.{_w}_v1"

_PROBE_NODES = {
    "GeometryNodeRealizeInstances": {"Selection": True, "Realize All": True, "Depth": 0},
    "GeometryNodeBoundBox": {"Use Radius": False},
    "GeometryNodeAttributeDomainSize": {"component": "MESH / CURVE / POINTCLOUD (realised value); INSTANCES (value)"},
    "GeometryNodeMeshLine (probe carrier)": {"Count": 1, "Start Location": (0.0, 0.0, 0.0), "Offset": (0.0, 0.0, 0.0),
                                             "mode": "OFFSET", "count_mode": "TOTAL",
                                             "Resolution": "unused (count_mode TOTAL)"},
    "GeometryNodeStoreNamedAttribute (probe fields)": {"Selection": True, "Name": "gf_q_<field>", "domain": "POINT",
                                                      "data_type": "FLOAT_VECTOR (min / max) / INT (counts)"},
    "GeometryNodeObjectInfo (a gf.x object, read through a temporary copy)": {"As Instance": False,
                                                                              "transform_space": "RELATIVE"},
    "GeometryNodeJoinGeometry (a profile list, read as one value)": {"Geometry": "= the pieces"},
    "scene (every word)": "active object + selection restored; procfunc wrapper / to_mesh_object node groups removed",
}
NODE_INPUTS = {
    "attr": {
        "GeometryNodeStoreNamedAttribute": {
            "Selection": True, "Name": "= name", "Value": "= value (number / 3 numbers / gf.gn field)",
            "domain": "= domain (POINT EDGE FACE CORNER CURVE INSTANCE); a builtin name's own domain (IMPLIED: "
                      "crease_edge / bevel_weight_edge / sharp_edge -> EDGE, crease_vert / bevel_weight_vert / radius / "
                      "tilt -> POINT, material_index / sharp_face -> FACE)",
            "data_type": "BOOLEAN / INT / FLOAT / FLOAT_VECTOR from the constant; a builtin name's own type (IMPLIED); "
                         "a gf.gn field: the field socket's type (procfunc resolves it at construction, never "
                         "Blender's FLOAT default) or the builtin's type"},
        "island (field function / selector)": {
            "realise": "edge_ops.realize (to_mesh_object, or a copy of the island object)",
            "write": "mesh.attributes.new(name, BOOLEAN / INT / FLOAT / FLOAT_VECTOR, domain) + foreach_set",
            "exit": "canon_exit (faces by rotation-invariant key, corner order kept; edges by vertex pair)",
            "handback": "GeometryNodeObjectInfo {As Instance: False, transform_space: RELATIVE} (edge_ops.handback)"},
        **{k + " (domain check)": v for k, v in _PROBE_NODES.items()}},
    "bounds": dict(_PROBE_NODES),
    "count": dict(_PROBE_NODES),
    "parts": {**_PROBE_NODES,
              "GeometryNodeInputMeshIsland": {"(no inputs)": "Island Index -> Store Named Attribute gf_q_island "
                                              "{Selection: True, domain: POINT, data_type: INT}"},
              "island object": "to_mesh_object of the realised value, canon_exit",
              "GeometryNodeObjectInfo": {"As Instance": False, "transform_space": "RELATIVE"},
              "GeometryNodeInputNamedAttribute": {"Name": "gf_q_island", "data_type": "INT"},
              "FunctionNodeCompare": {"data_type": "INT", "operation": "EQUAL", "mode": "ELEMENT", "A": "island index",
                                      "B": "= k"},
              "GeometryNodeSeparateGeometry": {"Selection": "= compare", "domain": "POINT"},
              "GeometryNodeRemoveAttribute": {"Pattern Mode": "Exact", "Name": "gf_q_island"}},
}

SEMANTICS = {
    "attr": "Store Named Attribute: a number (bool BOOLEAN / int INT / float FLOAT), three numbers (FLOAT_VECTOR) or "
            "a gf.gn field on every element of domain (point edge face corner curve instance), lazy GN; a field "
            "function p -> array or a gf.sel selector (BOOLEAN) is evaluated on the value's own mesh elements in an "
            "island (canonical exit order).  Builtin names keep Blender's fixed domain / type (domain 'point' = the "
            "name's own; another domain raises; bool vs number never converted): crease_edge / bevel_weight_edge "
            "EDGE FLOAT [0, 1] and crease_vert / bevel_weight_vert POINT FLOAT [0, 1] (read by SUBSURF / BEVEL), "
            "material_index FACE INT >= 0, sharp_face FACE BOOLEAN, sharp_edge EDGE BOOLEAN, radius POINT FLOAT >= 0, "
            "tilt POINT FLOAT.  Reserved names raise: '.', 'gf_', position, and the geometry-defining builtins "
            "(instance_transform, curve type / handles / knots / resolution / cyclic, custom_normal); any other name "
            "is generic (an existing attribute of that name, a UV map included, is replaced: Blender's Store semantics)."
            "  The value is probed now: a domain the non-empty value has no element of raises ValueError (Blender "
            "would silently skip it); an empty value or an empty selector value = no-op + empty_value / empty_sel; "
            "per-element arrays raise TypeError",
    "bounds": "immediate: (lo, hi) numpy float64 (3,) = GN Bounding Box (Use Radius False) of the realised value "
              "(mesh points, evaluated curve points, point-cloud positions): the WORLD axis-aligned box (a gf.x object: "
              "its world-space geometry, = .dimensions / bound_box only with identity rotation and scale); ValueError "
              "for an empty value; no object, selection or active-object change left behind",
    "count": "immediate: GN Domain Size: point = mesh + curve control + point-cloud points (realised); edge / face / "
             "corner of the mesh; curve = splines; instance = top-level instances before realising; 0 when empty",
    "parts": "immediate: GN Mesh Island of the realised value -> one concrete island object (canonical order) -> "
             "GN Separate Geometry (POINT) per island; sorted by bbox min corner lexicographically (ties: max corner, "
             "vertex / face counts, sorted coordinates); attributes kept; [] for an empty value; TypeError for curve "
             "/ point-cloud geometry",
}
