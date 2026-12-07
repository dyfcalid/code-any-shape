"""    scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal')    -> Mesh   (5.5)
    circle_ring(r, *, segments=32, at=(0, 0, 0))                                              -> Mesh   (5.4)

circle_ring -- the bpy circle ring: `bpy.ops.mesh.primitive_circle_add(vertices=segments, radius=r, fill_type='NOTHING',
location=at)` followed by the object transform's application (transform_apply / the executor's world frame): segments
vertices and segments edges, NO face.  Lowering = the C operator Blender's own primitive runs (bmesh.ops.create_circle,
cap_ends False, matrix = Translation(at)) on a fresh bmesh -> mesh -> object -> value (edge_ops.handback): vertex k at
(-r sin(phi_k), r cos(phi_k), 0) + at with Blender's float32 accumulated angle phi_{k+1} = phi_k + 2 pi / segments
(vertex 0 at (0, r) + at: +Y, counter-clockwise), edges (1, 0), (2, 1), ..., (0, segments - 1).  Probe: float32
position bits and the edge list identical to the bpy operator (+ its
transform_apply) in every case.  GN Mesh Circle is NOT this ring
(+X start, other float32 positions and edge order), so the word is not a GN node.  A ring
is an edge-only INTERMEDIATE (Mesh to Curve, extrude edges, fill, an island ...): a program whose final result is a
faceless mesh after it ran is refused at the shared entry like gf.mesh(V, [], edges=E) (geofunc_rt/gf_ns.py
_refuse_edge_only; row note refuse:circle_ring(edge_only_result)).  The filled bpy circle (fill_type NGON /
TRIANGLE_FAN) is NOT this word (never a second spelling of a filled polygon).
"""
from __future__ import annotations

import math
import numbers

VERSION = "gf_points-2026-10-20b"
#                                     density = 0 refused, an empty final result after a scatter refused at the entry;
#                                     circle_ring / scatter counted in gf_ns's own counters (_RING_CALLS / _SCATTER_CALLS)
WORDS = ("scatter", "circle_ring")
ALIGN = ("normal", "none")
SEED_MAX = 2 ** 31 - 1                # GN Seed is an int socket (int32)
RING_MIN, RING_MAX = 3, 10000000      # bpy primitive_circle_add vertices hard range (MESH_ADD_VERTS_MAXI; probe)
F32_MAX = 3.4028234663852886e+38


# ================================================================================================ helpers
def _real(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _socket(v):
    """a procfunc socket / node (a GN field or value)"""
    return any(c.__name__ == "ProcNode" for c in type(v).__mro__)


def _finite(word, name, v, *, socket_ok=False):
    if socket_ok and _socket(v):
        return v
    if not _real(v):
        raise TypeError(f"gf.{word}: {name} takes a number, got {type(v).__name__}")
    f = float(v)
    if not math.isfinite(f) or abs(f) > F32_MAX:
        raise ValueError(f"gf.{word}: {name} = {v!r} is not a finite float32 number")
    return f


def _vec3(word, name, v, *, socket_ok=False):
    if socket_ok and _socket(v):
        return v
    if isinstance(v, (str, bytes)):
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}")
    try:
        t = tuple(v)
    except TypeError:
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}") from None
    if len(t) != 3:
        raise ValueError(f"gf.{word}: {name} takes 3 numbers, got {len(t)}")
    return tuple(_finite(word, name, c) for c in t)


def _node(node_type, inputs, attrs=None):
    from .._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=dict(attrs or {}))


def _value(word, name, v):
    """a geometry value (a GN socket: GN values and island hand-backs alike); lists / numbers / curves-as-Spec raise"""
    if isinstance(v, (list, tuple)):
        raise TypeError(f"gf.{word}: {name} takes ONE value, got a {type(v).__name__} (join parts with gf.assembly)")
    if not _socket(v):
        raise TypeError(f"gf.{word}: {name} takes a geometry value, got {type(v).__name__}")
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        if _mc._spec_of(v) is not None:
            raise TypeError(f"gf.{word}: {name} is a MeshCoder curve Spec (a profile), not a mesh")
    except ImportError:  # pragma: no cover
        pass
    return v


def _count(name):
    """one more call in geofunc_rt/gf_ns.py's entry counter `name` (_RING_CALLS / _SCATTER_CALLS)"""
    try:
        from .. import gf_ns
        getattr(gf_ns, name)[0] += 1
    except Exception:  # noqa: BLE001  (a bare module test without the namespace)
        pass


# ================================================================================================ scatter
def scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align="normal"):
    """gf.scatter (spec 5.5): copies of `item` on random points of `surface`'s faces (module docstring)"""
    w = "scatter"
    surf = _value(w, "surface", surface)
    it = _value(w, "item", item)
    if _socket(density):
        dens = density
    else:
        dens = _finite(w, "density", density)
        if dens < 0:
            raise ValueError(f"gf.scatter: density = {density!r} must be >= 0 (points per unit area)")
        if dens == 0:
            raise ValueError("gf.scatter: density = 0 makes no copies (a text never writes an empty scatter) -- refused "
                             "(refuse:scatter(zero_density))")
    if not _int(seed):
        raise TypeError(f"gf.scatter: seed= takes an integer literal (G17: 0, 1, 2 ...), got {seed!r}")
    sd = int(seed)
    if not 0 <= sd <= SEED_MAX:
        raise ValueError(f"gf.scatter: seed = {sd} outside [0, {SEED_MAX}] (a GN int)")
    if not isinstance(align, str) or align not in ALIGN:
        raise ValueError(f"gf.scatter: align={align!r}; one of {list(ALIGN)}")
    if align == "normal" and rotation is not None:
        raise TypeError("gf.scatter: rotation= with align='normal' (the copies are already turned to the face "
                        "normal); write align='none' for a fixed rotation, or the composed rotation in a gf.gn graph "
                        "-- refused (refuse:scatter(rotation_with_normal_align))")
    if isinstance(scale, (str, bytes)) or _socket(scale):
        raise TypeError(f"gf.scatter: scale takes (lo, hi), got {scale!r}")
    try:
        sc = tuple(scale)
    except TypeError:
        raise TypeError(f"gf.scatter: scale takes (lo, hi), got {scale!r}") from None
    if len(sc) != 2:
        raise ValueError(f"gf.scatter: scale takes (lo, hi) (2 numbers), got {len(sc)}")
    lo, hi = (_finite(w, "scale", c) for c in sc)
    if lo > hi:
        raise ValueError(f"gf.scatter: scale = ({lo}, {hi}): lo > hi")
    dist = _node("GeometryNodeDistributePointsOnFaces",
                 {"Mesh": surf, "Selection": True, "Density": dens, "Seed": sd},
                 {"distribute_method": "RANDOM", "use_legacy_normal": False})
    if align == "normal":
        rot = dist._output_socket("rotation")
    else:
        rot = (0.0, 0.0, 0.0) if rotation is None else _vec3(w, "rotation", rotation, socket_ok=True)
    if lo == hi:
        s = (lo, lo, lo)
    else:
        from .._core.nodes.util.bpy_node_info import NodeDataType
        s = _node("FunctionNodeRandomValue",
                  {"Min": lo, "Max": hi, "ID": _node("GeometryNodeInputID", {}), "Seed": sd},
                  {"data_type": NodeDataType.FLOAT})
    inst = _node("GeometryNodeInstanceOnPoints",
                 {"Points": dist._output_socket("points"), "Selection": True, "Instance": it, "Pick Instance": False,
                  "Instance Index": 0, "Rotation": rot, "Scale": s})
    _count("_SCATTER_CALLS")             # the shared entry refuses an empty final result after a scatter
    return _node("GeometryNodeRealizeInstances", {"Geometry": inst, "Selection": True, "Realize All": True,
                                                  "Depth": 0})


# ================================================================================================ circle_ring
def circle_ring(r, *, segments=32, at=(0, 0, 0)):
    """gf.circle_ring (spec 5.4): the bpy circle ring (fill NOTHING) placed at `at` (module docstring)"""
    w = "circle_ring"
    rr = _finite(w, "r", r)
    if rr < 0:
        raise ValueError(f"gf.circle_ring: r = {r!r} must be >= 0")
    if not _int(segments):
        raise TypeError(f"gf.circle_ring: segments takes an integer, got {segments!r}")
    n = int(segments)
    if not RING_MIN <= n <= RING_MAX:
        raise ValueError(f"gf.circle_ring: segments = {n} outside [{RING_MIN}, {RING_MAX}] (bpy's circle)")
    loc = _vec3(w, "at", at)
    import bmesh
    import bpy
    from mathutils import Matrix
    from .. import edge_ops
    bm = bmesh.new()
    try:
        bmesh.ops.create_circle(bm, cap_ends=False, cap_tris=False, segments=n, radius=rr,
                                matrix=Matrix.Translation(loc), calc_uvs=False)
        me = bpy.data.meshes.new(edge_ops._nm("ringm"))
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    ob = bpy.data.objects.new(edge_ops._nm("ring"), me)
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(False)
    _count("_RING_CALLS")                # an edge-only intermediate: the shared entry refuses it as a final result
    return edge_ops.handback(ob, like=None)


# ================================================================================================ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.points.{word}_v1"
    return fn


IMPLEMENTATIONS = {w: {"v1": _label(f, w)} for w, f in (("scatter", scatter), ("circle_ring", circle_ring))}

NODE_INPUTS = {
    "scatter": {
        "GeometryNodeDistributePointsOnFaces": {"distribute_method": "RANDOM", "use_legacy_normal": False,
                                                "Mesh": "<link: surface>", "Selection": True,
                                                "Density": "<density>", "Seed": "<seed>"},
        "FunctionNodeRandomValue (scale lo < hi only)": {"data_type": "FLOAT", "Min": "<lo>", "Max": "<hi>",
                                                         "ID": "<link: Input ID>", "Seed": "<seed>"},
        "GeometryNodeInputID (scale lo < hi only)": {},
        "GeometryNodeInstanceOnPoints": {"Points": "<link: Distribute Points>", "Selection": True,
                                         "Instance": "<link: item>", "Pick Instance": False, "Instance Index": 0,
                                         "Rotation": "<align='normal': link Distribute Rotation; else rotation= or "
                                                     "(0, 0, 0)>",
                                         "Scale": "<(lo, lo, lo) or link Random Value>"},
        "GeometryNodeRealizeInstances": {"Geometry": "<link>", "Selection": True, "Realize All": True, "Depth": 0},
    },
    "circle_ring": {
        "bmesh.ops.create_circle": {"cap_ends": False, "cap_tris": False, "segments": "<segments>",
                                    "radius": "<r>", "matrix": "Translation(at)", "calc_uvs": False},
        "handback": {"node": "GeometryNodeObjectInfo", "transform_space": "RELATIVE", "As Instance": False},
    },
}

SEMANTICS = {
    "scatter": "scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal') -> Mesh: "
               "copies of item (one geometry value) on the points GN Distribute Points on Faces (RANDOM, Density = "
               "density per unit area or a field, Seed = seed, legacy normal off) puts on surface's faces, "
               "realised. seed= is required (an int in [0, 2^31 - 1]; G17 writes 0, 1, 2... in new rows). "
               "align='normal' turns each copy by the distribution's Rotation (local +Z along the face normal; "
               "rotation= is refused with it); align='none' uses rotation= (XYZ Euler radians or a GN field, "
               "default 0). scale=(lo, hi): lo == hi scales every copy by lo, lo < hi draws a uniform scale per "
               "copy (Random Value FLOAT, Seed = seed, ID = Input ID); lo > hi, density < 0, a list item, a "
               "non-integer seed raise. Refused with a row note: rotation= with align='normal' "
               "(refuse:scatter(rotation_with_normal_align)), density = 0 (refuse:scatter(zero_density)), a final "
               "result with no vertex after a scatter ran (shared entry: refuse:scatter(empty_result)). The "
               "surface's element order fixes the draws (spec 8.1). Evidence so far: a LOWERING SELF-CHECK (a "
               "probe: the word == the same GN node chain written out with gf.gn, 4 routes), not a match against a "
               "source construct -- verify route VC: the first backend that writes gf.scatter gates its rows "
               "against the source's own route",
    "circle_ring": "circle_ring(r, *, segments=32, at=(0, 0, 0)) -> Mesh: the bpy circle ring "
                   "(primitive_circle_add(vertices=segments, radius=r, fill_type='NOTHING', location=at) with its "
                   "object transform applied): segments vertices on the circle of radius r about at in the plane z "
                   "= at.z, vertex 0 at at + (0, r, 0), counter-clockwise (Blender's float32 accumulated angle), "
                   "edges (1, 0), (2, 1),..., (0, segments - 1), no face; lowering bmesh.ops.create_circle (the "
                   "operator's own C code, cap_ends off, matrix Translation(at)) -- float32 bits and edge list "
                   "identical to the bpy operator (probe). segments in [3, 10000000], r >= 0, finite float32 "
                   "numbers; an edge-only intermediate (a faceless final result is refused at the entry, like "
                   "gf.mesh(V, [], edges=E): refuse:circle_ring(edge_only_result))",
}
