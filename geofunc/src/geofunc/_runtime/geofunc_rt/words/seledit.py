"""GeoFunc selector-driven mesh edits, native v1 (spec 5.7 `triangulate`, 5.8, 6.2, 8.1, 8.4,
11.3-11.5).

    delete(x, sel, domain=None, mode='all')                 GN Delete Geometry (mode ALL / EDGE_FACE / ONLY_FACE)
    extrude(x, sel, offset, direction='normal', individual=False, domain=None)   GN Extrude Mesh (Individual explicit)
    scale_elements(x, sel, factor, center=None, domain=None)   GN Scale Elements (UNIFORM)
    triangulate(x, quad=None)                               GN Triangulate (quad / n-gon methods explicit)
    subdivide(x, cuts, edges=None)                          BM subdivide_edges(use_grid_fill, smooth 0, STRAIGHT_CUT)
    bisect(x, plane_at, normal, keep='+', fill=False)       BM bisect_plane (+ triangle_fill / face_attribute_fill)
    bridge(a, b, segments=1, twist=0, merge=False)          BM bridge_loops (+ subdivide_edgering)
    fill_holes(x)                                           BM holes_fill
    orient(x)                                               BM recalc_face_normals
    fill3d(loop3d, mode='ngon' | 'tris')                    BM contextual_create | triangle_fill(use_beauty=True)
                                                            (helper for gf.fill(mode=)'s 3-D loop feature)

Lowerings (spec 5 header: lowering never inherits Blender defaults).  The GN words run their node chain as a Geometry
Nodes modifier on the island object (applied); every node input and every node property is set from NODE_INPUTS, and
`_Tree.node` REFUSES to build a node whose input sockets or properties differ from the pinned table (a Blender
upgrade that adds a socket fails loudly instead of inheriting its default).  The BM words call bmesh.ops with every
documented parameter written (`_bm_call` parses the operator's own signature and refuses a missing one).

Element order (spec 8.1 "every island's exit is canonicalised", the UV-sphere method of compat50.py generalised;
the same definition as query.canon_exit): vertices keep the op's order; faces are sorted (stably) by their
vertex cycle read from its lowest index, each face keeping its OWN corner order (rotating the corners of a non-planar
quad would change the diagonal Blender triangulates it along, i.e. the exported geometry); edges are sorted by (lower,
higher) vertex index and stored in that direction; every generic attribute (point / edge / face / corner; UV maps,
gf_tag, crease_edge ...) and every vertex-group weight follows its element.  Attributes whose name starts with '.'
(selection / hide state) are not carried.

Error semantics (spec 8.4).  A wrong TYPE raises TypeError: a non-number (str, bool, None, a sequence) where a number
is due, a non-string option, a non-selector, a non-mesh value; an illegal VALUE raises ValueError: a non-finite number,
cuts / segments not an integer >= 1, a non-integral twist, a zero normal / direction, an unknown option string, a
vector of the wrong length.  An EMPTY selection returns the input unchanged and records an `empty_sel` event (so does
fill_holes on a value without holes: `no_holes`); a result without geometry records `empty_result` (the executor's
*_result protocol then exports a single vertex).  Events go to the runtime recorder (geofunc_rt/runtime.py
STATE.recorder.event: per program, reported in the result line's gf_rt).

Module level: stdlib + numpy + geofunc_rt.sel (bpy / bmesh / mathutils / edge_ops are imported lazily: Blender's
bundled Python provides them; `import geofunc_rt.words.seledit` also works in a conda interpreter for the static
tables IMPLEMENTATIONS / NODE_INPUTS / SEMANTICS).
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from .. import sel as S

VERSION = "gf_seledit-2026-10-20"     # delete(mode=); domain=,
#                                       subdivide STRAIGHT_CUT
SEL_ATTR = "gf_selmask"            # transient island attribute: the evaluated selector (never leaves the island)

DEFAULT_QUAD = "shortest_diagonal"
QUAD_METHODS = {"beauty": "Beauty", "fixed": "Fixed", "fixed_alternate": "Fixed Alternate",
                "shortest_diagonal": "Shortest Diagonal", "longest_diagonal": "Longest Diagonal"}
NGON_METHOD = "Beauty"
BISECT_DIST = 1e-4
BRIDGE_MERGE_FACTOR = 0.5          # mesh.bridge_edge_loops' merge_factor (bmesh's own default is 0.0)
KEEP = ("+", "-", "both")
FILL_MODES = ("ngon", "tris")

BM_SUBDIVIDE_EDGES = dict(            # + edges, cuts
    smooth=0.0, smooth_falloff="SMOOTH", fractal=0.0, along_normal=0.0, seed=0, quad_corner_type="STRAIGHT_CUT",
    use_grid_fill=True, use_single_edge=False, use_only_quads=False, use_sphere=False, use_smooth_even=False)
# BMesh MAPPING slots the Python API cannot pass at all (bmesh.ops raises NotImplementedError "This arguments mapping
# subtype 69 is not supported", measured in Blender 5.0.1): they keep their only possible value, the empty mapping
# (no custom subdivision pattern, no per-edge cut percentage).  _bm_call accepts exactly these as unwritten.
BM_UNPASSABLE = {"subdivide_edges": ("custom_patterns", "edge_percents")}
BM_BISECT_PLANE = dict(dist=BISECT_DIST, use_snap_center=False)   # + geom, plane_co, plane_no, clear_outer, clear_inner
# mesh.bisect(use_fill=True)'s own triangle_fill call (editmesh_bisect.cc): "triangle_fill edges=%S normal=%v
# use_dissolve=%b" -- use_beauty is NOT passed, i.e. the op's False (with True the cap of a cut
# with nested loops -- an annulus -- is triangulated differently; measured identical with False on 9 cuts),
# and the normal is the plane normal normalised, never negated
BM_BISECT_FILL = dict(use_beauty=False, use_dissolve=True)        # + edges, normal   (mesh.bisect(use_fill=True))
BM_FACE_ATTRIBUTE_FILL = dict(use_normals=True, use_data=True)    # + faces           (mesh.bisect(use_fill=True))
BM_BRIDGE_LOOPS = dict(use_pairs=False, use_cyclic=False, merge_factor=BRIDGE_MERGE_FACTOR)  # + edges, use_merge, twist_offset
BM_SUBDIVIDE_EDGERING = dict(interp_mode="LINEAR", smooth=0.0, profile_shape="SMOOTH", profile_shape_factor=0.0)  # + edges, cuts
BM_RECALC_FACE_NORMALS = dict()                                    # + faces
BM_CONTEXTUAL_CREATE = dict(mat_nr=0, use_smooth=False)            # + geom
BM_TRIANGLE_FILL = dict(use_beauty=True, use_dissolve=False, normal=(0.0, 0.0, 0.0))  # + edges (normal 0 = scanfill's own)

_DOMAIN_MODE = {"POINT": "VERTICES", "EDGE": "EDGES", "FACE": "FACES"}
DOMAINS = {"point": "POINT", "edge": "EDGE", "face": "FACE"}
DELETE_MODES = {"all": "ALL", "edge_face": "EDGE_FACE", "only_face": "ONLY_FACE"}

# GN node tables: per word, {node bl_idname: {"props": {...}, "inputs": {...}}}.  Placeholders in <...> are filled per
# call; "<link: ...>" is a link from another node, "<implicit: ...>" an input deliberately left unlinked (the node's
# documented implicit FIELD, not a default value).
_NAMED = {"GeometryNodeInputNamedAttribute": {"props": {"data_type": "BOOLEAN"}, "inputs": {"Name": SEL_ATTR}}}
NODE_INPUTS = {
    "delete": {
        "GeometryNodeDeleteGeometry": {
            "props": {"domain": "<POINT | EDGE | FACE: domain= or the selector's natural domain>",
                      "mode": "<ALL | EDGE_FACE | ONLY_FACE: mode= 'all' (default) | 'edge_face' | 'only_face'>"},
            "inputs": {"Geometry": "<link: island object>", "Selection": "<link: Named Attribute gf_selmask>"}},
        **_NAMED},
    "extrude": {
        "GeometryNodeExtrudeMesh": {
            "props": {"mode": "<FACES | EDGES | VERTICES: domain= or the selector's natural domain>"},
            "inputs": {"Mesh": "<link: island object>", "Selection": "<link: Named Attribute gf_selmask>",
                       "Offset": "<link: Normal (direction='normal') | Vector node = the unit direction>",
                       "Offset Scale": "<offset>", "Individual": "<individual (False)>"}},
        "GeometryNodeInputNormal (direction='normal')": {"props": {"legacy_corner_normals": False}, "inputs": {}},
        "FunctionNodeInputVector (direction given)": {"props": {"vector": "<unit direction>"}, "inputs": {}},
        **_NAMED},
    "scale_elements": {
        "GeometryNodeScaleElements": {
            "props": {"domain": "<FACE | EDGE: domain= or the selector's natural domain>"},
            "inputs": {"Geometry": "<link: island object>", "Selection": "<link: Named Attribute gf_selmask>",
                       "Scale": "<factor>",
                       "Center": "<link: Vector node = center | implicit (center=None): the mean position of each "
                                 "connected selected group>",
                       "Scale Mode": "Uniform", "Axis": (1.0, 0.0, 0.0)}},
        "FunctionNodeInputVector (center given)": {"props": {"vector": "<center>"}, "inputs": {}},
        **_NAMED},
    "triangulate": {
        "GeometryNodeTriangulate": {
            "props": {},
            "inputs": {"Mesh": "<link: island object>", "Selection": True,
                       "Quad Method": "<quad: %s>" % " | ".join(f"{k} -> {v!r}" for k, v in QUAD_METHODS.items()),
                       "N-gon Method": NGON_METHOD}}},
    "subdivide": {"bmesh.ops.subdivide_edges": dict(
        BM_SUBDIVIDE_EDGES, edges="<selected edges | all>", cuts="<cuts>",
        custom_patterns="<empty mapping: not passable from Python (BM_UNPASSABLE)>",
        edge_percents="<empty mapping: not passable from Python (BM_UNPASSABLE)>")},
    "bisect": {
        "bmesh.ops.bisect_plane": dict(BM_BISECT_PLANE, geom="<all verts + edges + faces>", plane_co="<plane_at>",
                                       plane_no="<normal as written (an axis name: its unit vector)>",
                                       clear_outer="<keep == '-'>",
                                       clear_inner="<keep == '+'>"),
        "bmesh.ops.triangle_fill (fill=True)": dict(BM_BISECT_FILL, edges="<geom_cut edges>",
                                                    normal="<normal normalised (float32); its sign as written for "
                                                           "every keep>"),
        "bmesh.ops.face_attribute_fill (fill=True)": dict(BM_FACE_ATTRIBUTE_FILL, faces="<the fill faces>")},
    "bridge": {
        "bmesh.ops.bridge_loops": dict(BM_BRIDGE_LOOPS, edges="<a's + b's boundary / wire edges>",
                                       use_merge="<merge>", twist_offset="<twist>"),
        "bmesh.ops.subdivide_edgering (segments > 1)": dict(BM_SUBDIVIDE_EDGERING, edges="<bridge_loops edges out>",
                                                            cuts="<segments - 1>")},
    "orient": {"bmesh.ops.recalc_face_normals": dict(BM_RECALC_FACE_NORMALS, faces="<all faces>")},
    "fill3d": {
        "bmesh.ops.contextual_create (mode='ngon', per loop)": dict(BM_CONTEXTUAL_CREATE, geom="<loop verts + edges>"),
        "bmesh.ops.triangle_fill (mode='tris')": dict(BM_TRIANGLE_FILL, edges="<every loop's edges>")},
}

SEMANTICS = {
    "delete": "delete(x, sel, domain=None, mode='all'): GN Delete Geometry, mode ALL (default), on the selector's "
              "domain (FACE: tag / role / normal; EDGE: between / seam / sharp / boundary / circular / edges_of; "
              "domain-free selectors -- where / extreme / all / parallel / perpendicular / loose -- POINT, the GN "
              "'delete by position' idiom delete(x, gf.sel.where(fn))). Mode ALL as GN does it: POINT removes the "
              "selected points and every edge and face using one of them (nothing else); EDGE removes the selected "
              "edges and every face using one, then every point no remaining edge uses; FACE removes the selected "
              "faces, then every edge and point no remaining face uses -- loose edges and points the input already "
              "had go too. So a domain-free selector deletes POINTS: delete(box, gf.sel.extreme('+Z')) removes the "
              "4 top corners and with them 5 of the 6 faces; to delete faces write a face selector "
              "(gf.sel.normal('+Z'), or gf.sel.extreme('+Z') & gf.sel.normal('+Z')). domain='point' | 'edge' | "
              "'face' = the node's domain written: a domain-free selector is evaluated on it (delete(x, "
              "gf.sel.where(fn), domain='face'): the predicate on face centres, those faces deleted); a selector "
              "with a natural domain must agree (TypeError). mode='edge_face' | 'only_face' = the node's Mode "
              "EDGE_FACE / ONLY_FACE, as GN does it on that domain: EDGE_FACE removes the selected elements' edges "
              "and faces and keeps every point (POINT: the edges with a selected point and the faces using one; "
              "EDGE: the selected edges and the faces using one; FACE: the selected faces and every edge no "
              "remaining face uses), ONLY_FACE removes faces only and keeps every point and edge (POINT: the faces "
              "with a selected point; EDGE: the faces using a selected edge; FACE: the selected faces). bpy "
              "mesh.delete(type=) equals the word exactly for (point, all) = VERT, (edge, edge_face) = EDGE_FACE "
              "and (face, only_face) = ONLY_FACE in the matching select mode, and for (edge, all) = EDGE / (face, "
              "all) = FACE on a mesh without loose points / loose edges + points; every other pair differs "
              "(registry DELETE_BPY_EQUIV, measured). Empty selection: x unchanged + empty_sel. Mesh values only "
              "(curves / point clouds / volumes: TypeError).",
    "extrude": "extrude(x, sel, offset, direction='normal', individual=False, domain=None): GN Extrude Mesh on the "
               "selector's domain (FACE -> FACES, EDGE -> EDGES; domain-free selectors FACE, or domain='point' | "
               "'edge' | 'face' (POINT -> VERTICES; a selector with a natural domain must agree); Offset = the "
               "element normal (GN Normal: FACES region mode averages the selected faces' normals per vertex) or "
               "the unit direction vector (axis name or 3-vector); Offset Scale = offset (any finite length; 0 "
               "duplicates in place); Individual = individual (FACES only; True with an EDGE selector raises). "
               "Empty selection: x unchanged + empty_sel.",
    "scale_elements": "scale_elements(x, sel, factor, center=None, domain=None): GN Scale Elements, UNIFORM, on "
                      "the selector's domain (FACE or EDGE; domain-free selectors FACE, or domain='edge' | 'face'; "
                      "a POINT domain raises); center=None = GN's implicit centre (the mean position of each "
                      "connected group of selected elements), else one point for all.",
    "triangulate": "triangulate(x, quad='shortest_diagonal'): GN Triangulate on every face, Quad Method = quad, "
                   "N-gon Method Beauty; triangles unchanged.",
    "subdivide": "subdivide(x, cuts, edges=None): bmesh.ops.subdivide_edges(cuts, use_grid_fill=True, smooth=0, "
                 "quad_corner_type='STRAIGHT_CUT', every other parameter pinned) on the selected edges (EDGE or "
                 "domain-free selector; None = every edge) = the edit-mode mesh.subdivide(number_cuts=cuts) of "
                 "those edges (its default quadcorner STRAIGHT_CUT). The corner type only matters where a quad has "
                 "exactly two adjacent selected edges (a partial selection); Not GN Subdivide Mesh. cuts: integer "
                 ">= 1.",
    "bisect": "bisect(x, plane_at, normal, keep='+', fill=False): bmesh.ops.bisect_plane over everything with the "
              "normal as written (an axis name = its unit vector; on-plane test |normal . (p - plane_at)| <= 1e-4 = "
              "mesh.bisect's threshold: a distance for a unit normal), keep '+' clears the side the normal points away from (clear_inner), '-' the "
              "other (clear_outer), 'both' only cuts; fill=True closes the cut exactly as mesh.bisect(use_fill=True): "
              "triangle_fill(use_beauty=False, use_dissolve=True, normal = the plane normal normalised, sign as "
              "written) of the cut edges + face_attribute_fill(use_normals, use_data): one n-gon per simple cut loop, "
              "triangles where loops nest (a ring).",
    "bridge": "bridge(a, b, segments=1, twist=0, merge=False): a and b joined (a's elements first), each must have exactly "
              "ONE open boundary / wire chain (edges with <= 1 face); bmesh.ops.bridge_loops(use_merge=merge, "
              "merge_factor 0.5, twist_offset=twist); segments > 1 = subdivide_edgering(cuts=segments - 1, LINEAR, "
              "smooth 0, profile SMOOTH factor 0): straight bands (merge=True with segments > 1 raises).",
    "orient": "orient(x): bmesh.ops.recalc_face_normals on every face (= mesh.normals_make_consistent(inside=False)): "
              "each connected part wound consistently, outward.",
    "fill3d": "fill3d(loop3d, mode='ngon'): a NEW mesh from one closed 3-D point loop (or a list of loops; a closing "
              "point equal to the first is dropped; >= 3 points each): 'ngon' = bmesh.ops.contextual_create per loop "
              "(edit-mode edge_face_add: one n-gon per loop), 'tris' = bmesh.ops.triangle_fill(use_beauty=True, "
              "use_dissolve=False, normal 0 = scanfill's own) over all loops together (mesh.fill: inner loops become "
              "holes); every face is then wound along its loop's Newell normal -- for 'tris' each connected piece of "
              "the fill along the largest loop bounding it (a ring: its outer loop; disjoint loops: each its own): a "
              "loop written counter-clockwise seen from +Z faces +Z; each 'tris' piece is first wound consistently "
              "(triangle_fill's own output is not, on a warped loop).  'tris' raises ValueError when scanfill leaves a "
              "loop unfilled (a guard: separate loops are filled each in its own plane, even in crossing planes).",
}
for _w in ("extrude", "scale_elements", "triangulate", "subdivide", "bisect", "bridge", "orient"):
    SEMANTICS[_w] += ("  Mesh values only: a value with curve points, point-cloud points or a volume (alone, next to "
                      "a mesh or in instances) raises TypeError; an empty mesh value is edited as one (empty_input).")


# ================================================================================================ small helpers
def _event(word, kind, detail=None):
    try:
        from .. import runtime as RT
        RT.STATE.recorder.event(word, kind, detail)
    except Exception:  # noqa: BLE001  (static use: no runtime)
        pass


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _num(v, word, name, what="a number"):
    """the TYPE check of every numeric argument: a real number that is not a bool, else
    TypeError (str, bool, None, sequences ...); the value checks raise ValueError"""
    if not _is_num(v):
        raise TypeError(f"gf.{word}: {name} must be {what}, got {type(v).__name__} {v!r}")
    return v


def _real(v, word, name):
    _num(v, word, name)
    if not math.isfinite(float(v)):
        raise ValueError(f"gf.{word}: {name} must be a finite number, got {v!r}")
    return float(v)


def _count(v, word, name, lo=1):
    _num(v, word, name, f"an integer >= {lo}")
    if not math.isfinite(float(v)) or int(v) != v or int(v) < lo:
        raise ValueError(f"gf.{word}: {name} must be an integer >= {lo}, got {v!r}")
    return int(v)


def _int(v, word, name):
    _num(v, word, name, "an integer")
    if not math.isfinite(float(v)) or int(v) != v:
        raise ValueError(f"gf.{word}: {name} must be an integer, got {v!r}")
    return int(v)


def _flag(v, word, name):
    if not isinstance(v, (bool, np.bool_)):
        raise TypeError(f"gf.{word}: {name} must be True or False, got {v!r}")
    return bool(v)


def _choice(v, word, name, options):
    """an option string: a non-string raises TypeError, an unknown string ValueError"""
    if not isinstance(v, str):
        raise TypeError(f"gf.{word}: {name} must be one of {tuple(options)}, got {type(v).__name__} {v!r}")
    if v not in options:
        raise ValueError(f"gf.{word}: {name} must be one of {tuple(options)}, got {v!r}")
    return v


def _vec3(v, word, name):
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        raise TypeError(f"gf.{word}: {name} must be a 3-vector, got {type(v).__name__} {v!r}")
    comps = list(v)
    if not all(_is_num(c) for c in comps):
        raise TypeError(f"gf.{word}: {name} must be a 3-vector of numbers, got {v!r}")
    a = np.asarray([float(c) for c in comps], dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"gf.{word}: {name} must be a finite 3-vector, got {v!r}")
    return a


def _unit(v, word, name):
    """an axis name ('X', '-Z', ...) or a 3-vector -> unit vector; zero raises"""
    if isinstance(v, str):
        try:
            return S.axis_vector(v)
        except ValueError as e:
            raise ValueError(f"gf.{word}: {name}: {e}") from None
    a = _vec3(v, word, name)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError(f"gf.{word}: {name} must not be the zero vector")
    return a / n


# ================================================================================================ selector domains
_FACE_OPS = ("tag", "role", "normal")
_EDGE_OPS = ("between", "seam", "sharp", "boundary", "circular", "edges_of")
_FREE_OPS = ("all", "extreme", "parallel", "perpendicular", "where", "loose")


def natural_domain(s):
    """the set of domains a selector tree names: {'FACE'}, {'EDGE'}, set() (domain-free) or both (mixed)"""
    if not isinstance(s, S.Sel):
        raise TypeError(f"not a gf.sel selector: {type(s).__name__}")
    if s.op in _FACE_OPS:
        return {"FACE"}
    if s.op in _EDGE_OPS:
        return {"EDGE"}
    if s.op in _FREE_OPS:
        return set()
    if s.op in ("and", "or", "minus"):
        return natural_domain(s.args[0]) | natural_domain(s.args[1])
    if s.op == "grow":
        return natural_domain(s.args[0])
    raise ValueError(f"gf.sel: unknown selector {s.op!r}")


def domain_kw(domain, word, allowed):
    """domain= of delete / extrude / scale_elements: None, or 'point' / 'edge' / 'face' (lower case,
    one of `allowed`) -> None / the GN domain"""
    if domain is None:
        return None
    if not isinstance(domain, str):
        raise TypeError(f"gf.{word}: domain= takes 'point' / 'edge' / 'face', got {type(domain).__name__}")
    dom = DOMAINS.get(domain)
    if dom is None or dom not in allowed:
        raise ValueError(f"gf.{word}: domain= one of {', '.join(repr(k) for k, v in DOMAINS.items() if v in allowed)}, "
                         f"got {domain!r}")
    return dom


def resolve_domain(sel, word, default, allowed, arg="sel", domain=None):
    """the domain `sel` is evaluated on: its natural domain, else `domain` (domain= of the word, ), else `default`"""
    if not isinstance(sel, S.Sel):
        raise TypeError(f"gf.{word}: {arg} takes a gf.sel selector, got {type(sel).__name__}")
    d = natural_domain(sel)
    if len(d) > 1:
        raise TypeError(f"gf.{word}: {arg} mixes FACE and EDGE selectors ({sel!r}); convert explicitly "
                        "(gf.sel.edges_of(face_sel))")
    if domain is not None and d and next(iter(d)) != domain:
        raise TypeError(f"gf.{word}: {arg} is a {next(iter(d))} selector ({sel!r}) but domain={domain.lower()!r}; a "
                        "selector is evaluated on its own domain (domain= sets the domain of a domain-free selector: "
                        "where / extreme / all / parallel / perpendicular / loose)")
    dom = next(iter(d)) if d else (domain or default)
    if dom not in allowed:
        raise TypeError(f"gf.{word}: {arg} is a {dom} selector ({sel!r}); gf.{word} takes {' / '.join(allowed)}"
                        + (" (write gf.sel.edges_of(face_sel))" if dom == "FACE" and "EDGE" in allowed else ""))
    return dom


def _tag_ids():
    from .. import edge_ops
    return dict(edge_ops._TAGS)


def _mask(ob, sel, domain):
    from .. import edge_ops
    md = edge_ops.MeshData(ob.data)
    return S.evaluate(sel, md, domain, tag_ids=_tag_ids())


CENSUS_PREFIX = "gf_seledit_census_"     # transient POINT attributes, removed at once
ENTRY_NODE_INPUTS = {
    "GeometryNodeRealizeInstances": {"props": {}, "inputs": {"Geometry": "<link: the value>", "Selection": True,
                                                             "Realize All": True, "Depth": 0}},
    "GeometryNodeAttributeDomainSize (x2)": {"props": {"component": "CURVE | POINTCLOUD"},
                                             "inputs": {"Geometry": "<link: Realize Instances>"}},
    "GeometryNodeSeparateComponents": {"props": {}, "inputs": {"Geometry": "<link: Realize Instances>"}},
    "GeometryNodeBoundBox": {"props": {}, "inputs": {"Geometry": "<link: Separate Components Volume>",
                                                     "Use Radius": False}},
    "GeometryNodeStoreNamedAttribute (x4)": {
        "props": {"domain": "POINT", "data_type": "INT (point counts) | FLOAT_VECTOR (volume box min / max)"},
        "inputs": {"Geometry": "<link: the realised value | the 1-vertex carrier>", "Selection": True,
                   "Name": CENSUS_PREFIX + "<curve_points | cloud_points | volume_min | volume_max>",
                   "Value": "<link: the socket>"}},
    "GeometryNodeMeshLine (carrier, only for a value without mesh points)": {
        "props": {"mode": "OFFSET", "count_mode": "TOTAL"},
        "inputs": {"Count": 1, "Start Location": (0.0, 0.0, 0.0), "Offset": (0.0, 0.0, 0.0)}},
}
_CENSUS = (("curve_points", "INT"), ("cloud_points", "INT"), ("volume_min", "FLOAT_VECTOR"),
           ("volume_max", "FLOAT_VECTOR"))


def _pnode(node_type, inputs, attrs):
    from .._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=attrs)


def _gn_route(x):
    """True when edge_ops.realize evaluates x as a GN socket (procfunc to_mesh_object) -- the only route on which a
    value can carry curves / points / a volume: island results, MeshCoder islands and gf.x objects are bpy mesh
    objects (realize copies them; a non-mesh gf.x object is refused there)"""
    from .. import edge_ops
    e = edge_ops._REG.get(id(x))
    if e is not None and e[0] is x:
        return False
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        if _mc._is_island(x) or _mc._spec_of(x) is not None:
            return False
    except ImportError:  # pragma: no cover
        pass
    try:
        import bpy
        if isinstance(x, bpy.types.Object) or hasattr(x, "_item"):
            return False
        from .._core.nodes import types as nt
    except ImportError:  # pragma: no cover
        return False
    return isinstance(x, nt.ProcNode)


def _census_sockets(gr):
    """{name: socket} of the numbers of the realised value gr"""
    ds = {c: _pnode("GeometryNodeAttributeDomainSize", {"Geometry": gr}, {"component": c})
          for c in ("CURVE", "POINTCLOUD")}
    sep = _pnode("GeometryNodeSeparateComponents", {"Geometry": gr}, {})
    bb = _pnode("GeometryNodeBoundBox", {"Geometry": sep._output_socket("volume"), "Use Radius": False}, {})
    return {"curve_points": ds["CURVE"]._output_socket("point_count"),
            "cloud_points": ds["POINTCLOUD"]._output_socket("point_count"),
            "volume_min": bb._output_socket("min"), "volume_max": bb._output_socket("max")}


def _store_census(g, socks):
    for k, dt in _CENSUS:
        g = _pnode("GeometryNodeStoreNamedAttribute",
                   {"Geometry": g, "Selection": True, "Name": CENSUS_PREFIX + k, "Value": socks[k]},
                   {"domain": "POINT", "data_type": dt})
    return g


def _read_census(me):
    """the numbers stored on mesh me's first point (None when absent), the attributes removed"""
    out = {}
    for k, dt in _CENSUS:
        a = me.attributes.get(CENSUS_PREFIX + k)
        if a is None or len(a.data) == 0:
            out[k] = None
        else:
            out[k] = np.array(a.data[0].vector, dtype=np.float64) if dt == "FLOAT_VECTOR" else int(a.data[0].value)
        if a is not None:
            me.attributes.remove(me.attributes[CENSUS_PREFIX + k])     # re-fetched by name: removal invalidates refs
    return None if any(v is None for v in out.values()) else out


def _nonmesh(c):
    """the non-mesh components a names ('' = none)"""
    parts = []
    if c["curve_points"]:
        parts.append(f"{c['curve_points']} curve point(s)")
    if c["cloud_points"]:
        parts.append(f"{c['cloud_points']} point-cloud point(s)")
    if np.any(c["volume_max"] > c["volume_min"]):
        parts.append("a volume")
    return ", ".join(parts)


def _realize_gn(x, word, arg):
    """realise the GN value x with the component (module doc 'Mesh values only'): a mesh object, or TypeError"""
    from .. import edge_ops
    from .. import rt_base
    from .. import _core as pf
    try:
        gr = _pnode("GeometryNodeRealizeInstances",
                    {"Geometry": x, "Selection": True, "Realize All": True, "Depth": 0}, {})
        socks = _census_sockets(gr)
        marked = _store_census(gr, socks)
    except Exception as e:  # noqa: BLE001  (not a geometry socket)
        raise TypeError(f"gf.{word}: {arg} must be a mesh value ({type(e).__name__}: {e})") from None
    try:
        ob = edge_ops.realize(marked)
    except (TypeError, AttributeError) as e:
        raise TypeError(f"gf.{word}: {arg} must be a mesh value ({type(e).__name__}: {e})") from None
    c = _read_census(ob.data)
    empty = c is None
    if empty:
        # no mesh point carried the numbers: to_mesh_object returned its one-vertex placeholder; measure on a carrier
        carrier = _pnode("GeometryNodeMeshLine", {"Count": 1, "Start Location": (0.0, 0.0, 0.0),
                                                  "Offset": (0.0, 0.0, 0.0)}, {"mode": "OFFSET", "count_mode": "TOTAL"})
        probe = rt_base.item(pf.nodes.execute.execute.to_mesh_object(_store_census(carrier, socks)))
        try:
            c = _read_census(probe.data)
        finally:
            edge_ops._drop_obj(probe)
        if c is None:
            edge_ops._drop_obj(ob)
            raise RuntimeError(f"gf.{word}: the island-entry census of {arg} returned no numbers")
    bad = _nonmesh(c)
    if bad:
        edge_ops._drop_obj(ob)
        raise TypeError(f"gf.{word}: {arg} must be a mesh value; it carries {bad} (the mesh words do not edit curves, "
                        "point clouds or volumes: convert them first, e.g. gf.gn.geo.curve_to_mesh, or keep the GN "
                        "node in the text)")
    if empty:
        ob.data.clear_geometry()            # procfunc's placeholder vertex: the value is an EMPTY mesh
        _event(word, "empty_input", arg)
    return ob


def _enter(x, word, arg="x"):
    """a fresh world-frame bpy MESH object holding the value x (edge_ops.realize); never mutates x.  A GN value with
    a non-mesh component raises TypeError (`_realize_gn`)."""
    from .. import edge_ops
    if isinstance(x, (list, tuple, str, bytes, numbers.Number)) or x is None:
        raise TypeError(f"gf.{word}: {arg} must be a mesh value, got a {type(x).__name__} (a profile / piece list or "
                        "a number is not a mesh)")
    if _gn_route(x):
        return _realize_gn(x, word, arg)
    try:
        ob = edge_ops.realize(x)
    except (TypeError, AttributeError) as e:
        raise TypeError(f"gf.{word}: {arg} must be a mesh value ({type(e).__name__}: {e})") from None
    if getattr(ob, "type", None) != "MESH":
        t = getattr(ob, "type", type(ob).__name__)
        try:
            edge_ops._drop_obj(ob)
        except Exception:  # noqa: BLE001
            pass
        raise TypeError(f"gf.{word}: {arg} must be a mesh value, got a {t} object")
    return ob


def _drop(ob):
    from .. import edge_ops
    edge_ops._drop_obj(ob)


def _exit(ob, word):
    """canonical element order (spec 8.1), then Object Info back into the node graph"""
    from .. import edge_ops
    me = ob.data
    canon_mesh(me, ob)
    if len(me.vertices) == 0:
        _event(word, "empty_result")
    return edge_ops.handback(ob)


def _new_object(word):
    import bpy
    from .. import edge_ops
    name = edge_ops._nm("s")
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ================================================================================================ canonical order
_ATTR_KEYS = {  # data_type -> (foreach key, components, numpy dtype)
    "FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
    "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, np.float32), "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_COLOR": ("color", 4, np.float32), "BYTE_COLOR": ("color_srgb", 4, np.float32),
    "INT32_2D": ("value", 2, np.int32), "INT16_2D": ("value", 2, np.int32), "QUATERNION": ("value", 4, np.float32),
    "FLOAT4X4": ("value", 16, np.float32)}
_TOPOLOGY = ("position", ".edge_verts", ".corner_vert", ".corner_edge")


def _read_attr(a, n):
    key, k, dt = _ATTR_KEYS[a.data_type]
    if dt is bool:
        buf = [False] * (n * k)
        a.data.foreach_get(key, buf)
        return np.array(buf, dtype=bool).reshape(n, k)
    buf = np.empty(n * k, dtype=dt)
    a.data.foreach_get(key, buf)
    return buf.reshape(n, k)


def _write_attr(me, name, data_type, domain, arr):
    a = me.attributes.new(name, data_type, domain)
    key, k, dt = _ATTR_KEYS[data_type]
    if dt is bool:
        a.data.foreach_set(key, [bool(b) for b in arr.ravel()])
    else:
        a.data.foreach_set(key, np.ascontiguousarray(arr, dtype=dt).ravel())


def _face_order(cv, ls, lt):
    """(new face -> old face, per old face the rotation k of its sort key: the corner cycle read from its lowest
    vertex).  Faces sort by that rotation-invariant key, stably."""
    nF = len(ls)
    rot = np.zeros(nF, dtype=np.int64)
    if nF == 0:
        return np.zeros(0, dtype=np.int64), rot
    tmax = int(lt.max())
    if tmax <= 64:
        M = np.full((nF, tmax), -1, dtype=np.int64)
        for t in np.unique(lt):
            idx = np.flatnonzero(lt == t)
            cyc = cv[ls[idx][:, None] + np.arange(t)[None, :]]
            k = np.argmin(cyc, axis=1)
            rot[idx] = k
            M[idx, :t] = cyc[np.arange(len(idx))[:, None], (k[:, None] + np.arange(t)[None, :]) % t]
        order = np.lexsort(tuple(M[:, c] for c in range(tmax - 1, -1, -1)))     # stable; column 0 primary
        return order.astype(np.int64), rot
    keys = []
    for f in range(nF):
        ids = cv[ls[f]:ls[f] + lt[f]].tolist()
        k = ids.index(min(ids))
        rot[f] = k
        keys.append((tuple(ids[k:] + ids[:k]), f))
    keys.sort()
    return np.array([f for _, f in keys], dtype=np.int64), rot


def _deform_weights(me, ob):
    """per-vertex [(group index, weight)] when the mesh carries vertex-group weights (a gf.x object's vertex groups:
    they are not generic attributes and clear_geometry drops them), else None"""
    if ob is not None and len(getattr(ob, "vertex_groups", ())) == 0:
        return None
    dv = [[(g.group, g.weight) for g in v.groups] for v in me.vertices]
    return dv if any(dv) else None


def _restore_deform(me, dv):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    dl = bm.verts.layers.deform.verify()
    bm.verts.ensure_lookup_table()
    for i, gs in enumerate(dv):
        for g, w in gs:
            bm.verts[i][dl][g] = w
    bm.to_mesh(me)
    bm.free()


def canon_mesh(me, ob=None):
    """Rebuild mesh `me` in canonical element order (module docstring); geometry, winding, attributes and vertex-group
    weights unchanged (`ob`: the mesh's object, only to skip the vertex-group scan when it has no groups).  Returns
    (face order, edge order) as new -> old index arrays."""
    nV, nE, nF, nL = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    co = np.empty(nV * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    E = np.empty(nE * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(nE, 2)
    cv = np.empty(nL, dtype=np.int64)
    ce = np.empty(nL, dtype=np.int64)
    me.loops.foreach_get("vertex_index", cv)
    me.loops.foreach_get("edge_index", ce)
    ls = np.empty(nF, dtype=np.int64)
    lt = np.empty(nF, dtype=np.int64)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    ford, rot = _face_order(cv, ls, lt)
    new_lt = lt[ford]
    new_ls = np.zeros(nF, dtype=np.int64)
    if nF:
        new_ls[1:] = np.cumsum(new_lt)[:-1]
    # each face keeps its OWN corner order (start included): rotating the corners of a non-planar quad changes the
    # diagonal Blender triangulates it along (export, GN Triangulate FIXED), i.e. the geometry
    off = np.arange(nL, dtype=np.int64) - np.repeat(new_ls, new_lt)
    lord = np.repeat(ls[ford], new_lt) + off
    emin, emax = E.min(axis=1) if nE else np.zeros(0, np.int64), E.max(axis=1) if nE else np.zeros(0, np.int64)
    eord = np.lexsort((emax, emin)).astype(np.int64) if nE else np.zeros(0, dtype=np.int64)
    inv_e = np.empty(nE, dtype=np.int64)
    inv_e[eord] = np.arange(nE, dtype=np.int64)
    identical = (np.array_equal(ford, np.arange(nF)) and np.array_equal(lord, np.arange(nL))
                 and np.array_equal(eord, np.arange(nE)) and np.array_equal(E[:, 0], emin))
    if identical:
        return ford, eord
    saved = []
    for a in list(me.attributes):
        nm = a.name
        if nm in _TOPOLOGY or nm.startswith("."):
            continue
        if a.data_type not in _ATTR_KEYS:
            _event("canon", "attr_dropped", f"{nm}:{a.data_type}")
            continue
        n = {"POINT": nV, "EDGE": nE, "FACE": nF, "CORNER": nL}.get(a.domain)
        if n is None:
            continue
        arr = _read_attr(a, n)
        perm = {"POINT": None, "EDGE": eord, "FACE": ford, "CORNER": lord}[a.domain]
        saved.append((nm, a.data_type, a.domain, arr if perm is None else arr[perm]))
    uv_active = me.uv_layers.active.name if me.uv_layers.active is not None else None
    dverts = _deform_weights(me, ob)
    me.clear_geometry()
    me.vertices.add(nV)
    me.vertices.foreach_set("co", co)
    me.edges.add(nE)
    me.edges.foreach_set("vertices", np.stack([emin[eord], emax[eord]], axis=1).astype(np.int32).ravel())
    me.loops.add(nL)
    me.loops.foreach_set("vertex_index", cv[lord].astype(np.int32))
    me.loops.foreach_set("edge_index", inv_e[ce[lord]].astype(np.int32))
    me.polygons.add(nF)
    me.polygons.foreach_set("loop_start", new_ls.astype(np.int32))
    for nm, dt, dom, arr in saved:
        if me.attributes.get(nm) is not None:          # re-created by the geometry calls (none expected)
            me.attributes.remove(me.attributes[nm])
        _write_attr(me, nm, dt, dom, arr)
    if uv_active is not None and me.uv_layers.get(uv_active) is not None:
        me.uv_layers.active = me.uv_layers[uv_active]
    me.update()
    if dverts is not None:
        _restore_deform(me, dverts)
        me.update()
    return ford, eord


# ================================================================================================ GN island
_IMPLICIT = object()               # input deliberately left unlinked: the node's implicit field


def _same_value(got, want):
    """a node property / socket value equals the pinned one (float32 storage; vectors element-wise)"""
    if isinstance(want, (tuple, list, np.ndarray)):
        try:
            return np.array_equal(np.asarray(tuple(got), dtype=np.float32), np.asarray(want, dtype=np.float32))
        except TypeError:
            return False
    if isinstance(want, bool):
        return isinstance(got, (bool, np.bool_)) and bool(got) == want
    if _is_num(want):
        return _is_num(got) and np.float32(got) == np.float32(want)
    return got == want


class _Link:
    __slots__ = ("socket",)

    def __init__(self, socket):
        self.socket = socket


# properties a later Blender added to a node the pinned tables name, with the value that keeps Blender 5.0.1's node
# (Blender 5.2.6, the opt-in runtime): written with the pinned ones wherever the node has them (5.0.1's nodes have none)
ADDED_PROPS = {"FunctionNodeInputVector": {"vector_dimensions": 3},                 # 5.2: 2-, 3- or 4-component vectors
               "GeometryNodeRealizeInstances": {"realize_to_point_domain": False}}


def _own_props(n):
    import bpy
    base = set(bpy.types.GeometryNode.bl_rna.properties.keys()) | set(bpy.types.Node.bl_rna.properties.keys())
    return {p.identifier for p in n.bl_rna.properties if p.identifier not in base and not p.is_readonly}


class _Tree:
    """a Geometry Nodes tree Geometry -> ... -> Geometry whose every node input / property is pinned"""

    def __init__(self, word):
        import bpy
        self.t = bpy.data.node_groups.new(f"gf_seledit_{word}", "GeometryNodeTree")
        self.t.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        self.t.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.gin = self.t.nodes.new("NodeGroupInput")
        self.gout = self.t.nodes.new("NodeGroupOutput")
        self.word = word

    def node(self, idname, props, inputs):
        n = self.t.nodes.new(idname)
        own = _own_props(n)
        added = {k: v for k, v in ADDED_PROPS.get(idname, {}).items() if k in own}
        if added:
            props = dict(props, **added)
        if own != set(props):
            raise RuntimeError(f"gf.{self.word}: {idname} has properties {sorted(own)}, the pinned table "
                               f"{sorted(props)} (Blender changed the node: update NODE_INPUTS)")
        for k, v in props.items():
            setattr(n, k, v)
            if not _same_value(getattr(n, k), v):
                raise RuntimeError(f"gf.{self.word}: {idname}.{k} = {v!r} did not stick ({getattr(n, k)!r})")
        names = [s.name for s in n.inputs]
        if len(set(names)) != len(names) or set(names) != set(inputs):
            raise RuntimeError(f"gf.{self.word}: {idname} has inputs {names}, the pinned table {sorted(inputs)} "
                               "(Blender changed the node: update NODE_INPUTS)")
        for s in n.inputs:
            v = inputs[s.name]
            if isinstance(v, _Link):
                self.t.links.new(v.socket, s)
            elif v is _IMPLICIT:
                continue
            else:
                s.default_value = v
                if not _same_value(s.default_value, v):
                    raise RuntimeError(f"gf.{self.word}: {idname}.{s.name} = {v!r} did not stick "
                                       f"({s.default_value!r})")
        return n

    def vector(self, v):
        """a constant vector FIELD (an input with an implicit field ignores its default_value: link one)"""
        n = self.node("FunctionNodeInputVector", {"vector": tuple(float(c) for c in v)}, {})
        return _Link(n.outputs[0])

    def selection(self):
        """the evaluated selector: Named Attribute (BOOLEAN) SEL_ATTR"""
        spec = _NAMED["GeometryNodeInputNamedAttribute"]
        n = self.node("GeometryNodeInputNamedAttribute", spec["props"], spec["inputs"])
        return n.outputs["Attribute"]

    def run(self, ob, out_socket):
        """link `out_socket` to the group output, apply the tree as a modifier on ob, drop the tree"""
        import bpy
        self.t.links.new(out_socket, self.gout.inputs[0])
        m = ob.modifiers.new(f"gf_{self.word}", "NODES")
        m.node_group = self.t
        mname = m.name                 # never touch `m` after the apply: the applied modifier is freed
        try:
            with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
                bpy.ops.object.modifier_apply(modifier=mname)
        except RuntimeError as e:
            # the node chain deleted everything: Blender refuses to apply a result without a mesh component
            # ("Evaluated geometry from modifier does not contain a mesh"); the word's value is the empty mesh
            if "does not contain a mesh" not in str(e):
                raise
            ob.data.clear_geometry()
        finally:
            left = ob.modifiers.get(mname)
            if left is not None:
                ob.modifiers.remove(left)
            bpy.data.node_groups.remove(self.t)
        a = ob.data.attributes.get(SEL_ATTR)
        if a is not None:
            ob.data.attributes.remove(a)


def _store_mask(ob, domain, mask):
    me = ob.data
    a = me.attributes.get(SEL_ATTR)
    if a is not None:
        me.attributes.remove(a)
    a = me.attributes.new(SEL_ATTR, "BOOLEAN", domain)
    a.data.foreach_set("value", [bool(b) for b in mask])


def _selected_island(x, sel, word, default, allowed, domain=None):
    """realise x, evaluate sel on it -> (object, domain, mask) or None after an empty_sel no-op"""
    dom = resolve_domain(sel, word, default, allowed, domain=domain)
    ob = _enter(x, word)
    mask = _mask(ob, sel, dom)
    if not mask.any():
        _event(word, "empty_sel", repr(sel))
        _drop(ob)
        return None
    _store_mask(ob, dom, mask)
    return ob, dom, mask


# ================================================================================================ bmesh helpers
_BM_PARAMS = {}


def _bm_params(op):
    """the documented parameter names of bmesh.ops.<op> (its signature line), cached"""
    if op not in _BM_PARAMS:
        import bmesh
        import re
        doc = getattr(bmesh.ops, op).__doc__ or ""
        m = re.search(r"\(bmesh,?\s*(.*?)\)\s*$", doc.splitlines()[0])
        names = re.findall(r"(\w+)=", m.group(1)) if m else []
        if not names:
            raise RuntimeError(f"bmesh.ops.{op}: cannot read its parameter list")
        _BM_PARAMS[op] = tuple(names)
    return _BM_PARAMS[op]


def _bm_call(word, op, bm, **kw):
    """bmesh.ops.<op>(bm, **kw) with EVERY documented parameter written (spec 5 header)"""
    import bmesh
    want = set(_bm_params(op)) - set(BM_UNPASSABLE.get(op, ()))
    if set(kw) != want:
        raise RuntimeError(f"gf.{word}: bmesh.ops.{op} parameters {sorted(want)}, given {sorted(kw)} "
                           "(update the pinned table)")
    return getattr(bmesh.ops, op)(bm, **kw)


def _bm_of(ob):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    return bm


def _bm_back(bm, ob):
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


# ================================================================================================ GN words
def delete_mode_kw(mode):
    """mode= of delete: 'all' / 'edge_face' / 'only_face' (lower case) -> the GN Mode"""
    if not isinstance(mode, str):
        raise TypeError(f"gf.delete: mode= takes 'all' / 'edge_face' / 'only_face', got {type(mode).__name__}")
    m = DELETE_MODES.get(mode)
    if m is None:
        raise ValueError(f"gf.delete: mode= one of {', '.join(repr(k) for k in DELETE_MODES)}, got {mode!r}")
    return m


def delete(x, sel, *, domain=None, mode="all"):
    """GN Delete Geometry (mode ALL / EDGE_FACE / ONLY_FACE) of the selected elements (SEMANTICS['delete'])."""
    allowed = ("POINT", "EDGE", "FACE")
    gmode = delete_mode_kw(mode)
    got = _selected_island(x, sel, "delete", "POINT", allowed, domain_kw(domain, "delete", allowed))
    if got is None:
        return x
    ob, dom, _m = got
    t = _Tree("delete")
    n = t.node("GeometryNodeDeleteGeometry", {"domain": dom, "mode": gmode},
               {"Geometry": _Link(t.gin.outputs[0]), "Selection": _Link(t.selection())})
    t.run(ob, n.outputs["Geometry"])
    return _exit(ob, "delete")


def extrude(x, sel, offset, *, direction="normal", individual=False, domain=None):
    """GN Extrude Mesh of the selected faces / edges / points (SEMANTICS['extrude'])."""
    off = _real(offset, "extrude", "offset")
    ind = _flag(individual, "extrude", "individual")
    if isinstance(direction, str) and direction == "normal":
        dvec = None
    else:
        dvec = _unit(direction, "extrude", "direction")
    allowed = ("FACE", "EDGE", "POINT")
    forced = domain_kw(domain, "extrude", allowed)
    dom = resolve_domain(sel, "extrude", "FACE", ("FACE", "EDGE") if forced is None else allowed, domain=forced)
    if ind and dom != "FACE":
        raise ValueError(f"gf.extrude: individual=True extrudes faces one by one; the selection is on the {dom} domain")
    got = _selected_island(x, sel, "extrude", "FACE", ("FACE", "EDGE") if forced is None else allowed, forced)
    if got is None:
        return x
    ob, dom, _m = got
    t = _Tree("extrude")
    if dvec is None:
        nrm = t.node("GeometryNodeInputNormal", {"legacy_corner_normals": False}, {})
        offset_in = _Link(nrm.outputs["Normal"])
    else:
        offset_in = t.vector(dvec)
    n = t.node("GeometryNodeExtrudeMesh", {"mode": _DOMAIN_MODE[dom]},
               {"Mesh": _Link(t.gin.outputs[0]), "Selection": _Link(t.selection()), "Offset": offset_in,
                "Offset Scale": off, "Individual": ind})
    t.run(ob, n.outputs["Mesh"])
    return _exit(ob, "extrude")


def scale_elements(x, sel, factor, *, center=None, domain=None):
    """GN Scale Elements (UNIFORM) of the selected faces / edges (SEMANTICS['scale_elements'])."""
    f = _real(factor, "scale_elements", "factor")
    c = None if center is None else _vec3(center, "scale_elements", "center")
    allowed = ("FACE", "EDGE")
    got = _selected_island(x, sel, "scale_elements", "FACE", allowed, domain_kw(domain, "scale_elements", allowed))
    if got is None:
        return x
    ob, dom, _m = got
    t = _Tree("scale_elements")
    n = t.node("GeometryNodeScaleElements", {"domain": dom},
               {"Geometry": _Link(t.gin.outputs[0]), "Selection": _Link(t.selection()), "Scale": f,
                "Center": _IMPLICIT if c is None else t.vector(c), "Scale Mode": "Uniform",
                "Axis": (1.0, 0.0, 0.0)})
    t.run(ob, n.outputs["Geometry"])
    return _exit(ob, "scale_elements")


def triangulate(x, *, quad=None):
    """GN Triangulate of every face (SEMANTICS['triangulate']); quad=None = DEFAULT_QUAD."""
    q = DEFAULT_QUAD if quad is None else _choice(quad, "triangulate", "quad", tuple(QUAD_METHODS))
    ob = _enter(x, "triangulate")
    t = _Tree("triangulate")
    n = t.node("GeometryNodeTriangulate", {},
               {"Mesh": _Link(t.gin.outputs[0]), "Selection": True, "Quad Method": QUAD_METHODS[q],
                "N-gon Method": NGON_METHOD})
    t.run(ob, n.outputs["Mesh"])
    return _exit(ob, "triangulate")


# ================================================================================================ BM words
def subdivide(x, cuts, *, edges=None):
    """bmesh subdivide_edges of the selected (default: all) edges (SEMANTICS['subdivide'])."""
    n = _count(cuts, "subdivide", "cuts")
    if edges is not None:
        resolve_domain(edges, "subdivide", "EDGE", ("EDGE",), arg="edges")
    ob = _enter(x, "subdivide")
    if edges is None:
        emask = np.ones(len(ob.data.edges), dtype=bool)
    else:
        emask = _mask(ob, edges, "EDGE")
    if not emask.any():
        _event("subdivide", "empty_sel", repr(edges))
        _drop(ob)
        return x
    bm = _bm_of(ob)
    sel_edges = [bm.edges[i] for i in np.flatnonzero(emask)]
    _bm_call("subdivide", "subdivide_edges", bm, edges=sel_edges, cuts=n, **BM_SUBDIVIDE_EDGES)
    _bm_back(bm, ob)
    return _exit(ob, "subdivide")


def _normal_as_written(v, word, name):
    """an axis name -> its unit vector"""
    if isinstance(v, str):
        return _unit(v, word, name)
    a = _vec3(v, word, name)
    if float(np.linalg.norm(a)) < 1e-12:
        raise ValueError(f"gf.{word}: {name} must not be the zero vector")
    return a


def _normalize_f32(v):
    """BLI normalize_v3 in float32 arithmetic (mesh.bisect normalises its fill normal so)"""
    a = np.asarray(v, dtype=np.float32)
    d = np.float32(a[0] * a[0]) + np.float32(a[1] * a[1])
    d = np.float32(d + np.float32(a[2] * a[2]))
    d = np.float32(np.sqrt(d))
    return a * np.float32(np.float32(1.0) / d)


def bisect(x, plane_at, normal, *, keep="+", fill=False):
    """bmesh bisect_plane (+ mesh.bisect's fill) (SEMANTICS['bisect'])."""
    co = _vec3(plane_at, "bisect", "plane_at")
    no = _normal_as_written(normal, "bisect", "normal")
    _choice(keep, "bisect", "keep", KEEP)
    fl = _flag(fill, "bisect", "fill")
    ob = _enter(x, "bisect")
    bm = _bm_of(ob)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    r = _bm_call("bisect", "bisect_plane", bm, geom=geom, plane_co=tuple(float(c) for c in co),
                 plane_no=tuple(float(c) for c in no), clear_outer=(keep == "-"), clear_inner=(keep == "+"),
                 **BM_BISECT_PLANE)
    if fl:
        import bmesh
        cut = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
        if cut:
            # mesh.bisect: normalize_v3_v3(normal_fill, plane_no) -- never negated ("the fill normal sign is ignored
            # as the face-winding is defined by surrounding faces"; negating it reorders the fill)
            nf = _normalize_f32(no)
            rf = _bm_call("bisect", "triangle_fill", bm, edges=cut, normal=tuple(float(c) for c in nf),
                          **BM_BISECT_FILL)
            faces = [f for f in rf["geom"] if isinstance(f, bmesh.types.BMFace) and f.is_valid]
            if faces:
                _bm_call("bisect", "face_attribute_fill", bm, faces=faces, **BM_FACE_ATTRIBUTE_FILL)
        else:
            _event("bisect", "fill_no_cut")
    _bm_back(bm, ob)
    return _exit(ob, "bisect")


def _chain_ok(edges):
    """edges form ONE connected simple chain (open path or closed loop): every vertex degree <= 2, one component"""
    if not edges:
        return False
    adj = {}
    for e in edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(v) > 2 for v in adj.values()):
        return False
    start = next(iter(adj))
    seen, stack = {start}, [start]
    while stack:
        v = stack.pop()
        for w in adj[v]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == len(adj)


def bridge(a, b, *, segments=1, twist=0, merge=False):
    """bmesh bridge_loops between a's and b's open chains (+ subdivide_edgering) (SEMANTICS['bridge'])."""
    seg = _count(segments, "bridge", "segments")
    tw = _int(twist, "bridge", "twist")
    mg = _flag(merge, "bridge", "merge")
    if mg and seg > 1:
        raise ValueError("gf.bridge: merge=True joins the loops; segments > 1 needs merge=False")
    oa = _enter(a, "bridge", "a")
    try:
        ob_b = _enter(b, "bridge", "b")
    except Exception:
        _drop(oa)
        raise
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(oa.data)
    na_e = len(bm.edges)
    bm.from_mesh(ob_b.data)
    _drop(ob_b)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.index_update()
    bm.normal_update()
    ea = [e for e in bm.edges[:na_e] if len(e.link_faces) <= 1]
    eb = [e for e in bm.edges[na_e:] if len(e.link_faces) <= 1]
    for nm, es in (("a", ea), ("b", eb)):
        if not _chain_ok(es):
            bm.free()
            _drop(oa)
            raise ValueError(f"gf.bridge: {nm} must have exactly one open boundary loop / wire chain "
                             f"({len(es)} boundary edges that do not form one simple chain)")
    try:
        r = _bm_call("bridge", "bridge_loops", bm, edges=ea + eb, use_merge=mg, twist_offset=tw, **BM_BRIDGE_LOOPS)
    except Exception as e:  # noqa: BLE001
        bm.free()
        _drop(oa)
        raise ValueError(f"gf.bridge: bridge_loops failed: {e}") from None
    if seg > 1:
        _bm_call("bridge", "subdivide_edgering", bm, edges=list(r["edges"]), cuts=seg - 1, **BM_SUBDIVIDE_EDGERING)
    _bm_back(bm, oa)
    return _exit(oa, "bridge")


def orient(x):
    """bmesh recalc_face_normals of every face (SEMANTICS['orient'])."""
    ob = _enter(x, "orient")
    bm = _bm_of(ob)
    _bm_call("orient", "recalc_face_normals", bm, faces=list(bm.faces), **BM_RECALC_FACE_NORMALS)
    _bm_back(bm, ob)
    return _exit(ob, "orient")


# ================================================================================================ fill3d
def _loops3d(loop3d):
    """one loop (sequence of 3-D points) or a list of loops -> [ (n_i, 3) float arrays ]"""
    def one(seq):
        try:
            pts = [list(p) for p in seq]
        except TypeError:
            return None
        if not pts or any(len(p) != 3 or not all(_is_num(c) for c in p) for p in pts):
            return None                     # points are (x, y, z) of real numbers (no str / bool)
        return np.asarray([[float(c) for c in p] for p in pts], dtype=np.float64)
    if isinstance(loop3d, (str, bytes)):
        raise TypeError("gf.fill: a 3-D loop is a sequence of (x, y, z) points")
    try:
        items = list(loop3d)
    except TypeError:
        raise TypeError(f"gf.fill: a 3-D loop is a sequence of (x, y, z) points, got {type(loop3d).__name__}") \
            from None
    a = one(items)
    loops = [a] if a is not None else [one(it) for it in items]
    if not loops or any(lp is None for lp in loops):
        raise TypeError("gf.fill: a 3-D loop is a sequence of (x, y, z) points (or a list of such loops)")
    out = []
    for lp in loops:
        if not np.isfinite(lp).all():
            raise ValueError("gf.fill: loop points must be finite")
        if len(lp) >= 2 and np.array_equal(lp[0], lp[-1]):
            lp = lp[:-1]
        if len(lp) < 3:
            raise ValueError(f"gf.fill: a loop needs >= 3 distinct points, got {len(lp)}")
        out.append(lp)
    return out


def newell(P):
    """Newell's normal of a closed polygon (unnormalised: |N| = 2 x the projected area)"""
    Q = np.roll(P, -1, axis=0)
    return np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                     np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                     np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])


def _fill_pieces(tris, es, normals):
    """the connected pieces of a triangle_fill (triangles joined by a shared edge), each with the loop it is wound
    along -- the largest (|Newell|) loop whose edges bound it: a ring's outer loop, a disjoint loop itself -- and the
    indices of the loops no triangle touches"""
    loop_of = {e: li for li, ee in enumerate(es) for e in ee}
    tri_set = set(tris)
    comp, pieces = {}, []
    for f0 in tris:
        if f0 in comp:
            continue
        cid = len(pieces)
        comp[f0] = cid
        members, stack = [f0], [f0]
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in tri_set and g not in comp:
                        comp[g] = cid
                        members.append(g)
                        stack.append(g)
        pieces.append(members)
    size = [float(np.linalg.norm(n)) for n in normals]
    touched, out = set(), []
    for members in pieces:
        ref = None
        for f in members:
            for e in f.edges:
                li = loop_of.get(e)
                if li is not None:
                    touched.add(li)
                    if ref is None or size[li] > size[ref]:
                        ref = li
        out.append((members, ref if ref is not None else int(np.argmax(size))))
    return out, [li for li in range(len(es)) if li not in touched]


def _consistent_winding(fs):
    """flip faces of the connected piece `fs` so every edge two of them share is crossed in opposite directions
    (breadth-first from fs[0], which keeps its winding).  The flips are decided first and applied after the walk:
    flipping a face while walking the radial loop cycles it belongs to would change those cycles under the walk."""
    piece = set(fs)
    flip = {fs[0]: False}
    queue = [fs[0]]
    while queue:
        f = queue.pop(0)
        for lp in f.loops:
            for lp2 in lp.edge.link_loops:
                g = lp2.face
                if g == f or g in flip or g not in piece:
                    continue
                # the same direction along the shared edge (after f's own flip) means g is wound against f
                flip[g] = flip[f] ^ (lp2.vert == lp.vert)
                queue.append(g)
    for f in fs:
        if flip.get(f):
            f.normal_flip()


def fill3d(loop3d, *, mode="ngon"):
    """a new mesh closing 3-D point loops (SEMANTICS['fill3d'])."""
    _choice(mode, "fill", "mode", FILL_MODES)
    loops = _loops3d(loop3d)
    normals = [newell(lp) for lp in loops]
    if any(float(np.linalg.norm(n)) < 1e-12 for n in normals):
        raise ValueError("gf.fill: a loop encloses no area (collinear or self-cancelling points)")
    import bmesh
    bm = bmesh.new()
    vs, es = [], []
    for lp in loops:
        v = [bm.verts.new(tuple(p)) for p in lp]
        e = [bm.edges.new((v[i], v[(i + 1) % len(v)])) for i in range(len(v))]
        vs.append(v)
        es.append(e)
    groups = []                    # [(faces, the loop they are wound along)]
    if mode == "ngon":
        for li, (v, e) in enumerate(zip(vs, es)):
            r = _bm_call("fill3d", "contextual_create", bm, geom=v + e, **BM_CONTEXTUAL_CREATE)
            groups += [([f], li) for f in r["faces"]]
    else:
        r = _bm_call("fill3d", "triangle_fill", bm, edges=[x for e in es for x in e], **BM_TRIANGLE_FILL)
        tris = [f for f in r["geom"] if isinstance(f, bmesh.types.BMFace)]
        if tris:
            groups, unfilled = _fill_pieces(tris, es, normals)
            if unfilled:
                bm.free()
                raise ValueError(f"gf.fill: mode='tris' left loop(s) {unfilled} unfilled (scanfill found no "
                                 "triangle bounded by them)")
    if not groups:
        bm.free()
        raise ValueError("gf.fill: the loop produced no face (degenerate loop)")
    # wind every piece along its loop (per piece, not along the largest loop of the whole call):
    # first one consistent winding over the piece (triangle_fill's own output is NOT always consistent: a warped loop
    # (a saddle) comes back with neighbouring triangles crossing their shared edge in the same direction),
    # then the piece's vector area (sum of normal x area = half the Newell vector of its boundary) against the loop's
    for fs, li in groups:
        _consistent_winding(fs)
    bm.normal_update()
    for fs, li in groups:
        va = np.sum([np.asarray(f.normal, dtype=np.float64) * f.calc_area() for f in fs], axis=0)
        if float(np.dot(va, normals[li])) < 0:
            for f in fs:
                f.normal_flip()
    bm.normal_update()
    ob = _new_object("fill3d")
    _bm_back(bm, ob)
    return _exit(ob, "fill3d")


# ================================================================================================ exports
IMPLEMENTATIONS = {
    "delete": {"v1": delete}, "extrude": {"v1": extrude}, "subdivide": {"v1": subdivide}, "bisect": {"v1": bisect},
    "bridge": {"v1": bridge}, "scale_elements": {"v1": scale_elements},
    "orient": {"v1": orient}, "triangulate": {"v1": triangulate},
}
for _w, _d in IMPLEMENTATIONS.items():
    _d["v1"]._gf_impl = f"seledit.{_w}_v1"
fill3d._gf_impl = "seledit.fill3d"
HELPERS = {"fill3d": fill3d}
