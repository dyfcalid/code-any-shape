"""GeoFunc escape words, L2a / L2b (spec 4.2, 5.11, 8.1, 8.4, 11.3).
NATIVE v1 implementations from birth (spec 8.3): no v0, no existing row changes.

    vertices(x)                        -> ndarray (n, 3)       L2a  immediate
    with_vertices(x, V)                -> Mesh                 L2a
    raycast(x, origins, dirs, *, length=100) -> (hit, loc, normal)   L2a  immediate, GN Raycast
    nearest(x, points)                 -> (loc, normal)        L2a  immediate, GN Geometry Proximity + Sample Nearest Surface
    island(x, fn)                      -> Mesh                 L2b  fn(bm) -> None on a bmesh COPY of x

Element order (spec 8.1).
    vertices(x)          x's native order: GN evaluation order for GN values, the island object's order for island
                         values (an island exit is canonical, so vertices(island(...)) reads the canonical order)
    with_vertices(x, V)  x's order unchanged (V is indexed by it): vertices(with_vertices(x, V)) == float32(V), exactly
    island(x, fn)        fn sees the bmesh in x's native order (lookup tables ensured: bm.verts[i] is vertices(x)[i]);
                         the EXIT is canonical (canonical_rebuild): vertices sorted by (x, y, z) (ties: by the sorted
                         positions of their edge neighbours, then by the bmesh order -- only coincident vertices with
                         coincident neighbourhoods keep a history-dependent order, and they are geometrically
                         interchangeable), faces sorted by their ROTATION-INVARIANT key (the corner cycle in new vertex
                         indices rotated to its lowest vertex) while every face KEEPS ITS OWN CORNER ORDER (corner start
                         and winding as fn left them: the corner start is geometry -- Blender splits a quad along its
                         corner 0-2 diagonal and fills an n-gon from its corner order, so rotating corners would change
                         the exported / ray-cast / sampled surface of a non-planar face), edges sorted by (low, high)
                         vertex; every non-internal attribute carried by the permutation of its domain.  The result
                         depends only on the geometry fn made (positions, faces with their corner cycles, loose edges),
                         not on the order bmesh allocated it in (spec 8.1: bmesh island order is history-dependent;
                         bmesh's seq.sort / allocation order never move a face's first corner)
    raycast / nearest    one result row per query row, in the caller's order

Construction facts.  with_vertices and island move geometry arbitrarily, so the construct facts the selectors read
(gf_crv, gf_cax, gf_cax2, gf_sg, gf_sga, gf_sgt: registry ATTRIBUTES, spec 6.1) are REMOVED on their outputs ("no
construction fact", GF_CRV 0 -- the state of an untwinned GN value); names (gf_tag, gf_seg, gf_role, gf_part, gf_eop,
gf_seam, crease_edge, ...) are kept.

island's fn (spec 5.11: no bpy, no files, no object names inside fn).  Enforced:
    static   fn must be a Python function; its code (and every nested code object) may not import, may not name a
             forbidden global (bpy gf pf procfunc os sys io shutil subprocess pathlib importlib builtins open exec eval
             compile __import__ globals locals vars input breakpoint getattr setattr delattr ...) or a frame / globals /
             dynamic-attribute dunder or helper attribute (__globals__ __builtins__ __code__ __closure__ __subclasses__
             __getattribute__ __getattr__ __setattr__ f_globals f_back gi_frame attrgetter methodcaller get_field ...);
             its closure cells and default values may not hold a bpy datablock / collection, a module of that list, or
             the gf / pf namespaces.  (getattr / setattr / delattr are refused outright, also with a literal name:
             island code writes attribute access directly)
    runtime  while fn runs, an audit hook refuses every file write, every mutating os / shutil / tempfile event,
             processes and sockets, and every file READ or directory LISTING (os.listdir / os.scandir / glob) unless the
             import machinery (or linecache, for a warning's source line) performs it inside fn's call for a path
             under a sys.path entry -- so a lazy import fn triggers (numpy / scipy submodules, the prelude's lazy
             proxies) works, while fn reading or listing any file itself does not; bpy.data's datablock names
             (objects, meshes, curves, collections, node groups, materials, textures, images, ...) must be the same
             before and after fn (no datablock created, removed or renamed); the bmesh must still be valid; fn must
             return None
    after    the bmesh is freed: a reference fn kept raises ReferenceError
Not enforced (documented): the static scan is a deny list, not a proof: (1) a helper DEFINED IN THE PROGRAM and called
by fn is not scanned (its bpy use is caught only when it creates / removes / renames a datablock); (2) DYNAMIC
attribute access by routes the list does not name (reflection helpers of other modules, format-string fields that
read attributes) is not detected; (3) edits of the STATE of existing datablocks -- scene settings such as
frame_current, another mesh's vertices, a material's values -- are not checked (only creation / removal / renaming
is); (4) module code the import machinery runs inside fn may read files under sys.path entries.  The executor's
sandbox (geofunc_rt/sandbox.py) still confines writes; fn reaching bpy by (1) - (3) breaks the contract even when
no check fires.

Error semantics (spec 8.4): illegal dimensions / shapes / non-finite numbers / positions or lengths that overflow
float32 (Blender stores float32: origins, points, V, length) raise ValueError, so does a nearest() point farther than
2^63 from the surface (NEAREST_MAX_DIST: Blender's float32 search returns garbage there); a wrong value kind raises
TypeError; an
island violation raises IslandViolation (a RuntimeError).  None of these words takes a selector (no `empty_sel`
case).  Events go to the runtime recorder (op = the word): empty_mesh, vertex_groups_dropped.

bpy.data hygiene: a realisation (procfunc to_mesh_object) leaves two node groups per call (its 'wrapper' modifier group
and the uncached top group it instantiates; procfunc's CACHED node_function groups are reused by later compilations and
stay); the words remove both, and on a failed realisation the stand-in object too, so a program calling these words in
a loop does not accumulate datablocks (vertices / raycast / nearest leave bpy.data as they found it; with_vertices /
island add exactly their result object + mesh).

Lowering never inherits a Blender default (spec 5): every node input / property the raycast / nearest graphs use is set
in NODE_SPECS (exported as NODE_INPUTS); `node_tree_unset(tree)` lists any that is not (tests assert none).

Module level: stdlib + numpy (Blender's bundled Python); bpy / bmesh / procfunc / the gf runtime are
imported lazily.  Exports: IMPLEMENTATIONS, NODE_INPUTS, SEMANTICS.
"""
from __future__ import annotations

import contextlib
import dis
import math
import numbers
import os
import sys
import types as _types

import numpy as np
from .. import _names

VERSION = "gf_escape-2026-10-20d"
_ISLAND_CALLS = [0]                  # every gf.island call of this process (island_calls(); never reset)

# ------------------------------------------------------------------------------------------------ constants
FACT_ATTRS = ("gf_crv", "gf_cax", "gf_cax2", "gf_sg", "gf_sga", "gf_sgt")
RAY_LENGTH_DEFAULT = 100.0            # registry signature `length=100` (= the Raycast node's default, set explicitly)

# attribute I/O by data type: (foreach property, width, numpy buffer dtype); STRING is refused
_ATTR_IO = {
    "FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
    "BOOLEAN": ("value", 1, np.bool_), "FLOAT_VECTOR": ("vector", 3, np.float32), "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_COLOR": ("color", 4, np.float32), "BYTE_COLOR": ("color_srgb", 4, np.float32),
    "QUATERNION": ("value", 4, np.float32), "INT32_2D": ("value", 2, np.int32), "INT16_2D": ("value", 2, np.int32),
    "FLOAT4X4": ("value", 16, np.float32),
}

# every node of the two query graphs with EVERY input / property it has, set explicitly (spec 5: lowering never
# inherits Blender defaults).  "<link:...>" = linked; other values are set as given.  Probed in Blender 5.0.1
# (the tests assert node_tree_unset() == [])
NODE_SPECS = {
    "raycast": {
        "GeometryNodeObjectInfo": {"props": {"transform_space": "RELATIVE"},
                                   "inputs": {"Object": "<the realised x>", "As Instance": False}},
        "GeometryNodeInputPosition": {"props": {}, "inputs": {}},
        "GeometryNodeInputNamedAttribute": {"props": {"data_type": "FLOAT_VECTOR"}, "inputs": {"Name": "gfq_dir"}},
        "GeometryNodeRaycast": {"props": {"data_type": "FLOAT"},
                                "inputs": {"Target Geometry": "<link:ObjectInfo.Geometry>", "Attribute": 0.0,
                                           "Interpolation": "Interpolated",
                                           "Source Position": "<link:Position>",
                                           "Ray Direction": "<link:NamedAttribute gfq_dir = dirs>",
                                           "Ray Length": "<length>"}},
        "GeometryNodeStoreNamedAttribute": {"props": {"domain": "POINT", "data_type": "BOOLEAN | FLOAT_VECTOR"},
                                            "inputs": {"Geometry": "<link>", "Selection": True,
                                                       "Name": "gfq_hit | gfq_loc | gfq_nor",
                                                       "Value": "<link:Is Hit | Hit Position | Hit Normal>"}},
    },
}

# the non-node steps, every argument explicit
OP_SPECS = {
    "realise": {"procfunc to_mesh_object": "the executor's own result path: GN graph -> GeometryNodeRealizeInstances "
                "(Selection True, Realize All True, Depth 0: procfunc leaves them at Blender's defaults, which the "
                "tests pin to exactly these values) -> NODES modifier applied on a single-vertex object; "
                "procfunc warn_mode_empty_geonodes = 'throw' while realising (no silent one-vertex stand-in)",
                "pf_x object": "copy of its data, matrix_world applied (Mesh.transform), identity matrix"},
    "handback": {"edge_ops.handback": "procfunc object_info(object, as_instance=False, transform_space='RELATIVE')",
                 "like": None},
    "with_vertices": {"MeshVertices.foreach_set": {"attribute": "co", "dtype": "float32"},
                      "Mesh.update": {"calc_edges": False, "calc_edges_loose": False}},
    "island": {"BMesh.from_mesh": {"face_normals": True, "vertex_normals": True, "use_shape_key": False,
                                   "shape_key_index": 0},
               "BMElemSeq.ensure_lookup_table / index_update": "verts, edges, faces (before fn)",
               "BMesh.to_mesh": {"mesh": "<the copy's mesh>"},
               "canonical_rebuild": {"Mesh.update": {"calc_edges": "faces > 0", "calc_edges_loose": "edges > 0"},
                                     "edges": "given explicitly in canonical order (kept by calc_edges; checked)"},
               # the read flavour and the entry mesh parameter
               "read=True": {"BMesh.to_mesh (before / after fn)": "two scratch meshes compared (float32 positions, "
                             "edge vertices, corner vertices, face starts / sizes, every non-internal attribute): a "
                             "difference raises IslandViolation; no BMesh.to_mesh into the copy, no canonical_rebuild, "
                             "the copy is dropped", "return": "fn's value (plain data only)"},
               "fn(bm, me)": {"Mesh.copy": "of the realised entry mesh (the mesh bm was loaded from), made before "
                              "fn and REMOVED after it (bpy.data.meshes.remove): a reference fn keeps raises "
                              "ReferenceError; passed when fn requires exactly two positional parameters"}},
    "query": {"query object": "a new mesh of one vertex per query row (co = float32 origins / points), "
              "FLOAT_VECTOR POINT attribute gfq_dir (raycast), NODES modifier applied"},
}

NODE_INPUTS = {
    "vertices": {"realise": OP_SPECS["realise"], "MeshVertices.foreach_get": {"attribute": "co", "dtype": "float32"}},
    "with_vertices": {"realise": OP_SPECS["realise"], **OP_SPECS["with_vertices"], "handback": OP_SPECS["handback"]},
    "raycast": {**NODE_SPECS["raycast"], "realise": OP_SPECS["realise"], "query": OP_SPECS["query"]},
    "island": {"realise": OP_SPECS["realise"], **OP_SPECS["island"], "handback": OP_SPECS["handback"]},
}

SEMANTICS = {
    "vertices": "vertices(x) -> float64 ndarray (n, 3) holding x's float32 vertex positions (world frame) in the "
                "deterministic NATIVE order of x's lowering = the order a bpy mesh read of the realised value gives "
                "(GN evaluation order; an island value's canonical order); immediate.  A value with no mesh component "
                "(curve, point cloud, MC curve Spec, CAD piece list) raises TypeError; an empty mesh gives (0, 3)",
    "with_vertices": "with_vertices(x, V) -> Mesh: x with the same topology, element order and attributes and vertex "
                     "positions float32(V) (V: (n, 3) finite, n = vertices(x) rows, in vertices(x)'s order; "
                     "vertices(with_vertices(x, V)) == float32(V) exactly); the construct facts gf_crv / gf_cax / "
                     "gf_cax2 / gf_sg / gf_sga / gf_sgt are removed (no construction fact); wrong shape or non-finite "
                     "raise ValueError",
    "raycast": "raycast(x, origins, dirs, *, length=100) -> (hit, loc, normal): GN Raycast against x's surface "
               "(every face, both sides), immediate.  origins / dirs: (3,) or (n, 3), broadcast; dirs are normalised "
               "(a zero direction raises ValueError); length > 0 is the world-space ray length (Ray Length, set "
               "explicitly).  hit: bool (n,), loc / normal: float64 (n, 3) (the hit face's normal; zeros on a miss); "
               "a single ray (both 1-D) returns (bool, (3,), (3,)).  An empty mesh misses everything.  origins and "
               "length must be float32-representable (ValueError: Blender stores float32)",
    "island": "island(x, fn) -> Mesh: fn(bm) -> None runs on a bmesh COPY of x (x never changes; element order "
              "inside fn = x's native order, lookup tables ensured); the result's element order is CANONICAL "
              "(vertices by position, faces by their rotation-invariant corner key with each face's OWN corner "
              "order kept -- the corner start is geometry: it fixes how a non-planar face is triangulated --, "
              "edges by vertex pair; attributes carried) so it depends only on the geometry fn made; an identity "
              "fn gives x's surface exactly (same corner triangles); the construct facts are removed. fn may not "
              "use bpy, files or object names: static deny-list scan (imports, bpy / os / sys..., getattr / "
              "setattr / delattr, frame and globals dunders) + audit hook (no file write, read or listing but the "
              "import machinery's under sys.path) + datablock check (IslandViolation); fn must return None "
              "(TypeError). Not enforced: helpers defined in the program, dynamic attribute access by routes the "
              "scan does not name, edits of existing datablocks' state (scene settings, other meshes). it is "
              "removed after fn, writes reach nothing); island(x, fn, read=True) -> fn's return value: the READ "
              "flavour -- fn(bm) / fn(bm, me) reads topology / positions / layers of the bmesh copy (x's native "
              "order = vertices(x)'s, lookup tables ensured), x is unchanged and nothing exits (no result mesh, no "
              "canonical order); fn must leave the bmesh as it found it (positions, edges, faces, corners, every "
              "non-internal attribute compared before / after: IslandViolation, row note refuse:island(read_edit); "
              "selection / hide flags are not geometry and not compared) and must return plain data (None, "
              "numbers, strings, numpy arrays of non-object dtype, unwrapped mathutils values, and tuples / lists "
              "/ dicts / sets of these): a bmesh element / sequence / layer, a bpy struct or a wrapped mathutils "
              "value (they die with the bmesh) raises TypeError. Exit-order rule: indices a read island returns "
              "are x's native order, so data indexed by them applies to x itself (with_vertices(x, V)), never to "
              "an island(x,...) RESULT (whose exit order is canonical)",
}


class IslandViolation(RuntimeError):
    """gf.island's fn broke the escape contract (spec 5.11: no bpy, no files, no object names inside fn)"""


# ------------------------------------------------------------------------------------------------ helpers
def _event(op, kind, detail=None):
    try:
        from .. import runtime as RT
        RT.STATE.recorder.event(op, kind, detail)
    except Exception:  # noqa: BLE001  (no runtime: a bare test)
        pass


def _is_socket(x):
    try:
        from .._core.nodes.types import ProcNode
    except Exception:  # noqa: BLE001
        return False
    return isinstance(x, ProcNode)


def _is_obj(x):
    try:
        import bpy
        if isinstance(x, bpy.types.Object):
            return True
    except Exception:  # noqa: BLE001
        pass
    return hasattr(x, "_item")


def _kind_error(word, x):
    raise TypeError(f"gf.{word} needs a mesh value (Mesh / Group), got {type(x).__name__}")


@contextlib.contextmanager
def _keep_view():
    """the program's selection and active object are not the words' business: restored after (new objects the word
    keeps are left unselected)"""
    import bpy
    vl = bpy.context.view_layer
    act = vl.objects.active
    sel = {o.name for o in bpy.context.selected_objects}
    try:
        yield
    finally:
        try:
            for o in list(bpy.context.selected_objects):
                if o.name not in sel:
                    o.select_set(False)
            if vl.objects.active is not act:
                vl.objects.active = act if (act is None or act.name in bpy.data.objects) else None
        except Exception:  # noqa: BLE001  (an object removed meanwhile)
            pass


def _snapshot():
    """the bpy.data node groups / objects / meshes that exist now (pointers), for _cleanup_realise"""
    import bpy
    return ({g.as_pointer() for g in bpy.data.node_groups}, {o.as_pointer() for o in bpy.data.objects},
            {m.as_pointer() for m in bpy.data.meshes})


def _cleanup_realise(snap, ok):
    """remove what ONE procfunc realisation (to_mesh_object) left in bpy.data besides its result object: its 'wrapper'
    group (the NODES modifier's group: no user once the modifier is applied) and the top group the wrapper instantiates
    (built fresh for every call, never cached).  Groups procfunc CACHES -- a node_function helper's compiled group, a
    child of the top group -- are not touched (later compilations reuse them).  A failed realisation (ok False) also
    leaves its stand-in object with the unapplied modifier: removed first (with its mesh).  Only datablocks created
    after `snap` are candidates."""
    import bpy
    ng0, ob0, _me0 = snap
    if not ok:
        for o in [o for o in bpy.data.objects if o.as_pointer() not in ob0]:
            if any(m.type == "NODES" and m.node_group is not None and m.node_group.as_pointer() not in ng0
                   for m in o.modifiers):
                _drop(o)
    wrappers = [g for g in bpy.data.node_groups if g.as_pointer() not in ng0 and g.users == 0]
    for w in wrappers:
        kids = [n.node_tree for n in w.nodes if n.bl_idname == "GeometryNodeGroup" and n.node_tree is not None
                and n.node_tree.as_pointer() not in ng0]
        bpy.data.node_groups.remove(w)
        for k in kids:
            try:
                if k.users == 0:
                    bpy.data.node_groups.remove(k)
            except ReferenceError:                  # already removed (it was a wrapper itself)
                pass


def _to_mesh_object(x, throw=False):
    """procfunc to_mesh_object(x).item() with the realisation's bookkeeping removed (_cleanup_realise); throw: warn
    mode 'throw' (an empty result raises RuntimeError instead of procfunc's one-vertex stand-in)"""
    from .._core import context as pf_ctx
    from .._core.nodes.execute.execute import to_mesh_object
    snap = _snapshot()
    try:
        if throw:
            with pf_ctx.override_globals(warn_mode_empty_geonodes="throw"):
                ob = to_mesh_object(x).item()
        else:
            ob = to_mesh_object(x).item()
    except BaseException:
        _cleanup_realise(snap, False)
        raise
    _cleanup_realise(snap, True)
    return ob


def _no_mesh_kind(x):
    """for a GN value whose realisation has no mesh: 'curve' / 'points' when it has such components, else None
    (an empty mesh / empty geometry)"""
    from .._core.nodes import geo
    from .._core.nodes.util.bpy_node_info import NodeDataType
    r = geo.realize_instances(x, selection=True, realize_all=True, depth=0)
    g = geo.mesh_line(start_location=(0.0, 0.0, 0.0), offset=(0.0, 0.0, 0.0), count=1, count_mode="TOTAL")
    for nm, comp in (("gfc_curve", "CURVE"), ("gfc_points", "POINTCLOUD")):
        g = geo.store_named_attribute(g, name=nm, selection=True,
                                      value=geo.attribute_domain_size(r, component=comp).point_count,
                                      domain="POINT", data_type=NodeDataType("INT"))
    ob = _to_mesh_object(g)
    try:
        out = {}
        for nm in ("gfc_curve", "gfc_points"):
            a = ob.data.attributes.get(nm)
            out[nm] = int(a.data[0].value) if a is not None and len(a.data) else 0
    finally:
        _drop(ob)
    if out["gfc_curve"] > 0:
        return "curve"
    if out["gfc_points"] > 0:
        return "points"
    return None


def _new_object(tag, me=None):
    import bpy
    from .. import edge_ops
    me = me if me is not None else bpy.data.meshes.new(edge_ops._nm(tag + "m"))
    ob = bpy.data.objects.new(edge_ops._nm(tag), me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _drop(ob):
    import bpy
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def _mesh_object(x, word, tag="v"):
    """A fresh bpy MESH object (world frame, identity matrix) holding value x's mesh in x's native element order (see the
    module docstring).  Never mutates x.  Caller drops or hands it back."""
    import bpy
    from mathutils import Matrix
    from .. import edge_ops
    if x is None or isinstance(x, (bool, numbers.Number, str, list, tuple, dict, np.ndarray)) or callable(x) \
            and not _is_socket(x) and not _is_obj(x):
        _kind_error(word, x)
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        if _mc._spec_of(x) is not None:
            raise TypeError(f"gf.{word} needs a mesh value, got a curve (a MeshCoder Spec / dual curve value)")
    except ImportError:  # pragma: no cover
        pass
    if _is_obj(x):
        from .. import rt_base
        src = rt_base.item(x)
        if getattr(src, "type", "") != "MESH":
            raise TypeError(f"gf.{word} needs a mesh, got a {getattr(src, 'type', type(src).__name__)} object")
        if any(m.show_viewport for m in src.modifiers):
            raise TypeError(f"gf.{word}: the object has unapplied modifiers (not part of its mesh data); "
                            f"apply them first (gf.modify)")
        me = src.data.copy()
        ob = _new_object(tag, me)
        if src.matrix_world != Matrix.Identity(4):
            me.transform(src.matrix_world)
        if len(src.vertex_groups):
            _event(word, "vertex_groups_dropped", src.name)
        return ob
    if not _is_socket(x):
        _kind_error(word, x)
    try:
        ob = _to_mesh_object(x, throw=True)
    except RuntimeError as e:
        if "does not contain a mesh" not in str(e):
            raise
        kind = _no_mesh_kind(x)
        if kind is not None:
            raise TypeError(f"gf.{word} needs a mesh value; got a value with {kind} components only") from None
        _event(word, "empty_mesh")
        return _new_object(tag)
    ob.name = edge_ops._nm(tag)
    edge_ops._bake(ob)
    return ob


def _positions(me):
    n = len(me.vertices)
    a = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(n, 3)


def _clear_facts(me):
    for nm in FACT_ATTRS:
        a = me.attributes.get(nm)
        if a is not None:
            me.attributes.remove(a)


def _handback(ob):
    from .. import edge_ops
    ob.select_set(False)
    return edge_ops.handback(ob, like=None)


def _f32_ok(arr):
    """every value of the float64 array survives the float32 store Blender makes (no overflow to inf)"""
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.isfinite(np.asarray(arr, dtype=np.float64).astype(np.float32)).all())


def _f64(a, word, what, width=3, f32=True):
    """a finite float64 array of shape (width,) or (n, width); f32: its values must also be float32-representable
    (positions Blender stores as float32; a direction is normalised first and need not be)"""
    try:
        arr = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"gf.{word}: {what} must be numbers, shape (3,) or (n, 3)") from e
    if arr.ndim == 1 and arr.shape[0] == width:
        pass
    elif arr.ndim == 2 and arr.shape[1] == width:
        pass
    elif arr.ndim == 2 and arr.shape[0] == 0:
        arr = arr.reshape(0, width)
    else:
        raise ValueError(f"gf.{word}: {what} must have shape ({width},) or (n, {width}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"gf.{word}: {what} must be finite")
    if f32 and not _f32_ok(arr):
        raise ValueError(f"gf.{word}: {what} overflow float32 (|value| > {float(np.finfo(np.float32).max):.6g}: "
                         f"Blender stores float32)")
    return arr


# ------------------------------------------------------------------------------------------------ vertices / with_vertices
def vertices(x):
    """gf.vertices(x) -> ndarray (n, 3) float64 (exact float32 positions), x's native order (SEMANTICS)"""
    with _keep_view():
        ob = _mesh_object(x, "vertices", "v")
        try:
            return _positions(ob.data).astype(np.float64)
        finally:
            _drop(ob)


def with_vertices(x, V):
    """gf.with_vertices(x, V) -> Mesh: same topology / order / attributes, positions float32(V) (SEMANTICS)"""
    try:
        A = np.asarray(V, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError("gf.with_vertices: V must be an (n, 3) array of numbers") from e
    if A.ndim != 2 or A.shape[1] != 3:
        if A.size == 0 and A.ndim in (1, 2):
            A = A.reshape(0, 3)
        else:
            raise ValueError(f"gf.with_vertices: V must have shape (n, 3), got {A.shape}")
    if not np.isfinite(A).all():
        raise ValueError("gf.with_vertices: V must be finite")
    if not _f32_ok(A):
        raise ValueError("gf.with_vertices: V overflows float32 (Blender stores float32)")
    A32 = A.astype(np.float32)
    with _keep_view():
        ob = _mesh_object(x, "with_vertices", "w")
        try:
            me = ob.data
            if len(me.vertices) != A.shape[0]:
                raise ValueError(f"gf.with_vertices: V has {A.shape[0]} rows, the value has {len(me.vertices)} "
                                 f"vertices")
            me.vertices.foreach_set("co", np.ascontiguousarray(A32).ravel())
            me.update(calc_edges=False, calc_edges_loose=False)
            _clear_facts(me)
        except BaseException:
            _drop(ob)
            raise
        return _handback(ob)


# ------------------------------------------------------------------------------------------------ GN query graphs
class _Tree:
    """a GN tree built node by node, every input / property set or linked (spec 5); remembers what it set"""

    def __init__(self, name):
        import bpy
        self.t = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        self.t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.gi = self.t.nodes.new("NodeGroupInput")
        self.go = self.t.nodes.new("NodeGroupOutput")
        self.done = {}                      # node name -> set of input identifiers / property names set
        self.names = {}                     # node bl_idname -> set of input NAMES / property names set (NODE_SPECS)

    def _mark(self, n, ident, name):
        self.done.setdefault(n.name, set()).add(ident)
        self.names.setdefault(n.bl_idname, set()).add(name)

    def node(self, idname, props=None, inputs=None):
        n = self.t.nodes.new(idname)
        self.done.setdefault(n.name, set())
        self.names.setdefault(idname, set())
        for k, v in (props or {}).items():          # properties first: they change the sockets
            setattr(n, k, v)
            self._mark(n, "prop:" + k, "prop:" + k)
        for k, v in (inputs or {}).items():
            n.inputs[k].default_value = v
            self._mark(n, n.inputs[k].identifier, k)
        return n

    def link(self, out_socket, node, key):
        self.t.links.new(out_socket, node.inputs[key])
        self._mark(node, node.inputs[key].identifier, key)


def node_tree_unset(tree, done=None):
    """[(node bl_idname, input identifier | 'prop:<name>')] of every ENABLED input that is neither linked nor set and
    every node property that was not set (`done` from _Tree; without it only the unlinked inputs are listed)"""
    import bpy
    base = {p.identifier for p in bpy.types.GeometryNode.bl_rna.properties} | {"rna_type"}
    out = []
    for n in tree.nodes:
        if n.bl_idname in ("NodeGroupInput", "NodeGroupOutput"):
            continue
        s = (done or {}).get(n.name, set())
        for sock in n.inputs:
            if not sock.enabled or sock.is_linked or sock.identifier in s:
                continue
            out.append((n.bl_idname, sock.identifier))
        if done is not None:
            for p in n.bl_rna.properties:
                if p.identifier in base or p.is_readonly:
                    continue
                if "prop:" + p.identifier not in s:
                    out.append((n.bl_idname, "prop:" + p.identifier))
    return out


LAST_TREE = {}           # word -> {"unset": node_tree_unset(), "names": {node: set inputs}} of its last query graph


def spec_mismatch(word):
    """the differences between the last query graph of `word` and NODE_SPECS[word] (node types; inputs / properties
    set per node type): [] when the graph is exactly the documented lowering"""
    got = LAST_TREE.get(word, {}).get("names")
    if got is None:
        return ["no query graph ran"]
    want = {k: {"prop:" + p for p in v["props"]} | set(v["inputs"]) for k, v in NODE_SPECS[word].items()}
    out = [f"node {k}: {'missing' if k not in got else 'undocumented'}" for k in sorted(set(want) ^ set(got))]
    for k in sorted(set(want) & set(got)):
        if want[k] != got[k]:
            out.append(f"{k}: set {sorted(got[k])} != spec {sorted(want[k])}")
    return out


def _run_query(word, target, P, build, D=None, reads=()):
    """one GN query: a mesh of len(P) loose vertices at P (float32) [+ POINT attribute gfq_dir = D], the NODES modifier
    `build(tree, target)` applied, the named POINT attributes `reads` [(name, width, dtype)] read back"""
    import bpy
    me = bpy.data.meshes.new("gfq_m")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", np.ascontiguousarray(P, dtype=np.float32).ravel())
    if D is not None:
        a = me.attributes.new("gfq_dir", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.ascontiguousarray(D, dtype=np.float32).ravel())
    q = _new_object("q", me)
    T = _Tree("gfq_" + word)
    try:
        build(T, target)
        LAST_TREE[word] = {"unset": node_tree_unset(T.t, T.done), "names": {k: set(v) for k, v in T.names.items()}}
        m = q.modifiers.new("gfq", "NODES")
        m.node_group = T.t
        with bpy.context.temp_override(object=q, active_object=q, selected_objects=[q]):
            bpy.ops.object.modifier_apply(modifier=m.name)
        md = q.data
        n = len(md.vertices)
        if n != len(P):
            raise RuntimeError(f"gf.{word}: the query graph changed the query point count ({len(P)} -> {n})")
        out = {}
        for nm, w, dt in reads:
            buf = np.empty(n * w, dtype=dt)
            md.attributes[nm].data.foreach_get("vector" if w == 3 else "value", buf)
            out[nm] = buf.reshape(n, w) if w > 1 else buf
        return out
    finally:
        _drop(q)
        bpy.data.node_groups.remove(T.t)


def _object_info(T, target):
    sp = NODE_SPECS["raycast"]["GeometryNodeObjectInfo"]
    n = T.node("GeometryNodeObjectInfo", props=sp["props"], inputs={"As Instance": False})
    n.inputs["Object"].default_value = target
    T._mark(n, n.inputs["Object"].identifier, "Object")
    return n


def _store(T, geo_out, name, data_type, value_out):
    st = T.node("GeometryNodeStoreNamedAttribute", props={"domain": "POINT", "data_type": data_type},
                inputs={"Selection": True, "Name": name})
    T.link(geo_out, st, "Geometry")
    T.link(value_out, st, "Value")
    return st.outputs["Geometry"]


def _build_raycast(length):
    def build(T, target):
        oi = _object_info(T, target)
        pos = T.node("GeometryNodeInputPosition")
        na = T.node("GeometryNodeInputNamedAttribute", props={"data_type": "FLOAT_VECTOR"}, inputs={"Name": "gfq_dir"})
        rc = T.node("GeometryNodeRaycast", props={"data_type": "FLOAT"},
                    inputs={"Attribute": 0.0, "Interpolation": "Interpolated", "Ray Length": float(length)})
        T.link(oi.outputs["Geometry"], rc, "Target Geometry")
        T.link(pos.outputs["Position"], rc, "Source Position")
        T.link(na.outputs["Attribute"], rc, "Ray Direction")
        g = T.gi.outputs[0]
        g = _store(T, g, "gfq_hit", "BOOLEAN", rc.outputs["Is Hit"])
        g = _store(T, g, "gfq_loc", "FLOAT_VECTOR", rc.outputs["Hit Position"])
        g = _store(T, g, "gfq_nor", "FLOAT_VECTOR", rc.outputs["Hit Normal"])
        T.t.links.new(g, T.go.inputs[0])
    return build


# ------------------------------------------------------------------------------------------------ raycast / nearest
def raycast(x, origins, dirs, *, length=RAY_LENGTH_DEFAULT):
    """gf.raycast(x, origins, dirs, length=100) -> (hit, loc, normal) (SEMANTICS)"""
    if isinstance(length, bool) or not isinstance(length, numbers.Real) or not math.isfinite(float(length)) \
            or float(length) <= 0:
        raise ValueError(f"gf.raycast: length must be a finite number > 0, got {length!r}")
    if not _f32_ok(float(length)):
        raise ValueError(f"gf.raycast: length overflows float32 (Ray Length is a float32 socket), got {length!r}")
    O = _f64(origins, "raycast", "origins")
    Dd = _f64(dirs, "raycast", "dirs", f32=False)
    single = O.ndim == 1 and Dd.ndim == 1
    try:
        O2, D2 = np.broadcast_arrays(np.atleast_2d(O), np.atleast_2d(Dd))
    except ValueError as e:
        raise ValueError(f"gf.raycast: origins {O.shape} and dirs {Dd.shape} do not broadcast") from e
    scale = np.abs(D2).max(axis=1) if len(D2) else np.zeros(0)
    if (scale <= 0).any():
        raise ValueError("gf.raycast: every direction must be non-zero")
    D2 = D2 / scale[:, None]                        # scaled first: the norm of a huge / tiny direction cannot overflow
    D2 = D2 / np.linalg.norm(D2, axis=1)[:, None]
    n = O2.shape[0]
    with _keep_view():
        tgt = _mesh_object(x, "raycast", "t")
        try:
            if n == 0:
                hit, loc, nor = np.zeros(0, bool), np.zeros((0, 3)), np.zeros((0, 3))
            else:
                r = _run_query("raycast", tgt, O2, _build_raycast(float(length)), D=D2,
                               reads=(("gfq_hit", 1, np.bool_), ("gfq_loc", 3, np.float32),
                                      ("gfq_nor", 3, np.float32)))
                hit = r["gfq_hit"].astype(bool)
                loc = r["gfq_loc"].astype(np.float64)
                nor = r["gfq_nor"].astype(np.float64)
        finally:
            _drop(tgt)
    if single:
        return bool(hit[0]), loc[0], nor[0]
    return hit, loc, nor


# ------------------------------------------------------------------------------------------------ island: fn guard
_FORBIDDEN_NAMES = frozenset((
    "bpy", "gf", "pf", "procfunc", "pf_x", "pf_runtime", "pf_deps", "_IFG_OBJ", "_IFG_COL", "_mat",
    "os", "sys", "io", "shutil", "subprocess", "pathlib", "importlib", "builtins", "tempfile", "socket", "ctypes",
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint", "exit",
    "quit", "memoryview",
    # dynamic attribute access: getattr(g, '__glo' + 'bals__') reaches what the attribute list below refuses
    # -- refused outright, also with a literal name (island code writes the attribute directly)
    "getattr", "setattr", "delattr", "attrgetter", "methodcaller", "getattr_static"))
_FORBIDDEN_ATTRS = frozenset((
    "__globals__", "__builtins__", "__code__", "__closure__", "__subclasses__", "__dict__", "__import__",
    "__loader__", "__spec__", "__self__", "__func__", "__mro__", "__bases__", "__base__", "f_globals", "f_locals",
    "f_back", "f_builtins", "gi_frame", "cr_frame", "ag_frame", "tb_frame", "tb_next",
    # dynamic attribute access through methods / helpers of bound modules (object.__getattribute__(f, name),
    # operator.attrgetter(name), inspect.getattr_static, string.Formatter().get_field(...))
    "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "attrgetter", "methodcaller", "getattr_static",
    "get_field"))
_FORBIDDEN_MODULES = frozenset(("bpy", "os", "sys", "io", "shutil", "subprocess", "pathlib", "importlib", "builtins",
                                "tempfile", "socket", "ctypes", "procfunc"))
_NAME_OPS = frozenset(("LOAD_GLOBAL", "LOAD_NAME", "STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME"))
_ATTR_OPS = frozenset(("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR", "LOAD_SUPER_ATTR"))
_IMPORT_OPS = frozenset(("IMPORT_NAME", "IMPORT_FROM", "IMPORT_STAR"))


def _scan_code(code, where, out):
    for ins in dis.get_instructions(code):
        op, val = ins.opname, ins.argval
        if op in _IMPORT_OPS:
            out.append(f"{where}: import {val!r}")
        elif op in _NAME_OPS and val in _FORBIDDEN_NAMES:
            out.append(f"{where}: name {val!r}")
        elif op in _ATTR_OPS and val in _FORBIDDEN_ATTRS:
            out.append(f"{where}: attribute {val!r}")
    for c in code.co_consts:
        if isinstance(c, _types.CodeType):
            _scan_code(c, f"{where}.{c.co_name}", out)


# the pf layer inside geofunc (geofunc_rt/{cad,asm,mc,mc_bpylib}.py, the dispatch table, rt_base's
# item / wrap): refused as island values like the other forbidden modules
_GF_LAYER_MODULES = _names.LAYER_MODULES       # the six names, one list (_names)


def _bad_value(v):
    try:
        import bpy
        if isinstance(v, (bpy.types.bpy_struct, bpy.types.bpy_prop_collection)):
            return f"a bpy {type(v).__name__}"
    except Exception:  # noqa: BLE001
        pass
    if isinstance(v, _types.ModuleType):
        nm = getattr(v, "__name__", "")
        if nm.split(".")[0] in _FORBIDDEN_MODULES or nm in ("gf", _names.GF_NS) \
                or nm in _GF_LAYER_MODULES or type(v).__name__ == "GfNamespace":
            return f"the module {nm!r}"
    if hasattr(v, "_item"):
        return "a runtime object"
    return None


def check_island_fn(fn):
    """the static part of the island contract: [] when fn passes, else the violations (strings)"""
    if not isinstance(fn, _types.FunctionType):
        return [f"fn must be a Python function (def / lambda), got {type(fn).__name__}"]
    out = []
    _scan_code(fn.__code__, fn.__code__.co_name, out)
    cells = fn.__closure__ or ()
    for name, cell in zip(fn.__code__.co_freevars, cells):
        try:
            v = cell.cell_contents
        except ValueError:                      # an empty cell (assigned later)
            continue
        why = _bad_value(v)
        if why is not None:
            out.append(f"closure {name!r} holds {why}")
    for v in list(fn.__defaults__ or ()) + list((fn.__kwdefaults__ or {}).values()):
        why = _bad_value(v)
        if why is not None:
            out.append(f"a default value holds {why}")
    return out


_GUARD = {"active": 0, "installed": False, "hits": [], "roots": (), "stop": None}
_WRITE_FLAGS = (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
_BLOCK_PREFIXES = ("os.remove", "os.unlink", "os.rename", "os.replace", "os.mkdir", "os.makedirs", "os.rmdir",
                   "os.chmod", "os.chown", "os.chdir", "os.link", "os.symlink", "os.truncate", "os.utime",
                   "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill",
                   "os.killpg", "os.putenv", "os.unsetenv", "os.setxattr", "os.removexattr", "os.startfile",
                   "os.mkfifo", "os.mknod", "subprocess.", "shutil.", "tempfile.", "socket.", "ctypes.", "mmap.",
                   "sqlite3.", "webbrowser.", "urllib.", "ftplib.", "http.", "smtplib.", "telnetlib.", "poplib.",
                   "imaplib.", "nntplib.", "pty.", "fcntl.", "resource.setrlimit", "msvcrt.", "winreg.")
# the file-system mutations among them (the import system's bytecode cache: os.mkdir + an O_CREAT open + os.replace)
_FS_WRITE_PREFIXES = ("os.remove", "os.unlink", "os.rename", "os.replace", "os.mkdir", "os.makedirs", "os.rmdir",
                      "os.chmod", "os.chown", "os.link", "os.symlink", "os.truncate", "os.utime", "os.setxattr",
                      "os.removexattr", "os.mkfifo", "os.mknod")
# directory listings / file metadata reads: refused unless the import machinery makes them
_LIST_EVENTS = ("os.listdir", "os.scandir", "glob.glob", "os.listxattr", "os.getxattr", "os.listdrives",
                "os.listmounts", "os.listvolumes", "pathlib.Path.glob", "pathlib.Path.rglob")
# the modules whose frames may read module files / list sys.path directories inside fn's call: the import system
# (a lazy import fn triggers: its finders list sys.path directories, its loaders and the imported module's top-level
# code read files) and linecache (a warning raised inside fn reads its source line)
_READER_MODULES = frozenset(("importlib._bootstrap", "importlib._bootstrap_external", "_frozen_importlib",
                             "_frozen_importlib_external", "zipimport", "linecache"))
_READER_FILES = frozenset(("<frozen importlib._bootstrap>", "<frozen importlib._bootstrap_external>",
                           "<frozen zipimport>"))


def _sys_roots():
    """the real paths of the sys.path entries ('' = the current directory) at the start of an island call"""
    out = []
    for p in sys.path:
        try:
            out.append(os.path.realpath(p or os.getcwd()))
        except (OSError, TypeError, ValueError):
            continue
    return tuple(sorted(set(out)))


def _under_roots(path):
    try:
        p = os.path.realpath(os.fsdecode(path))
    except (OSError, TypeError, ValueError):
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in _GUARD["roots"])


def _by_reader():
    """True when a frame of the import system / linecache lies between this audit event and the island call that runs
    fn (frames outside fn's call -- e.g. a program executed during an import -- do not count)"""
    try:
        raise ZeroDivisionError
    except ZeroDivisionError as e:           # a frame without sys._getframe (that raises an audit event itself)
        f = e.__traceback__.tb_frame
    stop = _GUARD["stop"]
    while f is not None:
        if f.f_code is stop:
            return False
        if f.f_code.co_filename in _READER_FILES or f.f_globals.get("__name__") in _READER_MODULES:
            return True
        f = f.f_back
    return False


def _refuse_write(msg, hit):
    """a refused WRITE: IslandViolation from fn's own code; PermissionError (an OSError) when the import system (or
    a module it is executing) writes -- the import system tolerates it and simply skips its bytecode cache, so a lazy
    import inside fn still works and writes nothing"""
    _GUARD["hits"].append(hit)
    if _by_reader():
        raise PermissionError(msg)
    raise IslandViolation(msg)


def _audit(event, args):
    if not _GUARD["active"]:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        p = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
        writes = (mode is not None and any(c in str(mode) for c in "wax+")) or \
                 (mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writes:
            _refuse_write(f"gf.island: fn may not touch files (open {p!r} {mode!r})", f"open {p!r} {mode!r}")
        if not (p and _under_roots(p) and _by_reader()):
            _GUARD["hits"].append(f"open {p!r} {mode!r}")
            raise IslandViolation(f"gf.island: fn may not touch files (open {p!r} {mode!r})")
        return
    if event.startswith(_LIST_EVENTS):
        path = args[0] if args else None
        p = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else (os.getcwd() if path is None else "")
        if not (p and _under_roots(p) and _by_reader()):
            _GUARD["hits"].append(f"{event} {p!r}")
            raise IslandViolation(f"gf.island: fn may not list files ({event} {p!r})")
        return
    if event.startswith(_FS_WRITE_PREFIXES):
        _refuse_write(f"gf.island: fn may not touch files / processes ({event})", event)
    if event.startswith(_BLOCK_PREFIXES):
        _GUARD["hits"].append(event)
        raise IslandViolation(f"gf.island: fn may not touch files / processes ({event})")


def _install_guard():
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True


_DATA_KINDS = ("objects", "meshes", "curves", "collections", "node_groups", "materials", "textures", "images", "lights",
               "cameras", "worlds", "scenes", "texts", "fonts", "pointclouds", "volumes", "grease_pencils", "lattices",
               "metaballs", "armatures", "actions", "particles", "libraries", "hair_curves", "speakers",
               "lightprobes", "shape_keys")


def _datablocks():
    import bpy
    out = {}
    for k in _DATA_KINDS:
        c = getattr(bpy.data, k, None)
        if c is None:
            continue
        try:
            out[k] = tuple(sorted(d.name for d in c))
        except Exception:  # noqa: BLE001
            continue
    return out


# ------------------------------------------------------------------------------------------------ island: canonical exit
def _attr_read(a):
    prop, w, dt = _ATTR_IO[a.data_type]
    n = len(a.data)
    buf = np.empty(n * w, dtype=dt)
    if n:
        a.data.foreach_get(prop, buf)
    return buf.reshape(n, w)


def _attr_write(a, arr):
    prop, _w, dt = _ATTR_IO[a.data_type]
    if len(arr):
        a.data.foreach_set(prop, np.ascontiguousarray(arr, dtype=dt).ravel())


def _get(seq, prop, n, w, dt):
    buf = np.empty(n * w, dtype=dt)
    if n:
        seq.foreach_get(prop, buf)
    return buf.reshape(n, w) if w > 1 else buf


def canonical_order(co, E, ls, lt, cv):
    """the canonical permutations of one mesh (numpy in, numpy out; no bpy):
    returns (vorder, forder, corner_map, eorder, newE, new_cv, new_ls), where new index i of a domain holds old
    element <domain>order[i].  Vertices by position (ties: sorted neighbour positions, then the given order); faces by
    the rotation-invariant key (the cycle in new vertex indices rotated to its lowest vertex; ties: the face's own
    cycle, then the given order) and each face KEEPS its own corner order (corner start + winding: geometry), so
    corner_map is the identity inside every face; edges by (low, high) new vertex pair."""
    nv = len(co)
    vorder = np.lexsort((co[:, 2], co[:, 1], co[:, 0])) if nv else np.zeros(0, np.int64)
    if nv > 1:
        s = co[vorder]
        same = np.all(s[1:] == s[:-1], axis=1)
        if same.any():                                      # coincident vertices: neighbour positions break ties
            nbr = [[] for _ in range(nv)]
            for a, b in E.tolist():
                nbr[a].append(b)
                nbr[b].append(a)
            sig = {}
            i = 0
            vlist = vorder.tolist()
            while i < nv:
                j = i
                while j + 1 < nv and same[j]:
                    j += 1
                if j > i:
                    grp = vlist[i:j + 1]
                    for v in grp:
                        sig[v] = tuple(sorted(tuple(float(c) for c in co[u]) for u in nbr[v]))
                    grp.sort(key=lambda v: (len(sig[v]), sig[v]))        # stable: remaining ties keep bmesh order
                    vlist[i:j + 1] = grp
                i = j + 1
            vorder = np.asarray(vlist, dtype=np.int64)
    new_of_old = np.empty(nv, dtype=np.int64)
    new_of_old[vorder] = np.arange(nv)
    nf = len(ls)
    keys, own = [], []
    cvn = new_of_old[cv] if len(cv) else np.zeros(0, np.int64)
    for f in range(nf):
        ids = cvn[ls[f]:ls[f] + lt[f]].tolist()
        k = ids.index(min(ids)) if ids else 0
        keys.append(tuple(ids[k:] + ids[:k]))
        own.append(tuple(ids))
    forder = sorted(range(nf), key=lambda f: (keys[f], own[f]))
    corner_map, new_ls, new_cv = [], [], []
    for f in forder:
        t, s0 = int(lt[f]), int(ls[f])
        new_ls.append(len(corner_map))
        corner_map.extend(range(s0, s0 + t))
        new_cv.extend(own[f])
    if len(E):
        En = np.sort(new_of_old[E], axis=1)
        ek = En[:, 0] * max(nv, 1) + En[:, 1]
        eorder = np.argsort(ek, kind="stable")
        newE = En[eorder]
    else:
        eorder, newE = np.zeros(0, np.int64), np.zeros((0, 2), np.int64)
    return (vorder, np.asarray(forder, np.int64), np.asarray(corner_map, np.int64), eorder, newE,
            np.asarray(new_cv, np.int64), np.asarray(new_ls, np.int64))


def canonical_rebuild(ob, word="island"):
    """replace ob's mesh by the same mesh in canonical element order (module docstring; each face keeps its own corner
    order), every non-internal attribute permuted along; construct facts dropped"""
    import bpy
    me = ob.data
    nv, ne, nf, nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    co = _get(me.vertices, "co", nv, 3, np.float32)
    if not np.isfinite(co).all():
        raise ValueError(f"gf.{word}: fn left non-finite vertex positions")
    E = _get(me.edges, "vertices", ne, 2, np.int32).astype(np.int64)
    ls = _get(me.polygons, "loop_start", nf, 1, np.int32).astype(np.int64)
    lt = _get(me.polygons, "loop_total", nf, 1, np.int32).astype(np.int64)
    cv = _get(me.loops, "vertex_index", nl, 1, np.int32).astype(np.int64)
    vorder, forder, cmap, eorder, newE, new_cv, new_ls = canonical_order(co, E, ls, lt, cv)
    attrs = []
    for a in me.attributes:
        if a.name.startswith(".") or a.name == "position" or a.name in FACT_ATTRS:
            continue
        if a.data_type not in _ATTR_IO:
            raise ValueError(f"gf.{word}: attribute {a.name!r} of type {a.data_type} cannot be carried "
                             f"(refused rather than dropped)")
        attrs.append((a.name, a.domain, a.data_type, _attr_read(a)))
    nm = bpy.data.meshes.new(me.name + "~")
    nm.vertices.add(nv)
    if nv:
        nm.vertices.foreach_set("co", np.ascontiguousarray(co[vorder]).ravel())
    nm.edges.add(ne)
    if ne:
        nm.edges.foreach_set("vertices", np.ascontiguousarray(newE, dtype=np.int32).ravel())
    nm.loops.add(nl)
    if nl:
        nm.loops.foreach_set("vertex_index", np.ascontiguousarray(new_cv, dtype=np.int32))
    nm.polygons.add(nf)
    if nf:
        nm.polygons.foreach_set("loop_start", np.ascontiguousarray(new_ls, dtype=np.int32))
    if nf or ne:
        nm.update(calc_edges=nf > 0, calc_edges_loose=ne > 0)
    if len(nm.edges) != ne or (ne and not np.array_equal(
            _get(nm.edges, "vertices", ne, 2, np.int32).astype(np.int64), newE)):
        bpy.data.meshes.remove(nm)
        raise RuntimeError(f"gf.{word}: canonical rebuild changed the edge list (Blender's calc_edges)")
    perm = {"POINT": vorder, "EDGE": eorder, "FACE": forder, "CORNER": cmap}
    for name, dom, dt, arr in attrs:
        b = nm.attributes.get(name)
        if b is not None and (b.domain != dom or b.data_type != dt):
            nm.attributes.remove(b)
            b = None
        if b is None:
            b = nm.attributes.new(name, dt, dom)
        _attr_write(b, arr[perm[dom]] if len(arr) else arr)
    for m in me.materials:
        nm.materials.append(m)
    old = me.name
    ob.data = nm
    if me.users == 0:
        bpy.data.meshes.remove(me)
    nm.name = old
    return ob


def island_calls():
    """how many gf.island calls this process made (counted at entry, before any check)."""
    return _ISLAND_CALLS[0]


_REASON_KINDS = {
    "object_maker": "an object maker (gf_spell._OBJECT_MAKERS: to_mesh_object ...) anywhere in the text",
    "legacy_root": "a gf.x.* / gf.ops.* use (gf_spell._LEGACY_ROOTS; gf.x.sink exempt) anywhere in the text",
    "bpy": "a bpy name anywhere in the text (the island fn included: escape.check_island_fn refuses it there too)",
    "bmesh_outside": "bmesh outside the island fns the entry rule exempts (a helper the fn calls, a fn name bound "
                     "more than once or also used elsewhere, bmesh in geometry())",
}


def entry_call_reasons(text):
    """WHY a gf text's implicit entry is 'call' -- the executors' decision
    geofunc_rt/exec_reset.entry_mode (gf_spell.entry_mode + the island-fn exemption), split into its triggers:
    [(kind, detail, line)], kind one of _REASON_KINDS.  [] when the entry is not 'call' or the text does not parse.
    `bmesh_outside` is decided by exec_reset.entry_mode itself on the text with every other trigger renamed away (so
    it is that rule's verdict, not a re-implementation); its `detail` lists the bmesh lines outside lambdas / defs in
    an island fn position.  stdlib only (gf_lint's G2 island_entry and gf_ns._run_entry's refusal message use it)."""
    import ast
    from .. import exec_reset, gf_spell
    try:
        if exec_reset.entry_mode(text) != "call":
            return []
        tree = ast.parse(text)
    except (SyntaxError, ValueError, TypeError):
        return []
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[id(c)] = n
    out, renames = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in gf_spell._OBJECT_MAKERS:
            out.append(("object_maker", n.attr, n.lineno))
            renames.append((n, "attr", "_gf_reason_om"))
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "gf" \
                and n.attr in gf_spell._LEGACY_ROOTS:
            up = parents.get(id(n))
            if n.attr == "x" and isinstance(up, ast.Attribute) and up.attr in gf_spell._NON_IMPERATIVE_X:
                continue
            out.append(("legacy_root", f"gf.{n.attr}" + (f".{up.attr}" if isinstance(up, ast.Attribute) else ""),
                        n.lineno))
            renames.append((n, "attr", "_gf_reason_lr"))
        elif isinstance(n, ast.Name) and n.id == "bpy":
            out.append(("bpy", "bpy", n.lineno))
            renames.append((n, "id", "_gf_reason_bpy"))
    for n, field, new in renames:
        setattr(n, field, new)
    try:
        rest = exec_reset.entry_mode(ast.unparse(tree))
    except (SyntaxError, ValueError, TypeError):
        rest = "call"
    if rest == "call":
        tree0 = ast.parse(text)
        exempt = set()
        names = set()
        for n in ast.walk(tree0):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "island" \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "gf":
                cand = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == "fn"), None)
                if isinstance(cand, ast.Lambda):
                    exempt.update(id(m) for m in ast.walk(cand))
                elif isinstance(cand, ast.Name):
                    names.add(cand.id)
        for n in ast.walk(tree0):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
                exempt.update(id(m) for m in ast.walk(n))
        lines = sorted({n.lineno for n in ast.walk(tree0) if isinstance(n, ast.Name) and n.id == "bmesh"
                        and id(n) not in exempt})
        out.append(("bmesh_outside", ("bmesh at line " + ", ".join(map(str, lines[:6]))) if lines else
                    "an island fn name bound more than once or also used elsewhere", lines[0] if lines else 0))
    return sorted(set(out), key=lambda r: (r[2], r[0], r[1]))


def entry_call_reason_text(text, limit=4):
    """one line naming entry_call_reasons(text) for a refusal message ('unknown' when the text is not available)"""
    if not text:
        return "entry reason unknown (no source text)"
    rs = entry_call_reasons(text)
    if not rs:
        return "entry reason unknown"
    return "; ".join(f"{k}: {d}" + (f" at line {ln}" if ln and k != "bmesh_outside" else "")
                     for k, d, ln in rs[:limit]) + (" ..." if len(rs) > limit else "")


def _fn_takes_me(fn):
    """True when fn REQUIRES exactly two positional parameters -- fn(bm, me) gets the entry mesh; any
    other fn is called fn(bm) exactly as before (a fn with one required parameter and optional ones included)"""
    import inspect
    try:
        ps = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    req = [p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    return len(req) == 2


_READ_PLAIN = (type(None), bool, int, float, complex, str, bytes)
_READ_DEPTH = 32


def _read_value_error(v, depth=0, seen=None):
    """None when v is plain data a read island may return (module SEMANTICS), else the offending type's description"""
    if isinstance(v, _READ_PLAIN) or isinstance(v, np.generic):
        return None
    if depth > _READ_DEPTH:
        return f"a value nested deeper than {_READ_DEPTH} levels"
    if isinstance(v, np.ndarray):
        return "a numpy array of object dtype" if v.dtype.kind == "O" else None
    mod = type(v).__module__ or ""
    try:
        import mathutils
        mu = (mathutils.Vector, mathutils.Matrix, mathutils.Euler, mathutils.Quaternion, mathutils.Color)
    except ImportError:  # pragma: no cover  (no Blender)
        mu = ()
    if mu and isinstance(v, mu):            # (mathutils types report __module__ 'builtins')
        if getattr(v, "is_wrapped", False) or getattr(v, "owner", None) is not None:
            return f"a wrapped mathutils.{type(v).__name__} (it reads the bmesh; return .copy() or a tuple)"
        return None
    if isinstance(v, (list, tuple, set, frozenset, dict)):
        seen = set() if seen is None else seen
        if id(v) in seen:
            return "a self-referencing container"
        seen.add(id(v))
        items = list(v.items()) if isinstance(v, dict) else v
        for it in items:
            for e in (it if isinstance(v, dict) else (it,)):
                why = _read_value_error(e, depth + 1, seen)
                if why is not None:
                    return why
        seen.discard(id(v))
        return None
    try:
        import bmesh
        bmt = tuple(t for t in vars(bmesh.types).values() if isinstance(t, type))
    except ImportError:  # pragma: no cover
        bmt = ()
    if (bmt and isinstance(v, bmt)) or mod == "bmesh.types" or mod.startswith("bmesh"):
        return f"a bmesh {type(v).__name__} (it dies with the island's bmesh)"
    try:
        import bpy
        if isinstance(v, (bpy.types.bpy_struct, bpy.types.bpy_prop_collection)):
            return f"a bpy {type(v).__name__}"
    except Exception:  # noqa: BLE001
        pass
    return f"a {mod + '.' if mod and mod != 'builtins' else ''}{type(v).__name__}"


def _mesh_state(me):
    """the read flavour's before / after record of a scratch mesh: counts, float32 position bits, edge / corner
    vertices, face starts / sizes, every non-internal attribute (name, domain, type, values)"""
    nv, ne, nf, nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    out = [("counts", (nv, ne, nf, nl)),
           ("co", _get(me.vertices, "co", nv, 3, np.float32).tobytes()),
           ("edges", _get(me.edges, "vertices", ne, 2, np.int32).tobytes()),
           ("corners", _get(me.loops, "vertex_index", nl, 1, np.int32).tobytes()),
           ("face_start", _get(me.polygons, "loop_start", nf, 1, np.int32).tobytes()),
           ("face_size", _get(me.polygons, "loop_total", nf, 1, np.int32).tobytes())]
    for a in sorted(me.attributes, key=lambda a: a.name):
        if a.name.startswith(".") or a.name == "position":
            continue
        val = _attr_read(a).tobytes() if a.data_type in _ATTR_IO else None
        out.append((f"attr:{a.name}", (a.domain, a.data_type, val)))
    return out


def island(x, fn, *, read=False):
    """gf.island(x, fn) -> Mesh: fn(bm) -> None on a bmesh copy of x; canonical exit.  fn(bm, me) also gets the
    entry mesh copy; read=True -> fn's value, x unchanged, no exit (SEMANTICS).  The runtime serves this function under
    its one profile, gf-1"""
    return _island(x, fn, read, False)


def _island(x, fn, read, frozen):
    """the body of island (frozen is always False the island_ that passed True is gone)"""
    import bmesh
    import bpy
    _ISLAND_CALLS[0] += 1
    if not isinstance(read, bool):
        raise TypeError(f"gf.island: read= takes True or False, got {read!r}")
    read = bool(read)
    bad = check_island_fn(fn)
    if bad:
        if bad[0].startswith("fn must be"):
            raise TypeError("gf.island: " + bad[0])
        raise IslandViolation("gf.island: fn may not use bpy / files / object names / imports: " + "; ".join(bad))
    takes_me = _fn_takes_me(fn)
    with _keep_view():
        ob = _mesh_object(x, "island", "i")
        bm = None
        scratch = []                      # meshes this call made besides ob's (removed on every path)
        try:
            bm = bmesh.new()
            bm.from_mesh(ob.data, face_normals=True, vertex_normals=True, use_shape_key=False, shape_key_index=0)
            for seq in (bm.verts, bm.edges, bm.faces):
                seq.ensure_lookup_table()
                seq.index_update()
            names = (ob.name, ob.data.name)
            me = None
            if takes_me:
                me = ob.data.copy()
                scratch.append(me)
            ref = None
            if read:
                ref = bpy.data.meshes.new(ob.data.name + "~r0")
                scratch.append(ref)
                bm.to_mesh(ref)
            _install_guard()
            _GUARD["roots"] = _sys_roots()
            _GUARD["stop"] = _island.__code__
            before = _datablocks()
            _GUARD["active"] += 1
            try:
                ret = fn(bm, me) if takes_me else fn(bm)
            finally:
                _GUARD["active"] -= 1
            after = _datablocks()
            if after != before:
                diff = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
                raise IslandViolation(f"gf.island: fn created / removed / renamed bpy datablocks ({', '.join(diff)})")
            if (ob.name, ob.data.name) != names:
                raise IslandViolation("gf.island: fn renamed the island object")
            if read:
                if not bm.is_valid:
                    raise IslandViolation("gf.island: fn freed the bmesh")
                why = _read_value_error(ret)
                if why is not None:
                    raise TypeError(f"gf.island(read=True): fn returned {why}; return plain data (numbers, strings, "
                                    "numpy arrays, unwrapped mathutils values, tuples / lists / dicts of them)")
                chk = bpy.data.meshes.new(ob.data.name + "~r1")
                scratch.append(chk)
                bm.to_mesh(chk)
                a, b = _mesh_state(ref), _mesh_state(chk)
                if a != b:
                    da, db = dict(a), dict(b)
                    diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
                    raise IslandViolation("gf.island(read=True): fn changed the bmesh (" + ", ".join(diff[:6]) +
                                          "); an island that edits is gf.island(x, fn) -- refused "
                                          "(refuse:island(read_edit))")
                bm.free()
                bm = None
                return ret
            if ret is not None:
                raise TypeError(f"gf.island: fn(bm) must return None, got {type(ret).__name__} (a fn that returns "
                                "data is the read flavour: gf.island(x, fn, read=True))")
            if not bm.is_valid:
                raise IslandViolation("gf.island: fn freed the bmesh")
            bm.to_mesh(ob.data)
            bm.free()
            bm = None
            canonical_rebuild(ob, "island")
        except BaseException:
            if bm is not None and bm.is_valid:
                bm.free()
            _drop(ob)
            raise
        finally:
            for m in scratch:
                try:
                    bpy.data.meshes.remove(m)
                except ReferenceError:            # already gone
                    pass
            if read and bm is None:
                try:
                    if ob.name in bpy.data.objects:
                        _drop(ob)
                except ReferenceError:
                    pass
        return _handback(ob)


# ------------------------------------------------------------------------------------------------ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.escape.{word}_v1"
    return fn


IMPLEMENTATIONS = {w: {"v1": _label(f, w)} for w, f in (("vertices", vertices), ("with_vertices", with_vertices),
                                                         ("raycast", raycast),
                                                         ("island", island))}
