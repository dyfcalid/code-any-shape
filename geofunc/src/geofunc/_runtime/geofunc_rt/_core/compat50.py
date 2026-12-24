"""geofunc core: Blender 5.0 execution facts folded into the core.
"""
from __future__ import annotations

import bpy
import re as _re
import sys as _sys
import keyword as _keyword

_STATE = {"installed": False}

# Blender 5.2 (geofunc 1.1.0's opt-in runtime: Blender 5.2.6 as the bpy module, profile gf-1-bpy52).  Every adaptation
# to 5.2 below is taken only when it is set; on Blender 5.0.1 (the default runtime, profile gf-1) the code that runs is
# geofunc 1.0.2's
LATER_BLENDER = tuple(bpy.app.version[:2]) >= (5, 2)


def _pascal_to_snake(name: str) -> str:
    """procfunc.codegen.identifiers.pascal_to_snake (copied: the codegen package is not part of the core)"""
    s = _re.sub(r"[./\-\s]+", "_", name or "")
    s = _re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = _re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return "_".join(part.lower() for part in s.split("_") if part)


def _bpy_name_to_pythonid(name: str) -> str:
    """procfunc.codegen.identifiers.bpy_name_to_pythonid (copied)"""
    # remove .00X
    # name = _re.sub(r"\.\d+$", "", name)

    # blender often pascal
    name = _pascal_to_snake(name)

    # must come after pascal_to_snake or else can jam noncaps together?
    name = name.replace(".", "_")
    name = name.replace(" ", "_")
    name = name.replace(",", "_")
    name = name.replace("=", "")

    name = name.lower()

    # drop anything that isn't valid in a python identifier (e.g. parentheses
    # in socket names like "Joint ID (do not set)")
    name = _re.sub(r"[^0-9a-z_]", "_", name)

    name = _re.sub(r"_+", "_", name).strip("_")

    # move number terms to end
    parts = name.split("_")
    for i in range(len(parts)):
        if parts[0][0].isdigit():
            parts = parts[1:] + [parts[0]]

    name = "_".join(parts)

    if _keyword.iskeyword(name):
        name = name + "_"

    return name


def _pyid(name: str) -> str:
    """procfunc's name->python id, tolerant of the empty/odd socket names
    Blender 5.0 exposes on some nodes (its version raises IndexError)."""
    try:
        return _bpy_name_to_pythonid(name)
    except Exception:  # noqa: BLE001
        return ""


def install_subgraph_counter() -> bool:
    """E7 deleted: count the node-group calls procfunc's own `_subgraph_call_procnode` makes for a function with no
    return annotation (the calls the deleted shim used to take over) -- one frame, like the shim it replaces; the
    result is procfunc's"""
    import inspect
    from .nodes.util import node_function as _nf
    if getattr(_nf, "_gf_subgraph_counter", False):
        return True
    orig = _nf._subgraph_call_procnode

    def counted(func, subgraph, *args, **kwargs):
        try:
            if inspect.signature(func).return_annotation is inspect.Signature.empty:
                _EXEC_STATE["subgraph_unannotated"] = _EXEC_STATE.get("subgraph_unannotated", 0) + 1
        except (TypeError, ValueError):
            pass
        return orig(func, subgraph, *args, **kwargs)
    _nf._subgraph_call_procnode = counted
    _nf._gf_subgraph_counter = True
    return True

_ENUM_MSG = _re.compile(r"not found in \\(([^)]*)\\)")

_SYNONYMS = (("minimum", "min"), ("maximum", "max"))

_REMOVED_SOCKETS = {("GeometryNodeTriangulate", "minvertices")}
if LATER_BLENDER:
    # Compare's Epsilon of an INT comparison: Blender 5.2 builds only the sockets of the data type (5.0's was there,
    # disabled and unread); its plain value is absorbed like Triangulate's min_vertices
    _REMOVED_SOCKETS.add(("FunctionNodeCompare", "epsilon"))

_EXEC_STATE = {"installed": False, "redirected": 0, "unmapped": 0}


def _norm(s) -> str:
    """Name normalization for socket matching: case/punctuation-free, with
    the long/short spellings 5.0 introduced folded together (Triangulate's
    `min_vertices` became the socket "Minimum Vertices")."""
    t = "".join(c for c in str(s).lower() if c.isalnum())
    for long, short in _SYNONYMS:
        t = t.replace(long, short)
    return t


def _menu_candidates(v: str) -> list:
    """Spellings to try for a 4.2 enum id on a 5.0 menu socket.

    Blender validates the write, so trying candidates is both simpler and
    more version-proof than enumerating members (5.0 menu sockets expose
    neither `enum_items` nor an iterable `items`).  'COMPONENTS' ->
    'Components'; 'N_GONS'/'NGONS' -> 'N Gons'/'Ngons'; the accepted set is
    also recovered from Blender's own TypeError as a last resort.
    """
    v = str(v)
    words = v.replace("_", " ").split()
    return [v, v.title(), v.capitalize(),
            " ".join(w.capitalize() for w in words),
            "-".join(w.capitalize() for w in words),
            v.lower()]


def _set_menu_socket(sock, v) -> tuple[bool, bool]:
    """(assigned, exact) — write `v` to a menu socket, trying candidate
    spellings, then the members Blender names in its own error."""
    last = None
    for cand in dict.fromkeys(_menu_candidates(v)):
        try:
            sock.default_value = cand
            return True, cand == v
        except TypeError as exc:
            last = exc
        except Exception as exc:  # noqa: BLE001
            last = exc
    if last is not None:
        m = _ENUM_MSG.search(str(last))
        if m:
            members = [p.strip().strip("'\"") for p in m.group(1).split(",")
                       if p.strip()]
            hit = next((c for c in members if _norm(c) == _norm(v)), None)
            if hit is not None:
                try:
                    sock.default_value = hit
                    return True, False
                except Exception:  # noqa: BLE001
                    pass
        print(f"PF_SHIM_MENU_FAIL {v!r}: {str(last)[:160]}")
    return False, False


def install_default_broadcast() -> dict:
    """Scalar -> vector/colour default coercion, needed by both the transpile and the EXECUTE paths (`install_exec` is what the replay entry point calls)."""
    if _STATE.get("default_broadcast"):
        return _STATE
    try:
        from .nodes.execute import util as _exu
        _orig_assign = _exu.assign_default_value

        def assign_shim(target_socket, input_val, data_type=None):
            try:
                return _orig_assign(target_socket, input_val, data_type)
            except TypeError as exc:
                # the socket wants a colour / vector and got a scalar: the
                # dtype lookup is not worth replicating, the retry is exact
                scalar = isinstance(input_val, (int, float)) and not isinstance(input_val, bool)
                seq = hasattr(input_val, "__len__") and len(input_val) > 0
                if scalar:
                    # a colour / vector socket handed a scalar
                    for n in (4, 3):
                        try:
                            _orig_assign(target_socket, (float(input_val),) * n, data_type)
                            _STATE["broadcast_default"] = _STATE.get("broadcast_default", 0) + 1
                            return None
                        except Exception:  # noqa: BLE001,S110
                            pass
                elif seq:
                    try:
                        _orig_assign(target_socket, input_val[0], data_type)
                        _STATE["narrow_default"] = _STATE.get("narrow_default", 0) + 1
                        return None
                    except Exception:  # noqa: BLE001,S110
                        pass
                raise

        _exu.assign_default_value = assign_shim
        # relative imports; a module that fails to import is an error (assign_shim_error)
        from .nodes.execute import construct_standard as _m_cs, construct_nodes as _m_cn, execute as _m_ex
        from .nodes.util import node_function as _m_nf
        for _mod in (_m_cs, _m_cn, _m_ex, _m_nf):
            if getattr(_mod, "assign_default_value", None) is _orig_assign:
                _mod.assign_default_value = assign_shim
        for _mod in list(_sys.modules.values()):
            if getattr(_mod, "assign_default_value", None) is _orig_assign:
                _mod.assign_default_value = assign_shim
    except Exception as _e:  # noqa: BLE001
        _STATE["assign_shim_error"] = repr(_e)[:120]
    _STATE["default_broadcast"] = True
    return _STATE


def install_float_curve_handles() -> dict:
    """`pf.nodes.math.float_curve(..., handle_type='VECTOR')`: procfunc builds the curve and refuses every handle type but AUTO (NotImplementedError)."""
    from .nodes.execute import construct_special_cases as _sc
    if getattr(_sc.special_case_float_curve, "_pf_compat_handles", False):
        return {"float_curve_handles": True}
    orig = _sc.special_case_float_curve

    def float_curve(bl_node, attrs, **kw):
        handle = attrs.pop("handle_type", "AUTO")
        orig(bl_node, attrs, **kw)
        if isinstance(handle, (list, tuple)):          # one handle type per point
            for pt, h in zip(bl_node.mapping.curves[0].points, handle):
                pt.handle_type = h
            bl_node.mapping.update()
        elif handle != "AUTO":
            for pt in bl_node.mapping.curves[0].points:
                pt.handle_type = handle
            bl_node.mapping.update()
    float_curve._pf_compat_handles = True
    _sc.special_case_float_curve = float_curve
    for k, v in list(_sc.NODE_SPECIAL_CASES.items()):
        if v is orig:
            _sc.NODE_SPECIAL_CASES[k] = float_curve
    return {"float_curve_handles": True}


def install_primary_output_shim() -> dict:
    """Pick the 4.2-era output when Blender 5.0 added a second one.

    `_get_primary_output_socket` refuses a node with >1 enabled output,
    but 5.0 grew extra outputs on nodes that had exactly one in 4.2 --
    GeometryNodeInputNormal now exposes `Normal` AND `True Normal`.  The
    pf call convention names the ORIGINAL socket, which is always the
    first, so falling back to `enabled[0]` restores 4.2 semantics instead
    of failing the whole graph.  Only reached when procfunc would raise."""
    from .nodes.execute import construct_standard as _cs

    if _EXEC_STATE.get("primary_output_installed"):
        return _EXEC_STATE
    orig = _cs._get_primary_output_socket

    def shim(node_spec, bpy_node):
        try:
            return orig(node_spec, bpy_node)
        except ValueError as exc:
            if "single anonymous output" not in str(exc):
                raise
            enabled = list(_cs.get_active_sockets(bpy_node.outputs))
            if not enabled:
                raise
            _EXEC_STATE["primary_output_fallback"] = \
                _EXEC_STATE.get("primary_output_fallback", 0) + 1
            return enabled[0]

    _cs._get_primary_output_socket = shim
    # construct_nodes imports the symbol directly, so rebind it there too
    from .nodes.execute import construct_nodes as _cn
    if hasattr(_cn, "_get_primary_output_socket"):
        _cn._get_primary_output_socket = shim
    _EXEC_STATE["primary_output_installed"] = True
    return _EXEC_STATE


def install_legacy_normals_shim() -> dict:
    """Restore the 4.2-era normal on every Input Normal node."""
    from .nodes.execute import construct_nodes as _cn

    if _EXEC_STATE.get("legacy_normals_installed"):
        return _EXEC_STATE
    orig = _cn.as_nodegroup

    def shim(graph, node_tree_type):
        ng = orig(graph, node_tree_type)
        try:
            try:
                _rt = None
                table = _rt.NODE_ATTRS
            except Exception:  # noqa: BLE001
                table = {}
            try:
                curves_tbl = _rt.CURVE_HANDLES
            except Exception:  # noqa: BLE001
                curves_tbl = {}
            for n in ng.nodes:
                if curves_tbl and n.bl_idname == "ShaderNodeFloatCurve":
                    try:
                        pts = n.mapping.curves[0].points
                        key = ";".join(f"{round(pt.location[0], 4)},"
                                       f"{round(pt.location[1], 4)}"
                                       for pt in pts)
                        handles = curves_tbl.get(key)
                        if handles and len(handles) == len(pts):
                            for pt, h in zip(pts, handles):
                                pt.handle_type = h
                            n.mapping.update()
                            _EXEC_STATE["curve_handles_applied"] = (
                                _EXEC_STATE.get("curve_handles_applied", 0) + 1)
                    except Exception:  # noqa: BLE001
                        pass
                for k, v in (table.get(n.bl_idname) or {}).items():
                    if hasattr(n, k):
                        try:
                            setattr(n, k, v)
                            _EXEC_STATE["node_attrs_applied"] = (
                                _EXEC_STATE.get("node_attrs_applied", 0) + 1)
                        except Exception:  # noqa: BLE001
                            pass
                if n.bl_idname == "GeometryNodeInputNormal" and \
                        "GeometryNodeInputNormal" not in table and \
                        hasattr(n, "legacy_corner_normals") and \
                        not n.legacy_corner_normals:
                    n.legacy_corner_normals = True
                    _EXEC_STATE["legacy_normals_set"] = (
                        _EXEC_STATE.get("legacy_normals_set", 0) + 1)
        except Exception:  # noqa: BLE001
            pass
        return ng

    _cn.as_nodegroup = shim
    # relative imports; a module that fails to import raises (the core is fixed)
    from .nodes.execute import execute as _m_ex, construct_standard as _m_cs, realize as _m_re
    for m in (_m_ex, _m_cs, _m_re):
        if getattr(m, "as_nodegroup", None) is orig:
            m.as_nodegroup = shim
    _EXEC_STATE["legacy_normals_installed"] = True
    return _EXEC_STATE


def install_attr_domain_shim() -> dict:
    """Modifier output attributes on their authored / built-in domain."""
    from .nodes.execute import execute as _ex
    if getattr(_ex, "_ifg_attr_domain_shim", False):
        return _EXEC_STATE
    _builtin = {"sharp_edge": "EDGE", "crease_edge": "EDGE", "bevel_weight_edge": "EDGE", ".edge_verts": "EDGE",
                "sharp_face": "FACE", "material_index": "FACE", "crease_vert": "POINT", "bevel_weight_vert": "POINT",
                "position": "POINT", "id": "POINT", "velocity": "POINT"}

    def _domain(name):
        _rt = None
        return _builtin.get(name, "POINT")
    orig = _ex.to_mesh_object_with_attributes
    store = getattr(_ex, "store_named_attribute", None)
    if store is None:
        from .nodes.geo import store_named_attribute as store
    to_mesh = _ex.to_mesh_object

    def shim(geometry, attributes=None):
        attributes = attributes or {}
        for k, v in attributes.items():
            dom = _domain(k)
            if dom == "POINT":
                geometry = store(geometry, name=k, value=v)
            else:
                geometry = store(geometry, name=k, value=v, domain=dom)
                _EXEC_STATE["attr_domain"] = _EXEC_STATE.get("attr_domain", 0) + 1
        obj = to_mesh(geometry)
        attrs = obj.item().data.attributes
        return obj, {k: attrs.get(k) for k in attributes}

    import functools
    shim = functools.wraps(orig)(shim)
    shim.__module__ = getattr(orig, "__module__", _ex.__name__)
    _ex.to_mesh_object_with_attributes = shim
    try:
        from . import nodes as _pn
        if getattr(_pn, "to_mesh_object_with_attributes", None) is orig:
            _pn.to_mesh_object_with_attributes = shim
    except Exception:  # noqa: BLE001
        pass
    _ex._ifg_attr_domain_shim = True
    install_subgraph_counter()
    return _EXEC_STATE


def _face_key(f, vid):
    ids = [vid(v) for v in f.verts]
    k = ids.index(min(ids))
    return tuple(ids[k:] + ids[:k])


def _canonical_order(bm, faces=None, edges=None):
    """Faces / edges of `bm` into a canonical order (vertex order untouched): the
    given subset (default: all) sorted by vertex indices, after the others, which
    keep their relative order."""
    bm.verts.index_update()
    for seq, sub, key in ((bm.faces, faces, lambda f: _face_key(f, lambda v: v.index)),
                          (bm.edges, edges, lambda e: tuple(sorted(v.index for v in e.verts)))):
        sub = list(seq) if sub is None else list(sub)
        subset = set(sub)
        rest = [x for x in seq if x not in subset]
        for i, x in enumerate(rest + sorted(sub, key=key)):
            x.index = i
        seq.sort()
    bm.faces.index_update()
    bm.edges.index_update()


def _rebuild_canonical(me):
    """Rebuild mesh `me` with its faces in canonical order (each face's loop
    starting at its lowest vertex, faces sorted by those tuples) through
    `from_pydata`, whose edges come out in a stable order -- sorting a BMesh and
    writing it back does NOT fix the edge order, and SUBSURF levels >= 2 number
    their vertices through it.  Vertices keep their order; UV layers follow their
    loops."""
    import numpy as np
    nv, nf, nl = len(me.vertices), len(me.polygons), len(me.loops)
    co = np.empty(nv * 3)
    me.vertices.foreach_get("co", co)
    lv = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    st = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_start", st)
    tt = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_total", tt)
    uvs = {}
    for layer in me.uv_layers:
        a = np.empty(nl * 2)
        layer.data.foreach_get("uv", a)
        uvs[layer.name] = a.reshape(-1, 2)
    faces = []
    for p in range(nf):
        ids = lv[st[p]:st[p] + tt[p]].tolist()
        k = ids.index(min(ids))
        faces.append((tuple(ids[k:] + ids[:k]), p, k))
    faces.sort()
    me.clear_geometry()
    me.from_pydata(co.reshape(-1, 3).tolist(), [], [f[0] for f in faces])
    for name, a in uvs.items():
        new = np.concatenate([np.roll(a[st[p]:st[p] + tt[p]], -k, axis=0) for _, p, k in faces]) if faces else a
        layer = me.uv_layers.get(name) or me.uv_layers.new(name=name)
        layer.data.foreach_set("uv", new.ravel())
    me.update()


def install_uv_sphere_order_shim() -> bool:
    """Blender 5.0's UV sphere (`bpy.ops.mesh.primitive_uv_sphere_add`, which procfunc's `mesh_uv_sphere` calls, and `bmesh.ops.create_uvsphere`) has the same vertices every time but its faces / edges in a different ORDER on every call, within one process too."""
    if LATER_BLENDER:
        return _install_uv_sphere_order_shim_52()
    import bmesh
    import bpy
    try:
        import bpy.ops as _ops_mod
        op_cls = _ops_mod._BPyOpsSubModOp
    except Exception:  # noqa: BLE001
        return False
    if getattr(op_cls.__call__, "_uv_sphere_shim", False):
        return True
    orig_call = op_cls.__call__

    def __call__(self, *args, **kw):
        ret = orig_call(self, *args, **kw)
        try:
            if self._module == "mesh" and self._func == "primitive_uv_sphere_add" and "FINISHED" in ret \
                    and bpy.context.mode == "OBJECT":
                ob = bpy.context.active_object
                if ob is not None and ob.type == "MESH":
                    _rebuild_canonical(ob.data)
        except Exception:  # noqa: BLE001
            pass
        return ret
    __call__._uv_sphere_shim = True
    op_cls.__call__ = __call__
    try:
        orig_bm = bmesh.ops.create_uvsphere

        def create_uvsphere(bm, *a, **k):
            ret = orig_bm(bm, *a, **k)
            try:
                new = set(ret.get("verts", ()))
                faces = [f for f in bm.faces if all(v in new for v in f.verts)]
                edges = [e for e in bm.edges if all(v in new for v in e.verts)]
                _canonical_order(bm, faces, edges)
            except Exception:  # noqa: BLE001
                pass
            return ret
        bmesh.ops.create_uvsphere = create_uvsphere
    except Exception:  # noqa: BLE001
        pass
    return True


def _install_uv_sphere_order_shim_52() -> bool:
    """install_uv_sphere_order_shim on Blender 5.2 (the opt-in runtime).  The operator is reached through the Python
    class that calls every operator (as on 5.0: `bpy.ops._BPyOpsSubModOp`) or, where operators are C callables made at
    each attribute access (Blender 5.2), through the function of `bpy.ops` that makes them
    (`_bpy_ops_submodule__getattr__`); bmesh.ops.create_uvsphere is wrapped as on 5.0."""
    import bmesh
    import bpy
    try:
        import bpy.ops as _ops_mod
    except Exception:  # noqa: BLE001
        return False
    names = vars(_ops_mod)            # not getattr: 5.2's bpy.ops answers any name with a submodule
    op_cls = names.get("_BPyOpsSubModOp")
    make_op = names.get("_bpy_ops_submodule__getattr__")
    if op_cls is None and make_op is None:
        return False

    def canonical_after(ret):
        try:
            if "FINISHED" in ret and bpy.context.mode == "OBJECT":
                ob = bpy.context.active_object
                if ob is not None and ob.type == "MESH":
                    _rebuild_canonical(ob.data)
        except Exception:  # noqa: BLE001
            pass
        return ret

    if op_cls is not None:
        if getattr(op_cls.__call__, "_uv_sphere_shim", False):
            return True
        orig_call = op_cls.__call__

        def __call__(self, *args, **kw):
            ret = orig_call(self, *args, **kw)
            if self._module == "mesh" and self._func == "primitive_uv_sphere_add":
                canonical_after(ret)
            return ret
        __call__._uv_sphere_shim = True
        op_cls.__call__ = __call__
    else:
        if getattr(make_op, "_uv_sphere_shim", False):
            return True

        class _SphereOp:
            """bpy.ops.mesh.primitive_uv_sphere_add, canonical after each call (other attributes: the operator's)"""
            __slots__ = ("_op",)

            def __init__(self, op):
                self._op = op

            def __call__(self, *args, **kw):
                return canonical_after(self._op(*args, **kw))

            def __getattr__(self, name):
                return getattr(self._op, name)

        def submodule_getattr(module, func):
            op = make_op(module, func)
            return _SphereOp(op) if module == "mesh" and func == "primitive_uv_sphere_add" else op
        submodule_getattr._uv_sphere_shim = True
        _ops_mod._bpy_ops_submodule__getattr__ = submodule_getattr
    try:
        orig_bm = bmesh.ops.create_uvsphere

        def create_uvsphere(bm, *a, **k):
            ret = orig_bm(bm, *a, **k)
            try:
                new = set(ret.get("verts", ()))
                faces = [f for f in bm.faces if all(v in new for v in f.verts)]
                edges = [e for e in bm.edges if all(v in new for v in e.verts)]
                _canonical_order(bm, faces, edges)
            except Exception:  # noqa: BLE001
                pass
            return ret
        bmesh.ops.create_uvsphere = create_uvsphere
    except Exception:  # noqa: BLE001
        pass
    return True


APPLY_PIN_KW = "corrective_flip_normals"


def install_apply_orientation_pin() -> bool:
    """Blender 5.2's `object.transform_apply` has a new option `corrective_flip_normals`, on by default: applying a
    transform whose scale is negative reverses the faces' winding, which Blender 5.0.1 left as it was (MeshCoder's
    routes apply the scales a program gives them).  On Blender 5.2 (the opt-in runtime) every call of the operator that
    does not name the option runs with it off: 5.0.1's orientation, GeoFunc 1.0's meaning.  Reached as the UV sphere's
    shim reaches its operator (the Python class that calls every operator, or the function of `bpy.ops` that makes the
    operator callables); chained onto that shim.  Not installed on Blender 5.0.1, which has no such option."""
    if not LATER_BLENDER:
        return False
    try:
        import bpy.ops as _ops_mod
    except Exception:  # noqa: BLE001
        return False
    names = vars(_ops_mod)            # not getattr: 5.2's bpy.ops answers any name with a submodule
    op_cls = names.get("_BPyOpsSubModOp")
    make_op = names.get("_bpy_ops_submodule__getattr__")
    if op_cls is not None:
        orig_call = op_cls.__call__
        if getattr(orig_call, "_apply_pin", False):
            return True

        def __call__(self, *args, **kw):
            if self._module == "object" and self._func == "transform_apply" and APPLY_PIN_KW not in kw:
                kw[APPLY_PIN_KW] = False
            return orig_call(self, *args, **kw)
        __call__._apply_pin = True
        __call__._uv_sphere_shim = getattr(orig_call, "_uv_sphere_shim", False)
        op_cls.__call__ = __call__
        return True
    if make_op is None:
        return False
    if getattr(make_op, "_apply_pin", False):
        return True

    class _ApplyOp:
        """bpy.ops.object.transform_apply with corrective_flip_normals off unless named (other attributes: the
        operator's)"""
        __slots__ = ("_op",)

        def __init__(self, op):
            self._op = op

        def __call__(self, *args, **kw):
            if APPLY_PIN_KW not in kw:
                kw[APPLY_PIN_KW] = False
            return self._op(*args, **kw)

        def __getattr__(self, name):
            return getattr(self._op, name)

    def submodule_getattr(module, func):
        op = make_op(module, func)
        return _ApplyOp(op) if module == "object" and func == "transform_apply" else op
    submodule_getattr._apply_pin = True
    submodule_getattr._uv_sphere_shim = getattr(make_op, "_uv_sphere_shim", False)
    _ops_mod._bpy_ops_submodule__getattr__ = submodule_getattr
    return True


# defaults a later Blender changed, back to Blender 5.0.1's (Blender 5.2.6, the opt-in runtime): what a node gets when a
# binding leaves the input or property unset.  node type -> [(input identifier | "prop:" name, 5.0.1 value)]; a node
# without that input / property (5.0.1 has no Pivot Point socket) is left alone.  Used only when LATER_BLENDER.
DEFAULTS_501 = {
    "ShaderNodeMix": [("Factor_Float", 0.5)],                       # 5.2: 1.0
    "GeometryNodeSwitch": [("prop:input_type", "GEOMETRY")],         # 5.2: FLOAT
    "GeometryNodeIndexSwitch": [("prop:data_type", "GEOMETRY")],     # 5.2: FLOAT
    "GeometryNodeStringToCurves": [("Pivot Point", "Bottom Left")],  # 5.2: Midpoint (5.0.1: pivot_mode BOTTOM_LEFT)
}


# properties Blender 5.2 turned into sockets of another name (Blender 5.2.6, the opt-in runtime): (node type, 5.0.1
# property) -> the identifier of the 5.2 socket that takes the binding's value.  The other properties that became
# sockets keep their name (String to Curves' align_x / align_y / overflow, Triangulate's min_vertices) and are found by
# it.  Used only when LATER_BLENDER.
RENAMED_52 = {
    ("GeometryNodeStringToCurves", "pivot_mode"): "Pivot Point",     # 5.0.1: pivot_mode, BOTTOM_LEFT ... MIDPOINT
}


def pin_501_defaults(bl_node) -> int:
    """write DEFAULTS_501 into a node just made; -> how many values changed"""
    n = 0
    for key, value in DEFAULTS_501.get(bl_node.bl_idname, ()):
        try:
            if key.startswith("prop:"):
                name = key[5:]
                if hasattr(bl_node, name) and getattr(bl_node, name) != value:
                    setattr(bl_node, name, value)
                    n += 1
                continue
            sock = next((s for s in bl_node.inputs if s.identifier == key), None)
            if sock is not None and hasattr(sock, "default_value") and sock.default_value != value:
                sock.default_value = value
                n += 1
        except Exception:  # noqa: BLE001
            _EXEC_STATE["pin_501_failed"] = _EXEC_STATE.get("pin_501_failed", 0) + 1
    if n:
        _EXEC_STATE["pinned_501_defaults"] = _EXEC_STATE.get("pinned_501_defaults", 0) + n
    return n


def install_exec() -> dict:
    install_default_broadcast()
    install_float_curve_handles()
    """Patch procfunc's node-attribute writer for Blender 5.0 menu sockets."""
    if _EXEC_STATE["installed"]:
        return _EXEC_STATE
    install_primary_output_shim()
    install_legacy_normals_shim()
    _EXEC_STATE["uv_sphere_order_shim"] = install_uv_sphere_order_shim()
    if LATER_BLENDER:
        _EXEC_STATE["apply_orientation_pin"] = install_apply_orientation_pin()
    try:
        install_attr_domain_shim()
    except Exception as exc:  # noqa: BLE001
        _EXEC_STATE["attr_domain_shim_error"] = f"{type(exc).__name__}: {exc}"[:120]
    from .nodes.execute import construct_standard as _cs
    if LATER_BLENDER:
        _cs.AFTER_NEW = pin_501_defaults

    orig_set = _cs._set_node_attribute

    def set_attr_shim(bl_node, k, v):
        _EXEC_STATE["calls"] = _EXEC_STATE.get("calls", 0) + 1
        if hasattr(bl_node, k):
            return orig_set(bl_node, k, v)
        sock = next((s for s in bl_node.inputs if _pyid(s.name) == k), None)
        if sock is None and LATER_BLENDER and (bl_node.bl_idname, k) in RENAMED_52:
            ident = RENAMED_52[(bl_node.bl_idname, k)]
            sock = next((s for s in bl_node.inputs if s.identifier == ident), None)
        if sock is None or not hasattr(sock, "default_value"):
            # neither an RNA property nor a socket on this node: the option
            # no longer exists in 5.0 (Triangulate lost `ngon_method`).
            # Nothing can be set; drop it and count -- the chamfer gate
            # decides whether the removal mattered
            if not hasattr(bl_node, k):
                _EXEC_STATE["dropped_removed_attr"] = (
                    _EXEC_STATE.get("dropped_removed_attr", 0) + 1)
                return None
            return orig_set(bl_node, k, v)       # raise procfunc's error
        if not isinstance(v, str):
            # 5.0 turned some RNA properties into plain input sockets
            # (Triangulate's min_vertices); write the socket value directly
            try:
                sock.default_value = v
                _EXEC_STATE["attr_to_socket"] = (
                    _EXEC_STATE.get("attr_to_socket", 0) + 1)
                return None
            except Exception:  # noqa: BLE001
                return orig_set(bl_node, k, v)
        assigned, exact = _set_menu_socket(sock, v)
        if assigned:
            _EXEC_STATE["redirected"] += 1
            if not exact:
                _EXEC_STATE["respelled"] = _EXEC_STATE.get("respelled", 0) + 1
            return None
        return orig_set(bl_node, k, v)

    _cs._set_node_attribute = set_attr_shim

    # socket lookup: fall back to the IDENTIFIER when the display name
    # drifted (5.0 SetShadeSmooth shows "Mesh" for identifier "Geometry")
    from .nodes.execute import util as _u

    orig_nth = _u.get_nth_socket

    def nth_socket_shim(sockets, socket_name, index, debug_node_name=""):
        try:
            return orig_nth(sockets, socket_name, index, debug_node_name)
        except ValueError:
            want = _norm(socket_name)
            count = 0
            for s in sockets:
                if not s.enabled:
                    continue
                if _norm(getattr(s, "identifier", "")) == want:
                    if count == index:
                        _EXEC_STATE["socket_by_identifier"] = (
                            _EXEC_STATE.get("socket_by_identifier", 0) + 1)
                        return s
                    count += 1
            # last resort: a DISABLED socket of that name/identifier.  5.0
            # turned Triangulate's min_vertices into a socket that its
            # current mode disables; binding to it is geometry-neutral
            # (the node ignores it), refusing it fails the whole graph
            for s in sockets:
                if s.enabled:
                    continue
                if _norm(s.name) == want or \
                        _norm(getattr(s, "identifier", "")) == want:
                    _EXEC_STATE["bound_disabled_socket"] = (
                        _EXEC_STATE.get("bound_disabled_socket", 0) + 1)
                    return s
            raise

    # A value bound to a socket the node's mode DISABLED has no effect on
    # evaluation, but procfunc refuses the bind and fails the whole graph
    # (RotateEuler under rotation_type='AXIS_ANGLE' still receives pf's
    # default `rotate_by`).  Returning the disabled socket is
    # geometry-neutral -- Blender accepts the assignment or link and the
    # node ignores it -- and keeps procfunc's construction flow intact.
    orig_get_in = _u.get_input_socket_to_connect_to

    class _AbsorbingSocket:
        """Stands in for a socket 5.0 removed: procfunc binds the pf
        DEFAULT of every parameter at construction, so a parameter with no
        socket (Triangulate `minimum_vertices`) cannot be skipped from
        outside the binding loop -- it can only be given somewhere
        harmless to land.  Accepts the assignment, connects to nothing."""
        is_multi_input = False
        hide_value = False
        type = "INT"
        name = "absorbed"
        identifier = "absorbed"
        enabled = True
        default_value = 0

    def get_in_shim(node_tree, node, socket_id, input_val):
        try:
            return orig_get_in(node_tree, node, socket_id, input_val)
        except ValueError as exc:
            want = socket_id[0] if isinstance(socket_id, tuple) else socket_id
            msg = str(exc)
            if "exists but is disabled" in msg:
                for sock in node.inputs:
                    if not sock.enabled and _norm(sock.name) == _norm(want):
                        _EXEC_STATE["bound_disabled_socket"] = (
                            _EXEC_STATE.get("bound_disabled_socket", 0) + 1)
                        return sock
                raise
            if ("no enabled output socket" in msg or (LATER_BLENDER and "has no socket matching" in msg)) and \
                    (node.bl_idname, _norm(want)) in _REMOVED_SOCKETS and \
                    not hasattr(input_val, "node"):     # a plain value
                _EXEC_STATE["absorbed_removed_input"] = (
                    _EXEC_STATE.get("absorbed_removed_input", 0) + 1)
                return _AbsorbingSocket()
            raise

    _u.get_input_socket_to_connect_to = get_in_shim
    from .nodes.execute import construct_standard as _cs2
    if getattr(_cs2, "get_input_socket_to_connect_to", None) is orig_get_in:
        _cs2.get_input_socket_to_connect_to = get_in_shim

    _u.get_nth_socket = nth_socket_shim
    # relative imports; a module that fails to import raises
    from .nodes.execute import (construct_standard as _m1, construct_nodes as _m2, construct_operator as _m3,
                                construct_special_cases as _m4, execute as _m5, realize as _m6)
    for _m in (_m1, _m2, _m3, _m4, _m5, _m6):
        if getattr(_m, "get_nth_socket", None) is orig_nth:
            _m.get_nth_socket = nth_socket_shim   # from-imported binding

    _EXEC_STATE["installed"] = True
    return _EXEC_STATE
