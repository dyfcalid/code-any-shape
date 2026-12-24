"""The Blender 5.0.1 fact: when an input of the GN Mesh Boolean node (EXACT solver) carries the EDGE
attribute `sharp_edge`, the edges the boolean CREATES receive uninitialised memory -- a box with every
edge sharp minus a cylinder gives 12 sharp edges (correct) or 40 / 66 / 67 / 73 / 80, varying with the
process's heap; positions, topology and every FACE attribute are exact.  Sharp edges decide the corner
normals, so the exported GLB (vertex splits) and the render4 images of those rows changed from run to run
(up to 34 % of the foreground pixels).

The fix, applied to every node group the geofunc core builds (a hook on the core's
nodes.execute.construct_nodes._construct_nodegroup, installed by geofunc_rt/runtime.select_core): for each Mesh
Boolean node with the EXACT solver,

  before   each operand link gets two FACE attributes: `_gf_bop` = the operand's index (Mesh 1 = 0, then the links of
           Mesh 2 in their multi-input order) and `_gf_bsg` = the operand's sharp region (GN Edges to Face Groups with
           the operand's own `sharp_edge` as the boundary: absent = no boundary);
  after    `sharp_edge` is WRITTEN for every edge of the result: an edge is sharp iff it has two faces that come from the
           same operand and lie in different sharp regions of it; then the two tags are removed.

So an edge that was sharp in an operand stays sharp (also where the boolean splits it), the boolean's new edges --
intersection seams, splits inside a face -- are not (what Blender returns when the memory happens to be zeroed), and a
boolean whose operands carry no `sharp_edge` gets an all-False attribute: the same normals as before.  FACE
attributes propagate exactly through EXACT (every output face has one source face), which is what makes the tags
deterministic.  Geometry is never touched: positions, faces and element order stay bit-identical.

Not covered (and not affected by the bug as measured): Boolean MODIFIERS (MeshCoder's FLOAT island, edge_ops'
asymmetric chamfer probe) and FLOAT-solver nodes.

Module level: stdlib only (bpy is imported where a node tree is rewritten: Blender's Python).
"""
from __future__ import annotations

VERSION = "bool_sharp-2026-11-08c"
TAG_OP = "_gf_bop"
TAG_GRP = "_gf_bsg"
STATE = {"installed": False, "trees": 0, "booleans": 0, "seconds": 0.0, "version": VERSION}


def _relink_consumers(ng, fixes):
    """re-point every link from a rewritten boolean's output -- except the one into its own fix node -- at that fix
    node's output; `fixes` = {output socket pointer: (fix node pointer, fix output socket)}.  A single-input socket
    link by link; a multi-input socket rebuilt ONCE, keeping its link order (multi_input_sort_id)"""
    single, multi = [], {}
    for l in ng.links:
        f = fixes.get(l.from_socket.as_pointer())
        if f is None or l.to_node.as_pointer() == f[0]:
            continue
        if l.to_socket.is_multi_input:
            multi[l.to_socket.as_pointer()] = l.to_socket
        else:
            single.append((l, f[1]))
    for l, src in single:
        to = l.to_socket
        ng.links.remove(l)
        ng.links.new(src, to)
    if not multi:
        return
    cur = {}
    for l in ng.links:
        p = l.to_socket.as_pointer()
        if p in multi:
            cur.setdefault(p, []).append(l)
    for p, sock in multi.items():
        links = sorted(cur[p], key=lambda l: l.multi_input_sort_id)
        froms = []
        for l in links:
            f = fixes.get(l.from_socket.as_pointer())
            froms.append(l.from_socket if f is None else f[1])
        for l in links:
            ng.links.remove(l)
        for f in froms:
            ng.links.new(f, sock)


def _store(ng, geo, name, domain, data_type):
    st = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st.data_type = data_type
    st.domain = domain
    st.inputs["Name"].default_value = name
    ng.links.new(geo, st.inputs["Geometry"])
    return st


def _named(ng, name, data_type):
    n = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n.data_type = data_type
    n.inputs["Name"].default_value = name
    return n.outputs["Attribute"]


def _tag_operand(ng, geo, k):
    """geo -> geo with FACE INT tags: operand index k and the sharp region (Edges to Face Groups on sharp_edge)"""
    groups = ng.nodes.new("GeometryNodeEdgesToFaceGroups")
    ng.links.new(_named(ng, "sharp_edge", "BOOLEAN"), groups.inputs["Boundary Edges"])
    st_grp = _store(ng, geo, TAG_GRP, "FACE", "INT")
    ng.links.new(groups.outputs["Face Group ID"], st_grp.inputs["Value"])
    st_op = _store(ng, st_grp.outputs["Geometry"], TAG_OP, "FACE", "INT")
    st_op.inputs["Value"].default_value = int(k)
    return st_op.outputs["Geometry"]


def _face_tag_at(ng, geo, name, face_index):
    s = ng.nodes.new("GeometryNodeSampleIndex")
    s.data_type = "INT"
    s.domain = "FACE"
    ng.links.new(geo, s.inputs["Geometry"])
    ng.links.new(_named(ng, name, "INT"), s.inputs["Value"])
    ng.links.new(face_index, s.inputs["Index"])
    return s.outputs["Value"]


def _compare(ng, a, b, op):
    c = ng.nodes.new("FunctionNodeCompare")
    c.data_type = "INT"
    c.operation = op
    ins = {s.identifier: s for s in c.inputs}
    # Blender 5.0.1: A_INT / B_INT; Blender 5.2 (the opt-in runtime) builds one A / B, typed by data_type
    sa = ins["A_INT"] if "A_INT" in ins else ins["A"]
    sb = ins["B_INT"] if "B_INT" in ins else ins["B"]
    if isinstance(a, int):
        sa.default_value = a
    else:
        ng.links.new(a, sa)
    if isinstance(b, int):
        sb.default_value = b
    else:
        ng.links.new(b, sb)
    return c.outputs["Result"]


def _and(ng, a, b):
    m = ng.nodes.new("FunctionNodeBooleanMath")
    m.operation = "AND"
    ng.links.new(a, m.inputs[0])
    ng.links.new(b, m.inputs[1])
    return m.outputs[0]


def _recompute_sharp(ng, geo):
    """geo (a boolean's result with the operand tags) -> geo with sharp_edge written for every edge, tags removed"""
    faces = []
    for k in (0, 1):
        ce = ng.nodes.new("GeometryNodeCornersOfEdge")
        ce.inputs["Sort Index"].default_value = k
        fc = ng.nodes.new("GeometryNodeFaceOfCorner")
        ng.links.new(ce.outputs["Corner Index"], fc.inputs["Corner Index"])
        faces.append((ce, fc.outputs["Face Index"]))
    total = faces[0][0].outputs["Total"]
    op = [_face_tag_at(ng, geo, TAG_OP, f) for _ce, f in faces]
    grp = [_face_tag_at(ng, geo, TAG_GRP, f) for _ce, f in faces]
    sharp = _and(ng, _and(ng, _compare(ng, total, 2, "GREATER_EQUAL"), _compare(ng, op[0], op[1], "EQUAL")),
                 _compare(ng, grp[0], grp[1], "NOT_EQUAL"))
    st = _store(ng, geo, "sharp_edge", "EDGE", "BOOLEAN")
    ng.links.new(sharp, st.inputs["Value"])
    out = st.outputs["Geometry"]
    for name in (TAG_OP, TAG_GRP):
        rm = ng.nodes.new("GeometryNodeRemoveAttribute")
        rm.inputs["Name"].default_value = name
        ng.links.new(out, rm.inputs["Geometry"])
        out = rm.outputs["Geometry"]
    return out


_GROUP_NAMES = {"tag": f".gf_bool_sharp_tag {VERSION}", "fix": f".gf_bool_sharp_fix {VERSION}"}


def _groups():
    """the two node groups every rewritten boolean instances (built once per program: the executor's reset removes
    them with every other data block): tag = (Geometry, Operand) -> Geometry, fix = Geometry -> Geometry.  One group
    node per operand and one after the boolean keep the rewrite cheap -- each bpy node / link added to a large tree
    costs a tree update (inline nodes: ~0.35 s per boolean on a 50-boolean program)"""
    import bpy
    out = {}
    for kind, name in _GROUP_NAMES.items():
        g = bpy.data.node_groups.get(name)
        if g is None:
            g = bpy.data.node_groups.new(name, "GeometryNodeTree")
            g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            if kind == "tag":
                g.interface.new_socket("Operand", in_out="INPUT", socket_type="NodeSocketInt")
            g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
            gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
            if kind == "tag":
                groups = g.nodes.new("GeometryNodeEdgesToFaceGroups")
                g.links.new(_named(g, "sharp_edge", "BOOLEAN"), groups.inputs["Boundary Edges"])
                st_grp = _store(g, gi.outputs["Geometry"], TAG_GRP, "FACE", "INT")
                g.links.new(groups.outputs["Face Group ID"], st_grp.inputs["Value"])
                st_op = _store(g, st_grp.outputs["Geometry"], TAG_OP, "FACE", "INT")
                g.links.new(gi.outputs["Operand"], st_op.inputs["Value"])
                g.links.new(st_op.outputs["Geometry"], go.inputs["Geometry"])
            else:
                g.links.new(_recompute_sharp(g, gi.outputs["Geometry"]), go.inputs["Geometry"])
        out[kind] = g
    return out


def fix_node_tree(ng) -> int:
    """rewrite every EXACT Mesh Boolean node of node tree `ng` (module docstring); returns how many.  Linear in the
    tree's links: indexed once here, the booleans' consumers re-pointed once at the end (`_relink_consumers`).  A
    boolean fed by an earlier rewritten one gets its tag node linked from the earlier RAW output first; the final pass
    moves that link to the earlier fix node -- the same graph as re-pointing right away (version b)"""
    booleans = [n for n in ng.nodes if n.bl_idname == "GeometryNodeMeshBoolean" and n.solver == "EXACT"]
    if not booleans:
        return 0
    by_to, used_from = {}, set()
    for l in ng.links:
        by_to.setdefault(l.to_socket.as_pointer(), []).append(l)
        used_from.add(l.from_socket.as_pointer())
    work = [b for b in booleans if b.outputs["Mesh"].as_pointer() in used_from]
    if not work:
        return 0
    grp = _groups()
    fixes = {}
    for b in work:
        out = b.outputs["Mesh"]
        k = 0
        for sock in b.inputs:
            if sock.type != "GEOMETRY" or not sock.enabled:
                continue
            links = by_to.get(sock.as_pointer())
            if not links:
                continue
            links = sorted(links, key=lambda l: l.multi_input_sort_id) if sock.is_multi_input else list(links)
            froms = []
            for l in links:
                tag = ng.nodes.new("GeometryNodeGroup")
                tag.node_tree = grp["tag"]
                tag.inputs["Operand"].default_value = k
                ng.links.new(l.from_socket, tag.inputs["Geometry"])
                froms.append(tag.outputs["Geometry"])
                k += 1
            for l in links:
                ng.links.remove(l)
            for f in froms:
                ng.links.new(f, sock)
        fix = ng.nodes.new("GeometryNodeGroup")
        fix.node_tree = grp["fix"]
        ng.links.new(out, fix.inputs["Geometry"])
        fixes[out.as_pointer()] = (fix.as_pointer(), fix.outputs["Geometry"])
    _relink_consumers(ng, fixes)
    return len(work)


def install(core) -> dict:
    """hook the core's node-group construction (once per process); `core` = the geofunc core package module"""
    if STATE["installed"]:
        return STATE
    import importlib
    cn = importlib.import_module(core.__name__ + ".nodes.execute.construct_nodes")
    orig = cn._construct_nodegroup

    def _construct_nodegroup(graph, node_tree_type):
        ng = orig(graph, node_tree_type)
        if getattr(ng, "bl_idname", "") == "GeometryNodeTree":
            import time
            t0 = time.perf_counter()
            n = fix_node_tree(ng)
            STATE["seconds"] += time.perf_counter() - t0
            if n:
                STATE["trees"] += 1
                STATE["booleans"] += n
        return ng
    _construct_nodegroup._gf_bool_sharp = VERSION
    cn._construct_nodegroup = _construct_nodegroup
    STATE["installed"] = True
    return STATE
