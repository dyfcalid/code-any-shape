"""Parts-assembly vocabulary for ProcFunc targets (primitives + transforms +
CSG + instancing).

`lower()` takes the graph a generator already builds (gnir1: `nodes` with a
type + params, `edges` as `[src, dst, socket]`) and evaluates it into
procfunc nodes, so a target can keep the GENERATOR's own code -- its loops
over legs and slats, its parameters -- and hand the finished graph here.
`part()` / `assembly()` are the same thing for code that just wants to place
primitives directly (the URDF route).

Runs under Blender's bundled Python next to `procfunc`; no repo imports.
"""
from . import _names

_PRIM = {
    "cube": ("mesh_cube", ("size", "vertices_x", "vertices_y", "vertices_z"), "mesh"),
    "cylinder": ("mesh_cylinder", ("vertices", "side_segments", "fill_segments", "radius", "depth", "fill_type"), "mesh"),
    "cone": ("mesh_cone", ("vertices", "side_segments", "fill_segments", "radius_top", "radius_bottom", "depth", "fill_type"), "mesh"),
    "uv_sphere": ("mesh_uv_sphere", ("segments", "rings", "radius"), "mesh"),
    "grid": ("mesh_grid", ("size_x", "size_y", "vertices_x", "vertices_y"), "mesh"),
    "ico_sphere": ("mesh_icosphere", ("radius", "subdivisions"), "mesh"),
    "mesh_circle": ("mesh_circle", ("vertices", "radius", "fill_type"), None),
    "mesh_line": ("mesh_line", ("start_location", "offset", "count", "count_mode"), None),
    "curve_line": ("curve_line", ("start", "end"), None),
    "curve_bezier": ("curve_bezier", ("start", "middle", "end", "resolution"), None),
    "curve_circle": ("curve_circle", ("resolution", "radius"), "curve"),
}
# generator param name -> procfunc argument name, where they differ
_ALIAS = {"verts_x": "vertices_x", "verts_y": "vertices_y",
          "start": "start_location", "fill": "fill_type"}
_ALIAS_BY_TYPE = {"curve_line": {}, "curve_bezier": {}, "mesh_line": {"start": "start_location"}}


def _pf():
    from . import _core as pf
    return pf


def _out(node, field):
    return getattr(node, field) if field and hasattr(node, field) else node


def prim(t, **p):
    """One gnir1 primitive as a procfunc geometry node."""
    spec = _PRIM.get(t)
    if spec is None:
        raise ValueError(f"asm: unknown primitive {t!r}")
    fn, allowed, field = spec
    alias = _ALIAS_BY_TYPE.get(t, _ALIAS)
    kw = {}
    for k, v in p.items():
        k = alias.get(k, k)
        if k in allowed:
            kw[k] = tuple(v) if isinstance(v, list) else v
    return _out(getattr(_pf().nodes.geo, fn)(**kw), field)


def place(geom, translation=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)):
    if geom is None:                      # nothing to place (see `assembly`)
        return None
    from .cad import transform   # one definition: exact quarter turns (cad.transform)
    return transform(geom, translation=tuple(translation), rotation=tuple(rotation), scale=tuple(scale))


def part(t, params, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)):
    """A primitive placed in the assembly (the URDF / generator idiom)."""
    g = prim(t, **params)
    # identity means every component is the NUMBER 0 (or 1 for scale); a
    # socket-valued component is never identity and must not be asked
    # for its truth value
    def _is(v, k):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == k
    if not (all(_is(v, 0) for v in tuple(at) + tuple(rotation)) and all(_is(v, 1) for v in tuple(scale))):
        g = place(g, at, rotation, scale)
    return g


BOX_KW = ("vertices_x", "vertices_y", "vertices_z")


def _placed(kind, params, at, rotation, scale):
    if isinstance(at, list) or (isinstance(at, tuple) and at and isinstance(at[0], (list, tuple))):
        return assembly([part(kind, params, at=tuple(a), rotation=rotation, scale=scale) for a in at])
    return part(kind, params, at=at, rotation=rotation, scale=scale)


def box(size, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), **kw):
    """`part('cube', {'size': size, ...})` placed; `at` may list positions."""
    return _placed("cube", {"size": size, **kw}, at, rotation, scale)


def cylinder(radius, depth, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), vertices=64, **kw):
    return _placed("cylinder", {"vertices": vertices, "radius": radius, "depth": depth, **kw}, at, rotation, scale)


def sphere(radius, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=32, rings=16, **kw):
    return _placed("uv_sphere", {"segments": segments, "rings": rings, "radius": radius, **kw}, at, rotation, scale)


def cone(radius_bottom, radius_top, depth, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), vertices=64, **kw):
    return _placed("cone", {"vertices": vertices, "radius_top": radius_top, "radius_bottom": radius_bottom,
                            "depth": depth, **kw}, at, rotation, scale)


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _point_list(at):
    """`at` as a list of positions -- a list (or a tuple of tuples / lists) whose elements are not numbers, the
    at-list form of box / cylinder / cone / sphere (_placed) -- else None.  A single point written as a list of numbers
    (`at=[x, y, z]`) stays one point, as it always was for torus (_placed would refuse it)."""
    if isinstance(at, (list, tuple)) and at and not any(_isnum(c) for c in at) and \
            (isinstance(at, list) or isinstance(at[0], (list, tuple))):
        return list(at)
    return None


def _note(op, kind, detail=None):
    """a status event of the runtime's recorder when the runtime is loaded (this module also runs without it)"""
    import sys
    rt = sys.modules.get(_names.mod("runtime"))
    rec = getattr(getattr(rt, "STATE", None), "recorder", None) if rt is not None else None
    if rec is not None:
        rec.event(op, kind, detail)


def torus(major_radius, minor_radius, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1),
          major_segments=48, minor_segments=12):
    """bpy's `primitive_torus_add`: a circle of radius `minor_radius` swept along a
    circle of radius `major_radius` in the XY plane (`curve_to_mesh`, no caps),
    then placed.  Segment counts default to bpy's."""
    many = _point_list(at)
    if many is not None:
        _note("torus", "at_list", len(many))
        return assembly([_torus_part(major_radius, minor_radius, tuple(p), rotation, scale, major_segments,
                                     minor_segments) for p in many])
    return _torus_part(major_radius, minor_radius, at, rotation, scale, major_segments, minor_segments)


def _torus_part(major_radius, minor_radius, at, rotation, scale, major_segments, minor_segments):
    """one torus placed at one point (the body of torus() until , unchanged)"""
    geo = _pf().nodes.geo
    path = geo.curve_circle(resolution=major_segments, radius=major_radius)
    prof = geo.curve_circle(resolution=minor_segments, radius=minor_radius)
    g = geo.curve_to_mesh(curve=path, profile_curve=prof, fill_caps=False)

    def _is(v, k):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == k
    if not (all(_is(v, 0) for v in tuple(at) + tuple(rotation)) and all(_is(v, 1) for v in tuple(scale))):
        g = place(g, at, rotation, scale)
    return g


def assembly(parts, shade_smooth=False):
    parts = [p for p in parts if p is not None]
    # A group with no members is empty geometry, not an error: `join_geometry`
    # with zero inputs is rejected by Blender ("len(enabled)=0 enabled
    # sockets").  None travels back up through `place` and is filtered here,
    # so an empty sub-assembly simply contributes nothing -- and, unlike a
    # zero-size primitive, adds no vertex that would move the canon1 bbox.
    if not parts:
        return None
    g = _pf().nodes.geo.join_geometry(parts) if len(parts) != 1 else parts[0]
    if shade_smooth:
        g = _pf().nodes.geo.set_shade_smooth(g, shade_smooth=True)
    return g


def cut(a, tools):
    tools = list(tools) if isinstance(tools, (list, tuple)) else [tools]
    tools = [t for t in tools if t is not None]
    if a is None or not tools:
        return a
    b = tools[0] if len(tools) == 1 else tools
    return _pf().nodes.geo.mesh_boolean(a=a, b=b, solver="EXACT").mesh


def union(meshes):
    meshes = [m for m in (meshes if isinstance(meshes, (list, tuple)) else [meshes]) if m is not None]
    if not meshes:
        return None
    return meshes[0] if len(meshes) == 1 else _pf().nodes.geo.mesh_boolean_union(mesh=meshes, solver="EXACT").mesh


def intersect(meshes):
    meshes = [m for m in (meshes if isinstance(meshes, (list, tuple)) else [meshes]) if m is not None]
    if not meshes:
        return None
    return meshes[0] if len(meshes) == 1 else _pf().nodes.geo.mesh_boolean_intersect(mesh=meshes, solver="EXACT").mesh


def instances(points, instance, rotation=(0, 0, 0), scale=(1, 1, 1)):
    geo = _pf().nodes.geo
    return geo.realize_instances(geo.instance_on_points(points=points, instance=instance,
                                                        rotation=tuple(rotation), scale=tuple(scale)))


def flip(geom):
    """Reverse face winding -- a mirrored operand (a negative-determinant
    transform) subtracts its complement otherwise: the EXACT boolean solver
    reads winding as inside/outside."""
    return _pf().nodes.geo.flip_faces(geom)


def hull(parts):
    return _pf().nodes.geo.convex_hull(assembly(parts))


def array(instance, count, start, delta):
    """`count` copies of one part along a line -- the repeated bolt / slat /
    step a generator writes as a loop and a node graph writes as
    mesh_line -> instance_on_points -> realize."""
    line = prim("mesh_line", start=tuple(start), offset=tuple(delta), count=int(count), count_mode="TOTAL")
    return instances(line, instance)


def weld(geom, distance=1e-06):
    """`merge_by_distance` as the text_to_generator helpers apply it after a boolean."""
    return _pf().nodes.geo.merge_by_distance(geom, distance=distance)


def tube(start, end, radius, resolution=12, fill_caps=True):
    """A straight tube: circle profile swept along the segment start->end."""
    geo = _pf().nodes.geo
    return geo.curve_to_mesh(curve=geo.curve_line(start=start, end=end),
                             profile_curve=geo.curve_circle(resolution=resolution, radius=radius),
                             fill_caps=fill_caps)


def sweep(curve, profile=None, fill_caps=False):
    """`curve_to_mesh` as the builder graph spells it: a profile swept along a curve."""
    return _pf().nodes.geo.curve_to_mesh(curve=curve, profile_curve=profile, fill_caps=bool(fill_caps))


def tube_bezier(start, mid, end, r, res=12):
    """`B.tube_bezier` in function form, same nodes, same 3-decimal rounding."""
    geo = _pf().nodes.geo
    bez = prim("curve_bezier", resolution=res, start=[round(c, 3) for c in start],
               middle=[round(c, 3) for c in mid], end=[round(c, 3) for c in end])
    prof = prim("curve_circle", resolution=12, radius=round(r, 3))
    return geo.curve_to_mesh(curve=bez, profile_curve=prof, fill_caps=True)


def ring(radius, tube_r, z):
    """`B.ring` in function form: a torus-like ring lifted to height z."""
    geo = _pf().nodes.geo
    path = prim("curve_circle", resolution=32, radius=round(radius, 3))
    prof = prim("curve_circle", resolution=10, radius=round(tube_r, 3))
    ctm = geo.curve_to_mesh(curve=path, profile_curve=prof, fill_caps=False)
    return place(ctm, [0.0, 0.0, round(z, 3)], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


def legs_grid(span_x, span_y, z_top, leg):
    """`B.legs_grid`: four copies of `leg` at the corners of a span."""
    grid = prim("grid", size_x=round(span_x, 3), size_y=round(span_y, 3), verts_x=2, verts_y=2)
    tg = place(grid, [0.0, 0.0, round(z_top, 3)], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    return instances(tg, leg)


def stack_line(count, start, offset, instance):
    """`B.stack_line`: `count` copies of `instance` along a line."""
    line = prim("mesh_line", count=count, start=[round(c, 3) for c in start],
                offset=[round(c, 3) for c in offset])
    return instances(line, instance)


def hollow_box(size, wall, tr, open_y=True):
    """`B.hollow_box`: a box minus an inner box, open at -Y or +Z."""
    body = prim("cube", size=[round(c, 3) for c in size])
    inner_size = [size[0] - 2 * wall, size[1], size[2] - 2 * wall]
    shift = [0.0, -wall * 2, 0.0]
    if not open_y:
        inner_size = [size[0] - 2 * wall, size[1] - 2 * wall, size[2]]
        shift = [0.0, 0.0, wall * 2]
    hole = place(prim("cube", size=[round(max(c, 0.01), 3) for c in inner_size]),
                 [round(c, 3) if isinstance(c, float) else c for c in shift], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    return place(cut(body, [hole]), [round(c, 3) for c in tr], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


# ------------------------------------------------------------- lowering ---
_BOOL = {"DIFFERENCE": cut, "UNION": union, "INTERSECT": intersect}


def lower(ir):
    """gnir0 / gnir1 graph -> the procfunc node its `output` receives.

    Edges are `[src, dst]` (v0, one implicit geometry input) or
    `[src, dst, socket]` (v1).  Evaluation is demand-driven from the output,
    so an unreachable node costs nothing.
    """
    nodes = {n["id"]: n for n in ir["nodes"]}
    ins = {}
    for e in ir["edges"]:
        src, dst = e[0], e[1]
        sock = e[2] if len(e) > 2 else "geo"
        ins.setdefault(dst, []).append((sock, src))
    memo = {}

    def ev(nid):
        if nid in memo:
            return memo[nid]
        n = nodes[nid]; t = n["t"]; p = dict(n.get("p") or {})
        got = ins.get(nid, [])
        by = {}
        for sock, src in got:
            by.setdefault(sock, []).append(ev(src))
        if t in _PRIM:
            r = prim(t, **p)
        elif t == "transform":
            r = place(by["geo"][0], p.get("translation", (0, 0, 0)),
                      p.get("rotation", (0, 0, 0)), p.get("scale", (1, 1, 1)))
        elif t == "join":
            r = assembly([g for gs in by.values() for g in gs])
        elif t == "shade_smooth":
            r = _pf().nodes.geo.set_shade_smooth(by["geo"][0], shade_smooth=bool(p.get("shade_smooth", True)))
        elif t == "boolean":
            op = p.get("operation", "DIFFERENCE")
            if op == "DIFFERENCE":
                r = cut(by["a"][0], by.get("b", []))
            else:
                r = _BOOL[op]([g for k in ("a", "b") for g in by.get(k, [])])
        elif t == "curve_to_mesh":
            prof = by.get("profile")
            r = _pf().nodes.geo.curve_to_mesh(curve=by["curve"][0],
                                              profile_curve=prof[0] if prof else None,
                                              fill_caps=bool(p.get("fill_caps", False)))
        elif t == "instance_on_points":
            r = _pf().nodes.geo.instance_on_points(points=by["points"][0], instance=by["instance"][0],
                                                   rotation=tuple(p.get("rotation", (0, 0, 0))),
                                                   scale=tuple(p.get("scale", (1, 1, 1))))
        elif t == "realize":
            r = _pf().nodes.geo.realize_instances(by["geo"][0])
        elif t == "output":
            r = by["geo"][0]
        else:
            raise ValueError(f"asm: unknown node type {t!r}")
        memo[nid] = r
        return r

    out = next((n["id"] for n in ir["nodes"] if n["t"] == "output"), None)
    if out is None:
        raise ValueError("asm: graph has no output node")
    return ev(out)


# ------------------------------------------------------------- builder ---
class B:
    """The parts-graph builder our generators use, lowering to procfunc at
    `finish()`.  Same API as the generators' own builder `B` so a generator
    archetype runs verbatim in an emitted target."""

    def __init__(self, family="asm"):
        self.family = family
        self.nodes = []
        self.edges = []

    def add(self, t, **p):
        nid = f"n{len(self.nodes)}"
        self.nodes.append({"id": nid, "t": t, "p": dict(p)})
        return nid

    def link(self, src, dst, sock="geo"):
        self.edges.append([src, dst, sock])

    def part(self, t, p, tr=None, rot=None):
        prim = self.add(t, **p)
        if tr is None and rot is None:
            return prim
        trn = self.add("transform", translation=list(tr or (0, 0, 0)),
                       rotation=list(rot or (0, 0, 0)), scale=[1.0, 1.0, 1.0])
        self.link(prim, trn)
        return trn

    def instanced(self, points_id, instance_id, rotation=(0, 0, 0)):
        iop = self.add("instance_on_points", rotation=list(rotation),
                       scale=[1.0, 1.0, 1.0])
        self.link(points_id, iop, "points")
        self.link(instance_id, iop, "instance")
        rz = self.add("realize")
        self.link(iop, rz)
        return rz

    def legs_grid(self, span_x, span_y, z_top, leg_id):
        """4 identical legs at grid corners; leg geometry must be centered on
        its own axis with its top at z=0 relative to the instance point."""
        grid = self.add("grid", size_x=round(span_x, 3), size_y=round(span_y, 3),
                        verts_x=2, verts_y=2)
        tg = self.add("transform", translation=[0.0, 0.0, round(z_top, 3)],
                      rotation=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
        self.link(grid, tg)
        return self.instanced(tg, leg_id)

    def stack_line(self, count, start, offset, instance_id):
        line = self.add("mesh_line", count=count,
                        start=[round(c, 3) for c in start],
                        offset=[round(c, 3) for c in offset])
        return self.instanced(line, instance_id)

    def hollow_box(self, size, wall, tr, open_y=True):
        """Box minus an inner box shifted toward -Y (open front) or +Z (open top)."""
        body = self.add("cube", size=[round(c, 3) for c in size])
        inner_size = [size[0] - 2 * wall, size[1], size[2] - 2 * wall]
        shift = [0.0, -wall * 2, 0.0]
        if not open_y:
            inner_size = [size[0] - 2 * wall, size[1] - 2 * wall, size[2]]
            shift = [0.0, 0.0, wall * 2]
        hole = self.part("cube", {"size": [round(max(c, 0.01), 3) for c in inner_size]},
                         tr=shift)
        bl = self.add("boolean", operation="DIFFERENCE")
        self.link(body, bl, "a")
        self.link(hole, bl, "b")
        trn = self.add("transform", translation=[round(c, 3) for c in tr],
                       rotation=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
        self.link(bl, trn)
        return trn

    def tube_bezier(self, start, mid, end, r, res=12):
        bez = self.add("curve_bezier", resolution=res,
                       start=[round(c, 3) for c in start],
                       middle=[round(c, 3) for c in mid],
                       end=[round(c, 3) for c in end])
        prof = self.add("curve_circle", resolution=12, radius=round(r, 3))
        ctm = self.add("curve_to_mesh", fill_caps=True)
        self.link(bez, ctm, "curve")
        self.link(prof, ctm, "profile")
        return ctm

    def ring(self, radius, tube_r, z):
        path = self.add("curve_circle", resolution=32, radius=round(radius, 3))
        prof = self.add("curve_circle", resolution=10, radius=round(tube_r, 3))
        ctm = self.add("curve_to_mesh", fill_caps=False)
        self.link(path, ctm, "curve")
        self.link(prof, ctm, "profile")
        trn = self.add("transform", translation=[0.0, 0.0, round(z, 3)],
                       rotation=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
        self.link(ctm, trn)
        return trn

    def finish(self, parts, smooth=False):
        join = self.add("join")
        for pid in parts:
            self.link(pid, join)
        tail = join
        if smooth:
            ss = self.add("shade_smooth", shade_smooth=True)
            self.link(join, ss)
            tail = ss
        out = self.add("output")
        self.link(tail, out)
        return lower({"v": "gnir1", "family": self.family,
                      "nodes": self.nodes, "edges": self.edges})

