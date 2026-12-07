"""Sketch-and-extrude vocabulary for ProcFunc targets.

This module is the boilerplate, so the program can say what the model IS:

    prof = [cad.line((0, 0), (1, 0)), cad.arc(0.5, 0.0, math.pi, at=(0.5, 0))]
    body = cad.solid(prof, depth=0.2, at=(0, 0, -0.1))
    return cad.cut(body, cad.solid(hole, depth=0.4))

Every helper emits EXACTLY the nodes the GN-IR CAD lowering emits for the
same feature, so a program written with it is geometrically identical to the
GN-IR route -- the two Blender facts that idiom encodes (`extrude_mesh.offset`
must be a linked field; `extrude_mesh(FACES)` needs a `flip_faces` base cap)
live here now.

Runs under Blender's bundled Python next to `procfunc`; no repo imports (but the registry's constants).
"""
from . import registry as _R

WELD = _R.WELD           # the registry's ONE definition (2.0e-4, the same literal).  Merge distance,
#                          canon1-normalised units.  Was 1e-5:
                         # the emitter prints coordinates to four significant
                         # digits, so two
                         # printed endpoints of one seam can sit ~1.5e-4 apart;
                         # 4.3 % of the CAD family opened up at 1e-5
CIRCLE_RES = 64
ARC_RES_FULL = 64        # points a full turn would get; arcs scale by sweep
MIN_ARC_RES = 4
EXACT_QUARTER_TURNS = True   # `transform`: whole quarter turns as an exact signed permutation
REVOLVE_EXACT_ENDS = True    # `revolve`: a partial sweep's end profiles exactly at 0 and `angle`
REVOLVE_END_OVERSHOOT = 1e-4  # radians each end of a partial sweep reaches past 0 / `angle` (see `revolve`)


def _pf():
    from . import _core as pf
    return pf


# ------------------------------------------------------------- sketch ---
def line(p0, p1):
    """A straight sketch segment, in the sketch's own 2-D frame."""
    return _pf().nodes.geo.curve_line(start=(p0[0], p0[1], 0.0), end=(p1[0], p1[1], 0.0))


def polygon(points):
    """A closed line-only profile: `[line(p0, p1), line(p1, p2), ..., line(pn, p0)]`
    written once as its corners.  Pure expansion."""
    pts = list(points)
    return [line(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def rounded_rect(width, depth, radius, at=(0.0, 0.0)):
    """A rectangle of `width` x `depth` centred on `at` with corner radius `radius`: four lines and four quarter arcs, the CAD sketch idiom ('s `rounded_rect_profile`)."""
    import math
    hw, hd, r = width / 2.0, depth / 2.0, radius
    cx, cy = at[0], at[1]
    if r <= 0:
        return polygon([(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)])
    return [
        line((cx - hw + r, cy - hd), (cx + hw - r, cy - hd)),
        arc(r, -math.pi / 2, math.pi / 2, at=(cx + hw - r, cy - hd + r)),
        line((cx + hw, cy - hd + r), (cx + hw, cy + hd - r)),
        arc(r, 0.0, math.pi / 2, at=(cx + hw - r, cy + hd - r)),
        line((cx + hw - r, cy + hd), (cx - hw + r, cy + hd)),
        arc(r, math.pi / 2, math.pi / 2, at=(cx - hw + r, cy + hd - r)),
        line((cx - hw, cy + hd - r), (cx - hw, cy - hd + r)),
        arc(r, math.pi, math.pi / 2, at=(cx - hw + r, cy - hd + r)),
    ]


def superellipse(width, height, exponent=2.6, segments=48, at=(0.0, 0.0)):
    """|x/a|^n + |y/b|^n = 1 with a = width / 2, b = height / 2, as a closed polygon of `segments` corners (exponent 2 is an ellipse"""
    import math
    a, b = width / 2.0, height / 2.0
    pts = []
    for i in range(segments):
        t = 2.0 * math.pi * i / segments
        c, s_ = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** (2.0 / exponent), c)
        y = b * math.copysign(abs(s_) ** (2.0 / exponent), s_)
        pts.append((at[0] + x, at[1] + y))
    return polygon(pts)


def circle(radius, at=(0.0, 0.0), resolution=CIRCLE_RES):
    c = _pf().nodes.geo.curve_circle(resolution=resolution, radius=radius)
    return _at(c, at)


def arc(radius, start_angle, sweep_angle, at=(0.0, 0.0), resolution=None):
    """Blender's RADIUS-mode arc: counter-clockwise from +X about the origin."""
    import math
    if resolution is None:
        resolution = max(MIN_ARC_RES, min(ARC_RES_FULL,
                                          int(math.ceil(abs(sweep_angle) / (2 * math.pi) * ARC_RES_FULL))))
    a = _pf().nodes.geo.curve_arc(resolution=resolution, radius=radius,
                                  start_angle=start_angle, sweep_angle=sweep_angle,
                                  connect_center=False, invert_arc=False)
    return _at(a, at)


_COS4 = (1, 0, -1, 0)
_SIN4 = (0, 1, 0, -1)


def quarter_turns(rotation, tol=1e-6):
    """(kx, ky, kz) mod 4 when every XYZ Euler angle is a whole number of quarter turns (within `tol`
    radians: `math.pi / 2` and its float32 image both qualify, a printed `1.571` does not), else None."""
    import math
    out = []
    for v in rotation:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
        k = round(v / (math.pi / 2))
        if abs(v - k * math.pi / 2) > tol:
            return None
        out.append(int(k) % 4)
    return tuple(out)


def quarter_turn_matrix(ks):
    """Blender's XYZ Euler (X first, then Y, then Z: R = Rz Ry Rx) of quarter turns, in integers."""
    (cx, sx), (cy, sy), (cz, sz) = ((_COS4[k], _SIN4[k]) for k in ks)
    rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))

    def mul(a, b):
        return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
    return mul(rz, mul(ry, rx))


def transform(geom, translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    """Transform Geometry (scale, then rotate, then translate).  A rotation of whole quarter turns is
    applied as an exact signed permutation (Matrix mode): the Components mode builds its matrix from
    float32 sin / cos (cos(pi / 2) = -4.4e-8), so a face that should stay coplanar with an unrotated one
    ends up 1e-8 off and the EXACT boolean mis-classifies it (empty / non-manifold results)."""
    geo = _pf().nodes.geo
    ks = quarter_turns(rotation) if EXACT_QUARTER_TURNS else None
    nums = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in tuple(translation) + tuple(scale))
    if ks is None or ks == (0, 0, 0) or not nums:
        return geo.transform(geometry=geom, translation=tuple(translation), rotation=tuple(rotation),
                             scale=tuple(scale))
    r = quarter_turn_matrix(ks)
    m = [[r[i][j] * float(scale[j]) for j in range(3)] + [float(translation[i])] for i in range(3)]
    mat = _pf().nodes.func.combine_matrix(**{f"column_{j + 1}_row_{i + 1}": float(m[i][j])
                                             for i in range(3) for j in range(4)})
    return geo.transform_by_matrix(geometry=geom, matrix=mat)


def _at(geom, c):
    if abs(c[0]) < 1e-9 and abs(c[1]) < 1e-9:
        return geom
    return _pf().nodes.geo.transform(geometry=geom, translation=(c[0], c[1], 0.0))


def loops(segments):
    """A profile as a flat list of curves.  A profile may nest: `polygon()` returns
    the list of its lines, and `[pf.shape.polygon(outline), pf.shape.circle(0.1)]` spells the outline
    as ONE element like the circle next to it -- no `*` splice.
    Flattening keeps the order, so `[*polygon(a), circle]` and `[polygon(a), circle]` give the same
    join_geometry input."""
    out = []
    for s in list(segments):
        if isinstance(s, (list, tuple)):
            out.extend(loops(s))
        else:
            out.append(s)
    return out


def face(segments, mode="N-gons"):
    """Sketch segments -> one filled face.  A single `fill_curve` handles the
    outer loop, its holes and disjoint profiles together."""
    geo = _pf().nodes.geo
    joined = geo.join_geometry(loops(segments))
    welded = geo.merge_by_distance(geometry=geo.curve_to_mesh(joined), distance=WELD, mode="All")
    return geo.fill_curve(curve=geo.mesh_to_curve(welded), mode=mode)


def prism(cap, depth):
    """Filled face -> closed solid of height `depth` along local +Z."""
    geo = _pf().nodes.geo
    offset = _pf().nodes.math.combine_xyz(z=depth)
    side = geo.extrude_mesh(mesh=cap, offset=offset, individual=False)
    return geo.merge_by_distance(geometry=geo.join_geometry([geo.flip_faces(cap), side.mesh]),
                                 distance=WELD, mode="All")


def solid(segments, depth, base=0.0, at=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), mode="N-gons"):
    """One extrude feature: profile -> prism -> placed on its sketch plane.

    `base` is the near extent (non-zero for symmetric / two-sided extrudes),
    `at` / `rotation` the sketch frame's origin and XYZ Euler.
    """
    geo = _pf().nodes.geo
    cap = face(segments, mode=mode)
    if abs(base) > 1e-9:
        cap = geo.transform(geometry=cap, translation=(0.0, 0.0, base))
    body = prism(cap, depth)
    if any(abs(v) > 1e-9 for v in tuple(at) + tuple(rotation)):
        body = transform(body, translation=tuple(at), rotation=tuple(rotation))
    return body


def revolve(segments, radius, angle=360.0, resolution=CIRCLE_RES):
    """    The caller supplies the profile already in the SWEEP frame (x - radius,
    -y): only an asymmetric profile can reveal that convention and it was
    measured, not guessed.
    """
    import math
    geo = _pf().nodes.geo
    welded = geo.merge_by_distance(geometry=geo.curve_to_mesh(geo.join_geometry(loops(segments))),
                                   distance=WELD, mode="All")
    profile = geo.mesh_to_curve(welded)
    full = abs(abs(angle) - 360.0) < 1e-6
    if full:
        path = geo.curve_circle(resolution=resolution, radius=radius)
    else:
        a = math.radians(angle)
        n_seg = max(2, int(math.ceil(resolution * abs(angle) / 360.0)))
        if REVOLVE_EXACT_ENDS:
            e = math.copysign(REVOLVE_END_OVERSHOOT, a)
            a0, a1 = -e, a + e
            s = (a1 - a0) / n_seg
            path = geo.curve_arc(resolution=n_seg + 2, radius=radius / math.cos(s / 2), start_angle=a0 - s / 2,
                                 sweep_angle=(a1 - a0) + s, connect_center=False, invert_arc=False)
            # (Set Position's Position is an implicit field: a constant must come in through a link)
            xyz = _pf().nodes.math.combine_xyz
            path = geo.set_position(path, position=xyz(x=radius * math.cos(a0), y=radius * math.sin(a0), z=0.0),
                                    selection=geo.curve_endpoint_selection(start_size=1, end_size=0))
            path = geo.set_position(path, position=xyz(x=radius * math.cos(a1), y=radius * math.sin(a1), z=0.0),
                                    selection=geo.curve_endpoint_selection(start_size=0, end_size=1))
        else:
            path = geo.curve_arc(resolution=n_seg + 1, radius=radius, start_angle=0.0,
                                 sweep_angle=a, connect_center=False, invert_arc=False)
    swept = geo.curve_to_mesh(curve=path, profile_curve=profile, fill_caps=not full)
    return geo.merge_by_distance(geometry=swept, distance=WELD, mode="All")


def lathe(points, angle=360.0, resolution=CIRCLE_RES, radius=None):
    """        revolve(polygon([(r - R, -z) for r, z in points]), R, angle, resolution)

    with R = `radius`, else the largest r (1.0 when that is 0).  On a full turn every meridian point
    lands at its own r whatever R is; a partial sweep's inner rings depend on R (the circumscribed
    path), so pass `radius` to reproduce one."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    r_max = max((r for r, _ in pts), default=0.0)
    R = float(radius) if radius is not None else (r_max if r_max > 0 else 1.0)
    return revolve(polygon([(r - R, -z) for r, z in pts]), R, angle=angle, resolution=resolution)


# ------------------------------------------------------------ boolean ---
def union(bodies, solver="EXACT"):
    bodies = list(bodies)
    if len(bodies) == 1:
        return bodies[0]
    return _pf().nodes.geo.mesh_boolean_union(mesh=bodies, solver=solver).mesh


def intersect(bodies, solver="EXACT"):
    bodies = list(bodies)
    if len(bodies) == 1:
        return bodies[0]
    return _pf().nodes.geo.mesh_boolean_intersect(mesh=bodies, solver=solver).mesh


def cut(body, tools, solver="EXACT"):
    """`body` minus every tool (Blender's Mesh 1 / Mesh 2 DIFFERENCE)."""
    geo = _pf().nodes.geo
    tools = list(tools) if isinstance(tools, (list, tuple)) else [tools]
    if not tools:
        return body
    # Mesh 2 is a MULTI-input socket: wire each tool separately.  Joining
    # them into one mesh first is not equivalent -- overlapping cutters make
    # a self-intersecting mesh and the EXACT solver gives a different result.
    b = tools[0] if len(tools) == 1 else tools
    # no fallback -- "join the tools first" is not the same boolean (the comment above); an
    # error of the multi-input boolean is the program's error
    return geo.mesh_boolean(a=body, b=b, solver=solver).mesh


COMBINE = {"union": union, "join": union, "new_body": union,
           "intersect": intersect}
