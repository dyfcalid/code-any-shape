# GeoFunc word reference (GeoFunc 1.1, spelling gf4, profiles gf-1 and gf-1-bpy52, registry 1.0)

A program is Python text that imports nothing, defines `def geometry():` and returns a `Mesh` or `Group` built from `gf` words. Its names: gf, math, np, random, itertools, mathutils, Vector, Matrix, Euler, bmesh (`bmesh` inside a `gf.island` function), Python's builtins and the names it binds. Units: lengths are plain numbers, angles radians, Z is up, right-handed.

Conventions: dimensions are positional, options are keywords and an option at its default is omitted. `at=` / `rotation=` / `scale=` place a result: scale, then rotate (XYZ Euler), then translate; a rotation of whole quarter turns is exact. On box / cylinder / cone / sphere / torus / hole, `at=[p1, p2, ...]` builds one copy per point (joined, no boolean). Profiles lie in the plane z = 0: closed loops, inner loops are holes (even-odd). `tag=name` names the faces a construct call makes, for `gf.sel.tag`. `None` is the empty group. Immediate words return Python values; every other word returns a lazy value realised when `geometry()` returns. A word that cannot build its shape exactly raises a refusal (`refuse:<word>(<reason>)`) instead of approximating.

## 2-D profiles

- `gf.line(p0, p1, *, tag=None)` -> Profile: the straight segment from p0 to p1
- `gf.arc(r, start, sweep, *, at=(0, 0), tag=None)` -> Profile: the arc of radius r about at from angle start through sweep (counter-clockwise for sweep > 0), sampled at ceil(|sweep| / 2pi * 64) points (4 to 64)
- `gf.circle(r, *, at=(0, 0), segments=64, tag=None)` -> Profile: the closed regular polygon of `segments` vertices on the circle of radius r about at, first vertex at angle 0
- `gf.rect(w, h, *, at=(0, 0), radius=0, angle=0, tag=None)` -> Profile: the w x h rectangle centred on at, turned by angle; radius > 0 rounds the corners with quarter arcs
- `gf.polygon(points, *, tag=None)` -> Profile: the closed polygon through the points, in order
- `gf.superellipse(w, h, *, exponent=2.6, segments=48, at=(0, 0), tag=None)` -> Profile: the closed polygon of `segments` points on |x / (w/2)|^e + |y / (h/2)|^e = 1 about at
- `gf.ellipse(rx, ry, *, at=(0, 0), angle=0, start=None, sweep=None, tag=None)` -> Profile: the ellipse of semi-axes rx, ry about at turned by angle; start / sweep give the elliptic arc (eccentric anomaly)
- `gf.spline(points, *, closed=False, start_tangent=None, end_tangent=None, param='centripetal', span=None, tag=None)` -> Profile: the cubic interpolating spline through the points (closed: periodic); 3-D points give a Path
- `gf.text(s, size, *, at=(0, 0), angle=0, font='bfont', align='center', tag=None)` -> Profile: the glyph outlines of one line of text, em height = size, baseline on y = 0, from a pinned font
- `gf.round_corners(curve, r, *, segments=8, mode='radius')` -> Profile: every corner of the curve filleted with radius r, `segments` points per corner (mode='offset': a curve object's corners bevelled)
- `gf.offset2d(profile, d, *, join='round', d2=None)` -> Profile: the exact offset of a line / arc profile by d (closed: grown, d < 0 shrinks; open: the band from d to d2); a topology change is refused
- `gf.union2d(a, b)` -> Profile: the union of two regions, as a normalised polygon profile
- `gf.cut2d(a, b)` -> Profile: region a minus region b, as a normalised polygon profile
- `gf.intersect2d(a, b)` -> Profile: the intersection of two regions, as a normalised polygon profile
- `gf.buffer2d(region, d)` -> Profile: the exact mitre buffer of a region by d (d < 0 shrinks); merges and vanishing parts resolved

## 3-D paths

- `gf.bezier(points, *, handles='V', radius=None, closed=False, resolution=None, at=None, rotation=None, scale=None, offset=None)` -> Path: a Blender Bezier spline curve object through the points; handles: one code for all or one per handle side (V vector, A auto, L aligned, F free: positions interleaved); resolution default 24
- `gf.qbezier(p0, p1, p2, *, segments=12)` -> Path: the quadratic Bezier path p0, p1, p2 sampled at `segments` + 1 points
- `gf.helix(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0))` -> Path: the helix of radius r (to r_end), pitch per turn, `turns` turns, `segments` points per turn, first point (r, 0, 0), right-handed unless lefthand
- `gf.spiral(r=0.5, dz=0.5, turns=5, *, direction='COUNTER_CLOCKWISE', at=(0, 0, 0), rotation=(0, 0, 0))` -> Path: a spiral curve object, 12 points a turn: radius r, rise dz per turn, `turns` (whole) turns (deprecated; new programs write gf.helix)

## Profile to shape

- `gf.solid(profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, twist_angle=0, join='round', tag=None)` -> Mesh: the region of the profiles (inner loops are holes) extruded along the frame's +Z from base to base + depth; draft tapers the walls, twist_angle twists the section
- `gf.lathe(profile, *, angle=2 * math.pi, axis='Z', radius=None, at=(0, 0, 0), rotation=(0, 0, 0), segments=64, tag=None)` -> Mesh: the profile revolved about the axis through `angle` with `segments` per full turn: (r, z) points, profile pieces (radius= required) or a curve object; faces outward
- `gf.sweep(path, profile, *, caps=False, frame=None, tilt=0, corner=None, tag=None)` -> Mesh: the profile moved along the path (Curve to Mesh, a curve-object sweep, or the frame-law sweep when frame / corner / tilt is written)
- `gf.tube(path, r=None, *, segments=16, caps=True, closed=False, samples=12, interp='catmull_rom', corner='fillet', corner_radius=0, corner_segments=8, profile=None, up=(0, 0, 1), tag=None)` -> Mesh: a tube of radius r (a number, one per point, or fn(t)) along a smooth curve through the points (interp='linear': the polyline, corners rounded by corner_radius)
- `gf.loft(sections, *, caps=False, smooth=False, samples=8, cuts=0, smoothness=0, shape=0, interp='SURFACE', flip=False, ruled=False, tag=None)` -> Mesh: the surface through the sections: bridged (cuts / smoothness / shape / interp / flip), ruled (straight rulings) or smooth (B-spline rulings, `samples` rows per gap)
- `gf.fill(profile, *, tag=None)` -> Mesh: the planar faces of a closed profile (even-odd holes); a list of 3-D point loops fills each loop
- `gf.fill_grid(loop, *, span=None, tag=None)` -> Mesh: the grid fill of one closed loop (span: the grid's span)
- `gf.hole(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None)` -> Mesh: holes drilled into body along the frame's local -Z from the entry point(s) at: diameter d, depth (None: through), cbore=(D, h), csink=(D, angle), tip angle; all tools in one boolean

## Primitives

- `gf.box(size, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), tag=None)` -> Mesh: the block of full extents size centred on at
- `gf.cylinder(r, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)` -> Mesh: the cylinder of radius r (a `segments`-gon) and height h centred on at, axis +Z; along=(a, b): from a to b instead
- `gf.cone(r1, r2, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)` -> Mesh: the frustum of base radius r1 at `at` and top radius r2 at height h (0: a point); along=(a, b): r1 at a, r2 at b
- `gf.sphere(r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=32, rings=16, tag=None)` -> Mesh: the UV sphere of radius r: `segments` meridians, `rings` rings, centred on at
- `gf.icosphere(r, *, subdivisions=2, at=(0, 0, 0), tag=None)` -> Mesh: the icosphere of radius r with `subdivisions` (1 = the icosahedron), centred on at
- `gf.torus(R, r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=48, rings=12, tag=None)` -> Mesh: the torus of major radius R and minor radius r in the XY plane, centred on at
- `gf.grid(size, nu, nv, *, at=(0, 0, 0), rotation=(0, 0, 0), tag=None)` -> Mesh: the flat grid of nu x nv vertices spanning size = (sx, sy), centred, normal +Z
- `gf.mesh(V, F, *, edges=None, tag=None)` -> Mesh: the mesh of vertices V and faces F as written (edges=: an edge-only intermediate)
- `gf.circle_ring(r, *, segments=32, at=(0, 0, 0))` -> Mesh: the edge-only ring of `segments` vertices on the circle of radius r about at (an intermediate)
- `gf.isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None)` -> Mesh: the level set grid = level of a 3-D scalar grid (marching cubes; inside = grid > level)

## Placement, combination, repetition

- `gf.place(x, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), matrix=None)` -> Mesh: x scaled, then rotated (XYZ Euler), then translated; matrix= applies a 4 x 4 affine matrix
- `gf.assembly(parts)` -> Mesh: the parts joined without a boolean (None parts dropped; one part = the part itself)
- `gf.union(parts)` -> Mesh: the exact boolean union of the parts
- `gf.cut(body, tools, *, self_intersection=False, hole_tolerant=False)` -> Mesh: body minus every tool, one exact boolean
- `gf.intersect(parts, *, self_intersection=False, hole_tolerant=False)` -> Mesh: the exact boolean intersection of the parts
- `gf.hull(parts)` -> Mesh: the convex hull of the parts
- `gf.weld(x, distance=1e-06)` -> Mesh: vertices closer than `distance` merged
- `gf.flip(x)` -> Mesh: every face reversed
- `gf.mirror(x, *, plane='X', keep=True, merge=None)` -> Mesh: x mirrored in the world plane of `plane` through the origin: with the original (keep=True; merge: the weld distance) or alone (keep=False)
- `gf.array(x, count, step)` -> Mesh: count copies, copy i moved by i * step
- `gf.polar(x, count, *, axis='Z', angle=2 * math.pi, center=(0, 0, 0))` -> Group: count copies turned about the axis through center: angle / count apart (a full turn) or angle / (count - 1) (a partial turn)
- `gf.instances(item, *, at=None, rotation=(0, 0, 0), scale=(1, 1, 1))` -> Mesh: one copy of item at every point of the at= points (a point mesh), rotated and scaled
- `gf.scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal')` -> Mesh: copies of item at random points on the surface's faces (density per unit area, seed= required), aligned to the normal or rotated

## Edges and shells

- `gf.fillet(x, r=None, *, edges=None, segments=8)` -> Mesh: the CAD fillet of radius r on the selected edges (None: every feature edge), `segments` per 90 degrees of turn
- `gf.bevel(x, w=None, *, edges=None, segments=8, pct=None)` -> Mesh: Blender's Bevel modifier of width w on the edges sharper than 30 degrees (edges=gf.sel.sharp(a): sharper than a), `segments` segments (pct=: width as a percentage)
- `gf.chamfer(x, d, *, edges=None)` -> Mesh: the CAD chamfer of distance d on the selected edges (None: every feature edge)
- `gf.shell(x, t, *, open=None)` -> Mesh: the CAD shell of wall t (t > 0 inside, t < 0 outside), the `open` faces removed
- `gf.thicken(x, t, *, offset=-1, even=False)` -> Mesh: a surface given thickness t (Solidify; offset -1: the side away from the normals; even: even thickness)

## Modifiers

- `gf.subsurf(x, levels, *, simple=False)` -> Mesh: Catmull-Clark subdivision, `levels` levels (simple: no smoothing)
- `gf.bend(x, angle, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` -> Mesh: Simple Deform BEND by angle about the frame's axis
- `gf.taper(x, factor, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` -> Mesh: Simple Deform TAPER by factor along the frame's axis
- `gf.twist(x, angle, *, axis='Z', at=(0, 0, 0))` -> Mesh: Simple Deform TWIST by angle about the frame's axis
- `gf.curve_deform(x, path, *, axis='POS_X', at=(0, 0, 0), rotation=(0, 0, 0))` -> Mesh: x deformed along the path object (Curve modifier, deform axis `axis`)
- `gf.remesh(x, voxel=None, *, mode='voxel', adaptivity=0, depth=4, remove_disconnected=True, preserve_volume=False)` -> Mesh: the voxel remesh at voxel size (mode='sharp' | 'smooth' | 'blocks': the octree remesh at depth)
- `gf.smooth(x, *, factor=0.5, iterations=1)` -> Mesh: Laplacian smoothing (Smooth modifier) by factor, `iterations` times
- `gf.displace(x, tex, strength, *, direction='normal', midlevel=0.5)` -> Mesh: every vertex moved by (texture - midlevel) * strength along its normal or an axis
- `gf.ripple(x, height, width, *, speed=0.25)` -> Mesh: the radial Wave modifier: height, width, speed, evaluated at frame 1
- `gf.blend(parts, *, voxel, radius)` -> Mesh: the smooth union of closed parts: their signed-distance union closed by a ball of radius `radius`, at voxel size `voxel`
- `gf.triangulate(x, *, quad='shortest_diagonal')` -> Mesh: every face triangulated (quads by `quad`, n-gons by Beauty)

## Mesh edits

- `gf.attr(x, name, value, *, domain='point')` -> Mesh: a named attribute stored on every element of `domain`
- `gf.delete(x, sel, *, domain=None, mode='all')` -> Mesh: the selected elements deleted (mode 'all' | 'edge_face' | 'only_face')
- `gf.extrude(x, sel, offset, *, direction='normal', individual=False, domain=None)` -> Mesh: the selected faces / edges / points extruded by offset along their normal or a direction
- `gf.bisect(x, plane_at, normal, *, keep='+', fill=False)` -> Mesh: x cut by the plane through plane_at with `normal`, keeping one side ('+', '-') or both; fill caps the cut
- `gf.subdivide(x, cuts, *, edges=None)` -> Mesh: the selected edges (None: all) cut `cuts` times, faces grid-filled
- `gf.bridge(a, b, *, segments=1)` -> Mesh: the one open boundary of a joined to the one open boundary of b, `segments` straight bands
- `gf.parts(x)` -> list: the connected parts of x as a list, sorted by their bounding-box min corner (immediate)
- `gf.orient(x)` -> Mesh: every connected part's faces wound consistently and outward

## Queries

- `gf.bounds(x)` -> (lo, hi): the world axis-aligned bounding box of x as two (3,) arrays (immediate)
- `gf.count(x)` -> int: the number of points of x (immediate)
- `gf.distance2d(a, b)` -> float: the distance between two regions, 0 when they meet (immediate)
- `gf.loops2d(region)` -> list: the normalised region as data: [[outer, hole, ...], ...] (immediate)

## Fields and geometry nodes

- `gf.deform(x, fn)` -> Mesh: every point moved to fn(p), fn over a position field
- `gf.noise(*, scale=5, detail=2, roughness=0.5, distortion=0, seed=None)` -> Tex: a noise texture recipe for gf.displace (seed=k: 4-D noise in object units)
- `gf.tex.<kind>(...)` -> Tex: a legacy texture recipe for gf.displace: gf.tex.<kind>(...)
  kinds: `blend`, `clouds`, `distorted_noise`, `magic`, `marble`, `musgrave`, `stucci`, `voronoi`, `wood`
- `gf.gn.<module>.<node>(...)` -> ProcNode: Blender geometry nodes by their generated bindings: gf.gn.<module>.<node>(...), @gf.gn.fn helpers

## Escapes

- `gf.vertices(x)` -> ndarray: x's vertex positions as an (n, 3) float array, in x's own order (immediate)
- `gf.with_vertices(x, V)` -> Mesh: x with the same topology and new positions V
- `gf.raycast(x, origins, dirs, *, length=100)` -> (hit, loc, normal): (hit, location, normal) of rays against x's surface (immediate)
- `gf.island(x, fn, *, read=False)` -> Mesh: fn(bm) run on a bmesh copy of x; the result in canonical element order (read=True: fn's return value, x unchanged)
- `gf.modify(x, TYPE, **params)` -> Mesh: one Blender modifier of a listed TYPE with the listed keywords, applied to a world-frame copy of x

## Selectors (`Sel`, for fillet / bevel / chamfer / shell / delete / extrude / subdivide)

- `gf.sel.all()`: every element of the consuming word's domain
- `gf.sel.tag(name)`: the faces a construct call named with tag=name
- `gf.sel.role(name)`: the faces of a construction role (solid top / bottom / side, lathe side / cap, sweep side / start / end, box +X ... -Z)
- `gf.sel.seam(a=None, b=None)`: the edges a boolean made where operands met (a, b: between the parts tagged a and b)
- `gf.sel.between(a, b)`: the common edges of the faces tagged a and b
- `gf.sel.parallel(axis)`: straight edges / planar faces parallel to the axis
- `gf.sel.perpendicular(axis)`: straight edges / planar faces perpendicular to the axis
- `gf.sel.normal(axis)`: planar faces whose normal is the signed axis
- `gf.sel.extreme(axis)`: the elements farthest along the signed axis
- `gf.sel.sharp(angle)`: edges whose angle exceeds `angle`
- `gf.sel.circular()`: edges on a circle: from circle / arc profile pieces or a cylinder / cone / lathe circumference
- `gf.sel.edges_of(face_sel)`: every edge of the selected faces
- `gf.sel.where(fn)`: the elements for which fn(p) is true (p.x / p.y / p.z / p.center, p.length on edges, p.area on faces)
- combine with `&` (both), `|` (either), `-` (difference)

Reserved (implemented, not part of this reference): keywords `arc.closed`, `bevel.group`, `bevel.invert`, `bezier.local`, `bridge.twist`, `bridge.merge`, `chamfer.d2`, `chamfer.face`, `count.domain`, `displace.coords`, `fill.mode`, `fillet.pct`, `fillet.group`, `fillet.invert`, `instances.path`, `loft.twist`, `loft.profile_shape`, `loft.spine`, `noise.lacunarity`, `noise.dims`, `noise.w`, `noise.type`, `noise.normalize`, `rect.closed`, `ripple.narrowness`, `ripple.time`, `sweep.radius`, `thicken.rim`, `twist.rotation`, `union.self_intersection`, `union.hole_tolerant`; names `scale_elements`, `sel.boundary`, `sel.grow`, `sel.loose`.

