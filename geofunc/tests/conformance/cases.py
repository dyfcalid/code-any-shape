# SPDX-License-Identifier: Apache-2.0
"""The conformance cases of GeoFunc (docs/spec.md, "Conformance"): one table, pure data and standard-library math.

Case fields (``case()``):

  id, fam, words  identifier, family, the vocabulary names covered (``box``, ``sel.tag``, ``tex.blend``, ``gn`` ...)
  text            the program (``@@OUTSIDE@@`` / ``@@OUTSIDE_RW@@`` / ``@@OUTSIDE_READ@@``: paths outside the run's
                  output directory, filled in by the runner)
  since           the first geofunc version whose runtime meets ``exp`` (None: every version, the reference runtime
                  included); the runner skips a case newer than the geofunc under test unless asked
  change          the runtime change (an id of _runtime/CHANGES.json) that made the expectation hold
  tier            core (the language), reserved (a name the specification reserves), informative (the reference
                  runtime's behaviour where the specification leaves it open: recorded, compared, never required)
  compare         how the result is compared with its golden: h_geo (the same triangles), tol_equal_tris (the
                  specification's tolerance class: tol_equal and the same triangle count) or none
  seed_key / seed the sample's seed key / literal seed (default: seed key = the case id)
  namespace       strict (default) or permissive
  seq             cases of one seq run in that order in ONE worker process (the process-state tests)
"""
from __future__ import annotations

import math

PI = math.pi


def ngA(r, n):
    """area of the regular n-gon of circumradius r"""
    return 0.5 * n * r * r * math.sin(2 * PI / n)


def ngP(r, n):
    """its perimeter"""
    return 2 * n * r * math.sin(PI / n)


def frustum(h, a0, a1):
    return h / 3.0 * (a0 + a1 + math.sqrt(a0 * a1))


def uv_sphere(r, s, k):
    """(volume, area) of Blender's UV sphere polyhedron: s segments, k rings"""
    vol = area = 0.0
    for i in range(k):
        t0, t1 = i * PI / k, (i + 1) * PI / k
        r0, r1, dz = r * math.sin(t0), r * math.sin(t1), r * abs(math.cos(t0) - math.cos(t1))
        vol += frustum(dz, ngA(r0, s), ngA(r1, s))
        e0, e1 = 2 * r0 * math.sin(PI / s), 2 * r1 * math.sin(PI / s)
        a0, a1 = r0 * math.cos(PI / s), r1 * math.cos(PI / s)
        area += s * 0.5 * (e0 + e1) * math.hypot(dz, a0 - a1)
    return vol, area


def torus_vol(R, r, segments, rings):
    """volume of the torus polyhedron: the ring polygon (circumradius r, `rings` sides) swept round `segments` sides"""
    return segments * math.sin(2 * PI / segments) * R * ngA(r, rings)


def shoelace(pts):
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                     for i in range(len(pts)))


def G(expr):
    return f"def geometry():\n    return {expr}\n"


def P(*lines, head=""):
    return head + "def geometry():\n" + "".join("    " + ln + "\n" for ln in lines)


CP = ("def circle_points(r):\n    k = 4 / 3 * math.tan(math.pi / 8)\n"
      "    return [(r * (c - e * k * s), r * (s + e * k * c)) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)) "
      "for e in (-1, 0, 1)]\n\n")
BEZ = "gf.bezier(circle_points({r}), handles='F', closed=True, resolution=8{kw})"
BLOCK = "gf.box((1, .6, .25), at=(0, 0, .125))"
BX = "gf.box((1, .6, .4))"
CUP_T = "gf.delete(gf.cylinder(.3, .5, segments=12), gf.sel.normal('+Z'))"
CUP_B = "gf.delete(gf.cylinder(.3, .5, segments=12, at=(0, 0, 1.2)), gf.sel.normal('-Z'))"
HALF = [(.05, 0), (.5, 0), (.5, .2), (.2, .5), (.05, .5)]
OCTA = "[[[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]]]"
A64 = ngA(1.0, 64)          # 3.13654849...: the unit 64-gon (gf.circle / gf.cylinder / gf.hole default)

CASES = []


def case(cid, fam, words, text, exp=None, note="", *, since=None, change=None, tier="core", compare="h_geo",
         seed_key=None, seed=None, namespace="strict", seq=None):
    CASES.append({"id": cid, "fam": fam, "words": list(words), "text": text, "exp": dict(exp or {}), "note": note,
                  "since": since, "change": change, "tier": tier, "compare": compare, "seed_key": seed_key,
                  "seed": seed, "namespace": namespace, "seq": seq})



# ============================================================================================== primitives
case("prim.box", "prim", ["box"], G("gf.box((1, .6, .4), at=(0, 0, .2))"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .4], vol=.24, area=2.48, n_pos=8, n_tris=12, closed=True, comp=1, genus=0,
          ops=["box@v0"]), "size = full extents centred on at")
case("prim.box_rot_quarter", "prim", ["box"], G("gf.box((1, .6, .4), rotation=(0, 0, math.pi / 2))"),
     dict(bbox=[-.3, -.5, -.2, .3, .5, .2], bbox_tol=1e-7, vol=.24, n_pos=8, closed=True),
     "a quarter turn is an exact signed permutation")
case("prim.box_scale", "prim", ["box"], G("gf.box((1, 1, 1), scale=(1, 2, .5))"),
     dict(bbox=[-.5, -1, -.25, .5, 1, .25], vol=1.0, n_pos=8, closed=True))
case("prim.box_at_list", "prim", ["box"], G("gf.box((.2, .2, .2), at=[(-.4, 0, 0), (.4, 0, 0)])"),
     dict(bbox=[-.5, -.1, -.1, .5, .1, .1], vol=.016, n_pos=16, n_tris=24, comp=2, closed=True),
     "at=[p1, p2]: one part per position, joined without a boolean")
case("prim.box_at_list_quarter", "prim", ["box"],
     G("gf.box((.2, .1, .1), at=[(-.4, 0, 0), (.4, 0, 0)], rotation=(0, 0, math.pi / 2))"),
     dict(bbox=[-.45, -.1, -.05, .45, .1, .05], bbox_tol=1e-7, vol=.004, vol_rtol=1e-6, comp=2, closed=True),
     "a position list with a quarter turn: each listed part is placed at its own point on the exact quarter-turn route "
     "(spec 7.2, 10.4; the corners are the float32 values of the exact ones)")
case("prim.box_at_point_list", "prim", ["box"], G("gf.box((.2, .2, .2), at=[.4, 0, 0])"),
     dict(ok=False, err="TypeError"),
     "on box / cylinder / cone / sphere a list is a position list: one point written as a list of numbers raises",
     tier="informative")
case("prim.cylinder", "prim", ["cylinder"], G("gf.cylinder(.3, 1, at=(0, 0, .5), segments=32)"),
     dict(bbox=[-.3, -.3, 0, .3, .3, 1], vol=ngA(.3, 32), area=2 * ngA(.3, 32) + ngP(.3, 32), n_pos=64, n_tris=124,
          closed=True, genus=0), "inscribed n-gon of circumradius r, centred on at")
case("prim.cylinder_at_list", "prim", ["cylinder"], G("gf.cylinder(.1, .2, at=[(-.3, 0, 0), (.3, 0, 0)], segments=16)"),
     dict(vol=2 * ngA(.1, 16) * .2, vol_rtol=1e-5, comp=2, n_pos=64, closed=True))
case("prim.cylinder_along", "prim", ["cylinder"], G("gf.cylinder(.1, along=((0, 0, 0), (0, 0, 1)), segments=16)"),
     dict(bbox=[-.1, -.1, 0, .1, .1, 1], bbox_tol=2e-3, vol=ngA(.1, 16), n_pos=32, closed=True),
     "along=(a, b): the axis from a to b; the roll of the polygon is Curve to Mesh's")
case("prim.cylinder_no_h", "prim", ["cylinder"], G("gf.cylinder(.3)"), dict(ok=False, err="TypeError"),
     "h is required unless along= is given")
case("prim.cone_frustum", "prim", ["cone"], G("gf.cone(.4, .2, .6, at=(0, 0, .1), segments=32)"),
     dict(bbox=[-.4, -.4, .1, .4, .4, .7], vol=frustum(.6, ngA(.4, 32), ngA(.2, 32)), n_pos=64, closed=True),
     "the BASE (radius r1) is at `at` (cylinder: the centre)")
case("prim.cone_apex", "prim", ["cone"], G("gf.cone(.4, 0, .6, segments=32)"),
     dict(bbox=[-.4, -.4, 0, .4, .4, .6], vol=ngA(.4, 32) * .6 / 3, n_pos=33, n_tris=62, closed=True))
case("prim.cone_vs_cylinder_at", "prim", ["cone", "cylinder", "assembly"],
     G("gf.assembly([gf.cylinder(.2, .4, segments=16), gf.cone(.2, .2, .4, at=(1, 0, 0), segments=16)])"),
     dict(bbox=[-.2, -.2, -.2, 1.2, .2, .4], vol=2 * ngA(.2, 16) * .4, comp=2, closed=True),
     "the same solid written with the two words sits half a height apart")
case("prim.cone_at_list", "prim", ["cone"], G("gf.cone(.1, .05, .2, at=[(-.3, 0, 0), (.3, 0, 0)], segments=16)"),
     dict(vol=2 * frustum(.2, ngA(.1, 16), ngA(.05, 16)), vol_rtol=1e-5, comp=2, closed=True,
          bbox=[-.4, -.1, 0, .4, .1, .2], bbox_tol=1e-6))
case("prim.cone_along", "prim", ["cone"], G("gf.cone(.2, .1, along=((0, 0, 0), (0, 0, .5)), segments=16)"),
     dict(bbox=[-.2, -.2, 0, .2, .2, .5], bbox_tol=5e-3, vol=frustum(.5, ngA(.2, 16), ngA(.1, 16)), n_pos=32,
          closed=True), "r1 at a, r2 at b")
case("prim.sphere", "prim", ["sphere"], G("gf.sphere(.5, segments=16, rings=8)"),
     dict(bbox=[-.5, -.5, -.5, .5, .5, .5], vol=uv_sphere(.5, 16, 8)[0], area=uv_sphere(.5, 16, 8)[1],
          vol_rtol=1e-5, area_rtol=1e-5, n_pos=114, n_tris=224, closed=True, genus=0), "UV sphere")
case("prim.sphere_scale", "prim", ["sphere"], G("gf.sphere(.2, scale=(1, 1, 2), segments=16, rings=8)"),
     dict(bbox=[-.2, -.2, -.4, .2, .2, .4], vol=2 * uv_sphere(.2, 16, 8)[0], vol_rtol=1e-5, n_pos=114, closed=True))
case("prim.sphere_at_list", "prim", ["sphere"], G("gf.sphere(.1, at=[(-.3, 0, 0), (.3, 0, 0)], segments=8, rings=4)"),
     dict(vol=2 * uv_sphere(.1, 8, 4)[0], vol_rtol=1e-5, comp=2, closed=True))
case("prim.icosphere1", "prim", ["icosphere"], G("gf.icosphere(.5, subdivisions=1)"),
     dict(vol=(5 / 12) * (3 + math.sqrt(5)) * (4 * .5 / math.sqrt(10 + 2 * math.sqrt(5))) ** 3, vol_rtol=5e-5,
          area=5 * math.sqrt(3) * (4 * .5 / math.sqrt(10 + 2 * math.sqrt(5))) ** 2, area_rtol=5e-5,
          n_pos=12, n_tris=20, closed=True), "subdivisions=1 = the icosahedron of circumradius r")
case("prim.icosphere2", "prim", ["icosphere"], G("gf.icosphere(.5, subdivisions=2, at=(1, 0, 0))"),
     dict(n_pos=42, n_tris=80, closed=True, vol_range=(.40, .5236), bbox_lo=[.5, -.5, -.5], bbox_hi=[1.5, .5, .5],
          bbox_tol=3e-2))
case("prim.torus", "prim", ["torus"], G("gf.torus(.4, .1, segments=24, rings=8)"),
     dict(bbox=[-.5, -.5, -.1, .5, .5, .1], vol=torus_vol(.4, .1, 24, 8), vol_rtol=1e-5,
          n_pos=192, n_tris=384, closed=True, genus=1), "a circle swept round a circle; faces outward")
case("prim.torus_at_list", "prim", ["torus"],
     G("gf.torus(.2, .05, at=[(-.5, 0, 0), (.5, 0, 0)], segments=16, rings=8)"),
     dict(vol=2 * torus_vol(.2, .05, 16, 8), vol_rtol=1e-5, comp=2, closed=True, n_pos=256,
          bbox=[-.75, -.25, -.05, .75, .25, .05], bbox_tol=1e-6, events=["torus:at_list"]),
     "a position list on torus: one torus per position (an earlier runtime built the first only)")
case("prim.torus_at_point_list", "prim", ["torus"], G("gf.torus(.2, .05, at=[.5, 0, 0], segments=16, rings=8)"),
     dict(vol=torus_vol(.2, .05, 16, 8), vol_rtol=1e-5, comp=1, closed=True, bbox=[.25, -.25, -.05, .75, .25, .05],
          bbox_tol=1e-6), "one point written as a list of three numbers stays one point")
case("prim.grid", "prim", ["grid"], G("gf.grid((1, .5), 5, 3)"),
     dict(bbox=[-.5, -.25, 0, .5, .25, 0], area=.5, n_pos=15, n_tris=16, closed=False, boundary=12, varea_z=1),
     "nu x nv VERTICES, normal +Z")
case("prim.mesh_tetra", "prim", ["mesh"],
     G("gf.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])"),
     dict(bbox=[0, 0, 0, 1, 1, 1], vol=1 / 6, area=1.5 + math.sqrt(3) / 2, n_pos=4, n_tris=4, closed=True))
case("prim.circle_ring_extrude", "prim", ["circle_ring", "extrude", "sel.all"],
     G("gf.extrude(gf.circle_ring(.5, segments=16), gf.sel.all(), .3, direction='Z', domain='edge')"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .3], area=ngP(.5, 16) * .3, n_pos=32, n_tris=32, closed=False, boundary=32),
     "an edge-only ring as an intermediate: extruded edges = the wall of a 16-gon")
case("prim.isosurface_octa", "prim", ["isosurface"],
     G(f"gf.isosurface({OCTA}, .5, spacing=(.2, .2, .2), origin=(-.2, -.2, -.2))"),
     dict(bbox=[-.1, -.1, -.1, .1, .1, .1], vol=4 / 3 * .001, area=math.sqrt(3) * .04, n_pos=6, n_tris=8,
          closed=True, genus=0), "one inside sample: the octahedron of the six edge midpoints, normals outward")
case("prim.isosurface_ball", "prim", ["isosurface"],
     P("g = np.fromfunction(lambda i, j, k: 10.24 - ((i - 4) ** 2 + (j - 4) ** 2 + (k - 4) ** 2), (9, 9, 9))",
       "return gf.isosurface(g, 0, spacing=(.1, .1, .1), origin=(-.4, -.4, -.4))"),
     dict(closed=True, genus=0, comp=1, vol_range=(.90 * 4 / 3 * PI * .32 ** 3, 1.0 * 4 / 3 * PI * .32 ** 3),
          bbox=[-(.3 + .124 / 7), -(.3 + .124 / 7), -(.3 + .124 / 7), .3 + .124 / 7, .3 + .124 / 7, .3 + .124 / 7],
          bbox_tol=1e-6), "on an axis the vertex is the linear interpolation between samples")

# ============================================================================================== profiles
case("prof.rect", "prof", ["rect", "solid"], G("gf.solid([gf.rect(.9, .6)], .3)"),
     dict(bbox=[-.45, -.3, 0, .45, .3, .3], vol=.162, n_pos=8, n_tris=12, closed=True,
          ops=["solid@v1[v0]", "rect@v0"]), "solid: the sketch plane z = 0 extruded to z = depth")
case("prof.rect_at_angle", "prof", ["rect", "solid"],
     G("gf.solid([gf.rect(.4, .2, at=(.1, .2), angle=math.pi / 2)], .1)"),
     dict(bbox=[0, 0, 0, .2, .4, .1], bbox_tol=1e-6, vol=.008, n_pos=8, closed=True),
     "angle turns the rectangle about its centre, then at")
case("prof.rect_radius", "prof", ["rect", "solid"], G("gf.solid([gf.rect(.9, .5, radius=.1)], .15)"),
     dict(bbox=[-.45, -.25, 0, .45, .25, .15], vol=(.45 - .04 + 4 * 8 * .01 * math.sin(PI / 32)) * .15,
          vol_rtol=2e-3, closed=True), "four lines + four quarter arcs")
case("prof.circle32", "prof", ["circle", "solid"], G("gf.solid([gf.circle(.5, segments=32)], .2)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .2], vol=ngA(.5, 32) * .2, n_pos=64, n_tris=124, closed=True))
case("prof.circle_at", "prof", ["circle", "solid"], G("gf.solid([gf.circle(.25, at=(.3, -.2))], .1)"),
     dict(bbox=[.05, -.45, 0, .55, .05, .1], vol=A64 * .0625 * .1, n_pos=128, closed=True), "default 64 segments")
case("prof.polygon_hole", "prof", ["polygon", "circle", "solid"],
     G("gf.solid([gf.polygon([(-.5, -.3), (.5, -.3), (.5, .3), (-.5, .3)]), gf.circle(.1)], .2)"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .2], vol=(.6 - A64 * .01) * .2, n_pos=136, closed=True, genus=1),
     "an inner loop is a hole (even-odd)")
case("prof.line_rect", "prof", ["line", "solid"],
     G("gf.solid([gf.line((0, 0), (1, 0)), gf.line((1, 0), (1, .5)), gf.line((1, .5), (0, .5)), "
       "gf.line((0, .5), (0, 0))], .2)"),
     dict(bbox=[0, 0, 0, 1, .5, .2], vol=.1, n_pos=8, closed=True))
case("prof.arc_half", "prof", ["arc", "line", "solid"],
     G("gf.solid([gf.arc(.5, 0, math.pi), gf.line((-.5, 0), (.5, 0))], .1)"),
     dict(vol=.5 * 31 * .25 * math.sin(PI / 31) * .1, vol_rtol=2e-3, closed=True, bbox_lo=[-.5, 0, 0],
          bbox_hi=[.5, .5, .1], bbox_tol=1e-3), "arc resolution ceil(|sweep| / 2 pi x 64) points")
case("prof.ellipse", "prof", ["ellipse", "solid"], G("gf.solid([gf.ellipse(.5, .3)], .1)"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .1], bbox_tol=1e-3, vol=PI * .15 * .1, vol_rtol=1e-2, closed=True))
case("prof.superellipse2", "prof", ["superellipse", "solid"],
     G("gf.solid([gf.superellipse(1, .6, exponent=2, segments=48)], .1)"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .1], vol=24 * .5 * .3 * math.sin(2 * PI / 48) * .1, vol_rtol=1e-5, n_pos=96,
          closed=True), "exponent 2 = the ellipse sampled at uniform parameter")
case("prof.spline_closed", "prof", ["spline", "solid"],
     G("gf.solid([gf.spline([(.4, 0), (0, .3), (-.4, 0), (0, -.3)], closed=True)], .1)"),
     dict(closed=True, vol_range=(.024, .045), bbox_lo=[-.47, -.36, 0], bbox_hi=[.47, .36, .1], bbox_tol=.07),
     "interpolating: between the rhombus and a fat ellipse")
case("prof.text_bfont", "prof", ["text", "solid"], G("gf.solid([gf.text('GF', .4)], .1)"),
     dict(closed=True, comp=2, vol_range=(.002, .03), bbox_lo=[-.5, -.2, 0], bbox_hi=[.5, .5, .1], bbox_tol=.3))
case("prof.text_store_font", "prof", ["text", "solid"], G("gf.solid([gf.text('GF', .4, font='OpenSans-Regular')], .1)"),
     dict(closed=True, comp=2, vol_range=(.002, .03), bbox_lo=[-.5, -.2, 0], bbox_hi=[.5, .5, .1], bbox_tol=.3),
     "a face of the runtime's font store, by name")
case("prof.round_corners_radius", "prof", ["round_corners", "circle", "solid"],
     G("gf.solid([gf.round_corners(gf.circle(.4, segments=4), .1, segments=4)], .1)"),
     dict(closed=True, vol=(.32 - 4 * (.01 - 4 * .5 * .01 * math.sin(PI / 8))) * .1, vol_rtol=5e-3, n_pos=40),
     "Fillet Curve (POLY) on the 4-point circle (a square): `segments` points per corner")
case("prof.offset2d_miter", "prof", ["offset2d", "rect", "solid"],
     G("gf.solid([gf.offset2d(gf.rect(.8, .6), .1, join='miter')], .1)"),
     dict(bbox=[-.5, -.4, 0, .5, .4, .1], vol=.08, n_pos=8, closed=True))
case("prof.offset2d_round", "prof", ["offset2d", "rect", "solid"],
     G("gf.solid([gf.offset2d(gf.rect(.8, .6), .1)], .1)"),
     dict(bbox=[-.5, -.4, 0, .5, .4, .1], vol=(.48 + .28 + PI * .01) * .1, vol_rtol=2e-3, closed=True))
case("prof.union2d", "prof", ["union2d", "rect", "solid"],
     G("gf.solid(gf.union2d(gf.rect(1, 1), gf.rect(1, 1, at=(.5, .5))), .1)"),
     dict(bbox=[-.5, -.5, 0, 1, 1, .1], vol=.175, n_pos=16, closed=True, comp=1))
case("prof.cut2d", "prof", ["cut2d", "rect", "solid"],
     G("gf.solid(gf.cut2d(gf.rect(1, 1), gf.rect(1, 1, at=(.5, .5))), .1)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .1], vol=.075, n_pos=12, closed=True))
case("prof.intersect2d", "prof", ["intersect2d", "rect", "solid"],
     G("gf.solid(gf.intersect2d(gf.rect(1, 1), gf.rect(1, 1, at=(.5, .5))), .1)"),
     dict(bbox=[0, 0, 0, .5, .5, .1], vol=.025, n_pos=8, closed=True))
case("prof.buffer2d", "prof", ["buffer2d", "rect", "solid"], G("gf.solid(gf.buffer2d(gf.rect(1, 1), .1), .1)"),
     dict(bbox=[-.6, -.6, 0, .6, .6, .1], vol=.144, n_pos=8, closed=True), "the exact mitre buffer")
case("prof.buffer2d_closing", "prof", ["buffer2d", "union2d", "solid"],
     G("gf.solid(gf.buffer2d(gf.buffer2d(gf.union2d(gf.rect(.4, 1, at=(-.3, 0)), gf.rect(.4, 1, at=(.3, 0))), "
       ".15), -.15), .1)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .1], vol=.1, n_pos=8, closed=True, comp=1),
     "closing: two bars .2 apart grown by .15 merge; shrunk back = the 1 x 1 square")
case("prof.distance2d", "prof", ["distance2d", "rect", "box"],
     P("d = gf.distance2d(gf.rect(1, 1), gf.rect(1, 1, at=(2, 0)))", "return gf.box((d, d, d))"),
     dict(bbox=[-.5, -.5, -.5, .5, .5, .5], vol=1.0, n_pos=8), "a query read back through a dimension")
case("prof.loops2d", "prof", ["loops2d", "cut2d", "box"],
     P("r = gf.cut2d(gf.rect(1, 1), gf.rect(.2, 2))", "n = len(gf.loops2d(r))", "return gf.box((n, 1, 1))"),
     dict(bbox=[-1, -.5, -.5, 1, .5, .5], vol=2.0), "a square cut through by a bar: two parts")
case("prof.fill", "prof", ["fill", "rect"], G("gf.fill(gf.rect(1, .5))"),
     dict(bbox=[-.5, -.25, 0, .5, .25, 0], area=.5, n_pos=4, n_tris=2, closed=False, boundary=4, varea_z=1))
case("prof.fill3d_tris", "prof", ["fill"], G("gf.fill([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], mode='tris')"),
     dict(bbox=[0, 0, 0, 1, 1, 0], area=1.0, n_pos=4, n_tris=2, varea_z=1))
case("prof.fill_grid_circle", "prof", ["fill_grid", "circle"], G("gf.fill_grid(gf.circle(.5, segments=32))"),
     dict(area=ngA(.5, 32), area_rtol=1e-3, closed=False, boundary=32))

# ============================================================================================== shapes
case("shape.solid_base", "shape", ["solid"], G("gf.solid([gf.rect(1, .5)], .2, base=.1)"),
     dict(bbox=[-.5, -.25, .1, .5, .25, .3], vol=.1, closed=True), "base = the near extent")
case("shape.solid_at_rot", "shape", ["solid"],
     G("gf.solid([gf.rect(1, .5)], .2, at=(0, 0, .5), rotation=(math.pi / 2, 0, 0))"),
     dict(bbox=[-.5, -.2, .25, .5, 0, .75], bbox_tol=1e-7, vol=.1, closed=True),
     "the sketch frame: XYZ Euler, an exact quarter turn")
case("shape.solid_draft", "shape", ["solid"], G("gf.solid([gf.rect(1, 1)], .5, draft=.1)"),
     dict(closed=True, n_pos=8, vol=frustum(.5, 1.0, (1 - math.tan(.1)) ** 2), vol_rtol=1e-4,
          ops=["solid@v1[draft]"], events=["solid:draft"]),
     "the exact drafted extrude: draft > 0 tapers inward")
case("shape.solid_twist", "shape", ["solid"], G("gf.solid([gf.rect(.5, .5)], 1, twist_angle=math.pi / 2)"),
     dict(closed=True, vol=.25, vol_rtol=2e-3, bbox=[-.5 / math.sqrt(2), -.5 / math.sqrt(2), 0, .5 / math.sqrt(2),
                                                     .5 / math.sqrt(2), 1], bbox_tol=1e-4, ops=["solid@v1[twist]"]),
     "the twisted prism keeps its volume; the corners sweep the circle of radius w / sqrt(2)")
case("shape.lathe_cyl", "shape", ["lathe"], G("gf.lathe([(0, 0), (.5, 0), (.5, 1), (0, 1)], segments=32)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, 1], vol=ngA(.5, 32), vol_rtol=1e-5, closed=True, genus=0, ops=["lathe@v1"]),
     "a full turn puts every profile point on its own radius (inscribed); faces outward whatever the point order")
case("shape.lathe_cyl_cw", "shape", ["lathe"], G("gf.lathe([(0, 1), (.5, 1), (.5, 0), (0, 0)], segments=32)"),
     dict(close="shape.lathe_cyl", vol=ngA(.5, 32), vol_rtol=1e-5, closed=True),
     "the same profile in the other order: the same outward surface (within tol_equal; the triangles may differ)")
case("shape.lathe_ring16", "shape", ["lathe"], G("gf.lathe([(.2, 0), (.5, 0), (.5, 1), (.2, 1)], segments=16)"),
     dict(n_pos=64, closed=True, genus=1, vol=ngA(.5, 16) - ngA(.2, 16), vol_rtol=1e-5),
     "a full turn: one ring per segment")
case("shape.lathe_6_2832", "shape", ["lathe"],
     G("gf.lathe([(.2, 0), (.5, 0), (.5, 1), (.2, 1)], angle=6.2832, segments=16)"),
     dict(n_pos=72, differs="shape.lathe_ring16"),
     "6.2832 is not within 1e-6 of 2 pi: a partial turn of ceil(16 x 6.2832 / 2pi) = 17 steps, capped; its end caps "
     "meet within WELD and are welded into a non-manifold solid, which the outward test leaves as built")
case("shape.lathe_half_tube", "shape", ["lathe"],
     G("gf.lathe([(.2, 0), (.5, 0), (.5, 1), (.2, 1)], angle=math.pi, radius=.5, segments=32)"),
     dict(closed=True, vol=PI / 2 * (.25 - .04), vol_rtol=1e-2, bbox_lo=[-.5, 0, 0], bbox_hi=[.5, .5, 1],
          bbox_tol=2e-3), "a partial turn: circumscribed rings, ends 1e-4 rad past 0 / angle")
case("shape.lathe_axis_x", "shape", ["lathe"], G("gf.lathe([(0, 0), (.2, 0), (.2, 1), (0, 1)], axis='X', segments=16)"),
     dict(bbox=[0, -.2, -.2, 1, .2, .2], bbox_tol=1e-6, vol=ngA(.2, 16), vol_rtol=1e-5, closed=True),
     "axis='X': local x, y, z -> world Y, Z, X (an exact permutation)")
case("shape.lathe_pieces_ball", "shape", ["lathe", "arc", "line"],
     G("gf.lathe([gf.arc(.5, -math.pi / 2, math.pi), gf.line((0, .5), (0, -.5))], radius=.5, segments=32)"),
     dict(closed=True, vol=4 / 3 * PI * .125, vol_rtol=2e-2, bbox=[-.5, -.5, -.5, .5, .5, .5], bbox_tol=2e-3))
case("shape.lathe_curve_object", "shape", ["lathe", "bezier", "thicken"],
     P("bowl = gf.lathe(gf.bezier([(0, 0), (.3, 0), (.42, .12), (.5, .3)], handles='AVVAAAAA'))",
       "return gf.thicken(bowl, .02)"),
     dict(closed=True, comp=1, bbox_lo=[-.5, -.5, -.02], bbox_hi=[.5, .5, .3], bbox_tol=.03),
     "a curve-object profile: revolved along a circle curve object (the add-on's route in 1.0.1; since 1.0.2 geofunc's "
     "own code, written with reference to the add-on's source, NOTICE 2f: the same triangles)")
case("shape.sweep_straight", "shape", ["sweep", "qbezier", "circle"],
     G("gf.sweep(gf.qbezier((0, 0, 0), (.5, 0, 0), (1, 0, 0), segments=4), gf.circle(.1, segments=16), caps=True)"),
     dict(vol=ngA(.1, 16), vol_rtol=1e-5, n_pos=80, closed=True, bbox=[0, -.1, -.1, 1, .1, .1], bbox_tol=2e-3,
          ops=["sweep@v1[v0]"]), "a straight path: the prism of the profile (Curve to Mesh construction)")
case("shape.sweep_qbezier", "shape", ["sweep", "qbezier", "circle"],
     G("gf.sweep(gf.qbezier((-.5, 0, 0), (0, .5, .2), (.5, 0, 0), segments=12), gf.circle(.05, segments=12), "
       "caps=True)"), dict(n_pos=156, n_tris=308, closed=True, comp=1, vol_range=(.006, .010)))
case("shape.sweep_helix", "shape", ["sweep", "helix", "circle"],
     G("gf.sweep(gf.helix(.3, .2, 2, segments=16), gf.circle(.03, segments=8), caps=True)"),
     dict(n_pos=264, closed=True, vol=ngA(.03, 8) * 2 * math.hypot(2 * PI * .3, .2), vol_rtol=6e-2,
          bbox_lo=[-.33, -.33, -.03], bbox_hi=[.33, .33, .43], bbox_tol=.012),
     "helix: segments per turn x turns + 1 points, first point (r, 0, 0)")
case("shape.sweep_frame_zup", "shape", ["sweep", "helix", "rect"],
     G("gf.sweep(gf.helix(.3, .2, 1, segments=16), gf.rect(.06, .02), caps=True, frame='z_up', corner='round')"),
     dict(closed=True, vol_range=(.0015, .0032), ops=["sweep@v1"]), "the frame-law construction")
case("shape.sweep_mc", "shape", ["sweep", "bezier"],
     P("return gf.sweep(gf.bezier([(0, 0, 0), (0, 0, .5), (0, 0, 1)]), " + BEZ.format(r=".1", kw="") + ", caps=True)",
       head=CP), dict(closed=True, vol=PI * .01, vol_rtol=2e-2, bbox=[-.1, -.1, 0, .1, .1, 1], bbox_tol=2e-3),
     "curve-object sweep: a Bezier path and a Bezier circle")
case("shape.sweep_spiral_mc", "shape", ["sweep", "spiral", "bezier"],
     P("return gf.sweep(gf.spiral(.2, .05, 2), " + BEZ.format(r=".02", kw="") + ", caps=True)", head=CP),
     dict(closed=True, comp=1, vol=PI * .0004 * 2 * math.hypot(2 * PI * .2, .05), vol_rtol=.15),
     "the spiral curve object: r, dz per turn, turns (the add-on's in 1.0.1; since 1.0.2 geofunc's own code, written "
     "with reference to the add-on's source, NOTICE 2f: the same triangles)")
# gf.spiral's edges (spec 8.2): the direction, the truncation from 9 turns on, every clamp and the argument errors --
# golden records of geofunc 1.0.1 with the curve add-on, which 1.0.2 (no add-on) reproduces
SPI = "return gf.sweep(gf.spiral({a}), {p}, caps=True)"
SPI_TRI = "gf.bezier([(.01, 0), (-.005, .0087), (-.005, -.0087)], handles='V', closed=True, resolution=1)"


def spiral_case(cid, args, exp, note, prof=None, fam="shape"):
    case(cid, fam, ["sweep", "spiral", "bezier"], P(SPI.format(a=args, p=prof or BEZ.format(r=".02", kw="")), head=CP),
         exp, note)


spiral_case("shape.spiral_cw", ".2, .05, 2, direction='CLOCKWISE'",
            dict(closed=True, comp=1, differs="shape.sweep_spiral_mc"), "clockwise: the angle steps are negated")
spiral_case("shape.spiral_turns9", ".2, .05, 9", dict(closed=True, comp=1),
            "9 turns, 109 points: the spline keeps the first 1 + int(3 x 109 x 0.33) = 108")
spiral_case("shape.spiral_turns12_cw", ".2, .05, 12, direction='CLOCKWISE'", dict(closed=True, comp=1),
            "12 turns clockwise: the truncation and the direction together")
spiral_case("shape.spiral_r100", "100, .05, 2", dict(closed=True, comp=1), "r at its upper bound, 100")
spiral_case("shape.spiral_r_over", "150, .05, 2", dict(same="shape.spiral_r100"), "r above 100 is clamped to 100")
spiral_case("shape.spiral_r_neg", "-.3, .05, 2", dict(comp=1), "r below 0 is clamped to 0: every point on the axis")
spiral_case("shape.spiral_r_negzero", "-0.0, .05, 2", dict(same="shape.spiral_r_neg"), "r = -0.0: the mesh of r = 0")
spiral_case("shape.spiral_dz_m10", ".2, -10, 2", dict(closed=True, comp=1), "dz at its lower bound, -10")
spiral_case("shape.spiral_dz_under", ".2, -20, 2", dict(same="shape.spiral_dz_m10"), "dz below -10 is clamped to -10")
spiral_case("shape.spiral_dz100", ".2, 100, 2", dict(closed=True, comp=1), "dz at its upper bound, 100")
spiral_case("shape.spiral_dz_over", ".2, 150, 2", dict(same="shape.spiral_dz100"), "dz above 100 is clamped to 100")
spiral_case("shape.spiral_turns1", ".2, .05, 1", dict(closed=True, comp=1), "one turn: the lower bound of turns")
spiral_case("shape.spiral_turns_under", ".2, .05, -3", dict(same="shape.spiral_turns1"), "turns below 1 is clamped to 1")
spiral_case("shape.spiral_turns1000", ".2, .05, 1000", dict(comp=1, n_tris=570242),
            "1,000 turns, the upper bound: 11,881 of 12,001 points kept", prof=SPI_TRI)
spiral_case("shape.spiral_turns_over", ".2, .05, 1001", dict(same="shape.spiral_turns1000"),
            "turns above 1,000 is clamped to 1,000", prof=SPI_TRI)
spiral_case("neg.spiral_direction", ".2, .05, 2, direction='clockwise'",
            dict(ok=False, err="TypeError: Converting py args to operator properties: enum \"clockwise\" not found in "
                               "('COUNTER_CLOCKWISE', 'CLOCKWISE')"),
            "a direction other than 'COUNTER_CLOCKWISE' / 'CLOCKWISE' is a TypeError", fam="neg")
spiral_case("neg.spiral_direction_type", ".2, .05, 2, direction=None",
            dict(ok=False, err="TypeError: Converting py args to operator properties: expected a string enum, not NoneType"),
            "a direction that is not a string is a TypeError", fam="neg")
spiral_case("neg.spiral_turns_frac", ".2, .05, 2.5",
            dict(ok=False, err="TypeError: Converting py args to operator properties: CURVE_OT_spirals.turns expected an "
                               "int type, not float"),
            "turns that is not a whole number is a TypeError", fam="neg")
spiral_case("neg.spiral_turns_huge", ".2, .05, 3e9",
            dict(ok=False, err="ValueError: Converting py args to operator properties: CURVE_OT_spirals.turns value not "
                               "in 'int' range ((-0x7fffffff - 1), 0x7fffffff)"),
            "turns outside the 32-bit integers is a ValueError", fam="neg")
case("shape.thicken_sweep_replay", "shape", ["thicken", "sweep", "bezier"],
     P("return gf.thicken(gf.sweep(gf.bezier([(0, 0, 0), (0, 0, .5), (0, 0, 1)]), "
       + BEZ.format(r=".1", kw="") + "), .02)", head=CP),
     dict(closed=True, vol_range=(.008, .014), ops=["thicken@v0[replay]"], events=["thicken:replay_mc_sweep"]),
     "thicken of a fresh curve-object sweep is the sweep with a thickness (construction provenance)")
case("shape.thicken_sweep_placed", "shape", ["thicken", "sweep", "bezier", "place"],
     P("return gf.thicken(gf.place(gf.sweep(gf.bezier([(0, 0, 0), (0, 0, .5), (0, 0, 1)]), "
       + BEZ.format(r=".1", kw="") + "), at=(0, 0, 0)), .02)", head=CP),
     dict(close="shape.thicken_sweep_replay", ops=["thicken@v0"]),
     "after any other word (an identity gf.place included) the value has no provenance: the Solidify route, the same "
     "shape within the tolerance class, not the same triangles")
case("shape.tube_linear", "shape", ["tube"], G("gf.tube([(0, 0, 0), (1, 0, 0)], .1, segments=16, interp='linear')"),
     dict(closed=True, vol=ngA(.1, 16), vol_rtol=1e-4, bbox=[0, -.1, -.1, 1, .1, .1], bbox_tol=2e-3))
case("shape.tube_catmull", "shape", ["tube"],
     G("gf.tube([(-.4, -.3, 0), (-.2, .2, .1), (.2, -.1, .3), (.45, .3, .2)], .04, segments=12)"),
     dict(closed=True, comp=1, vol_range=(.004, .010)), "the point list is NOT a polyline (catmull_rom)")
case("shape.loft_ruled", "shape", ["loft"],
     G("gf.loft([[(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], "
       "[(-.25, -.25, 1), (.25, -.25, 1), (.25, .25, 1), (-.25, .25, 1)]], caps=True, ruled=True)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, 1], vol=frustum(1, 1, .25), area=1.25 + 4 * .75 * math.hypot(1, .25),
          n_pos=8, n_tris=12, closed=True), "ruled: sections joined point by point")
case("shape.loft_smooth", "shape", ["loft", "circle", "rect", "place"],
     G("gf.loft([gf.circle(.5), gf.place(gf.rect(.5, .5), at=(0, 0, .8))], caps=True, smooth=True)"),
     dict(closed=True, bbox_lo=[-.5, -.5, 0], bbox_hi=[.5, .5, .8], bbox_tol=2e-2, vol_range=(.25, .55)))
case("shape.loft_bridge2", "shape", ["loft", "bezier"],
     P("return gf.loft([" + BEZ.format(r=".3", kw=", at=(0, 0, 0)") + ", " + BEZ.format(r=".2", kw=", at=(0, 0, .5)")
       + "], caps=True)", head=CP),
     dict(closed=True, vol=PI * .5 / 3 * (.09 + .04 + .06), vol_rtol=3e-2, bbox_lo=[-.3, -.3, 0],
          bbox_hi=[.3, .3, .5], bbox_tol=3e-3), "the bridge loft of two curve-object sections")
case("shape.loft_bridge_multi", "shape", ["loft", "bezier", "assembly"],
     P("parts = []", "for k in range(6):",
       "    secs = [gf.bezier(circle_points(.08 + .03 * ((k + j) % 3)), handles='F', closed=True, resolution=8, "
       "at=(.4 * k, 0, .15 * j)) for j in range(4)]",
       "    parts.append(gf.loft(secs, caps=True, cuts=4, smoothness=1.0))",
       "return gf.assembly(parts)", head=CP),
     dict(closed=True, comp=6), "six four-section bridge lofts with cuts > 0: the tolerance class "
     "(reproducible within tol_equal_tris, not bit for bit)", compare="tol_equal_tris")
case("shape.hole_through", "shape", ["hole", "box"], G(f"gf.hole({BLOCK}, .2, at=(0, 0, .25))"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .25], vol=.15 - A64 * .01 * .25, vol_rtol=1e-5, closed=True, genus=1,
          ops=["hole@v2"]), "drills along the frame's local -Z from the entry point; depth=None = through")
case("shape.hole_blind_cbore", "shape", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .14, .15, at=(0, 0, .25), cbore=(.26, .05))"),
     dict(bbox=[-.5, -.3, 0, .5, .3, .25], vol=.15 - A64 * (.13 ** 2 * .05 + .07 ** 2 * .10), vol_rtol=1e-5,
          closed=True, genus=0), "a blind hole with a counterbore: its floor and its step flat-shaded (10.3)")
case("shape.hole_at_list", "shape", ["hole", "box"], G(f"gf.hole({BLOCK}, .12, at=[(-.32, 0, .25), (.32, 0, .25)])"),
     dict(vol=.15 - 2 * A64 * .0036 * .25, vol_rtol=1e-5, closed=True, genus=2))
case("shape.hole_csink", "shape", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, at=(0, 0, .25), csink=(.2, math.pi / 2))"),
     dict(vol=.15 - A64 * (.05 / 3 * (.01 + .0025 + .005) + .0025 * .2), vol_rtol=1e-5, closed=True, genus=1))
case("shape.hole_rotated", "shape", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, at=(.5, 0, .125), rotation=(0, math.pi / 2, 0))"),
     dict(vol=.15 - A64 * .0025 * 1.0, vol_rtol=1e-5, closed=True, genus=1),
     "rotation (0, pi / 2, 0) turns local -Z onto world -X: a hole through the length")
case("shape.hole_tip", "shape", ["hole", "box"], G(f"gf.hole({BLOCK}, .1, .15, at=(0, 0, .25), tip=2.0595)"),
     dict(closed=True, genus=0, vol_range=(.1484, .1491)),
     "a blind hole with a drill point (tip = the included angle)")

# ============================================================================================== combination
case("comb.assembly", "comb", ["assembly", "box"],
     G("gf.assembly([gf.box((.2, .2, .2)), gf.box((.4, .4, .4), at=(1, 0, 0))])"),
     dict(bbox=[-.1, -.2, -.2, 1.2, .2, .2], vol=.072, n_pos=16, comp=2, closed=True))
case("comb.assembly_none", "comb", ["assembly", "box"],
     G("gf.assembly([gf.box((1, .6, .4), at=(0, 0, .2)), None])"), dict(same="prim.box"),
     "None is the empty group: dropped from an assembly; one member left = the member itself")
case("comb.union_single", "comb", ["union", "box"], G("gf.union([gf.box((1, .6, .4), at=(0, 0, .2))])"),
     dict(same="prim.box"), "a one-element union is the element (no boolean)")
case("comb.union_overlap", "comb", ["union", "box"], G("gf.union([gf.box((1, 1, 1)), gf.box((1, 1, 1), at=(.5, .25, 0))])"),
     dict(bbox=[-.5, -.5, -.5, 1, .75, .5], vol=1.0 + 1.0 - .5 * .75, vol_rtol=1e-6, closed=True, comp=1, genus=0))
case("comb.assembly_overlap", "comb", ["assembly", "box"],
     G("gf.assembly([gf.box((1, 1, 1)), gf.box((1, 1, 1), at=(.5, .25, 0))])"),
     dict(vol=2.0, comp=2, n_pos=16), "assembly joins, it does not union: overlapping parts keep both shells")
case("comb.cut_two_tools", "comb", ["cut", "box", "cylinder"],
     G("gf.cut(gf.box((1, .7, .2), at=(0, 0, .1)), [gf.cylinder(.18, .4, at=(.2, 0, .1)), "
       "gf.box((.25, .25, .4), at=(-.25, .1, .1))])"),
     dict(bbox=[-.5, -.35, 0, .5, .35, .2], vol=.14 - A64 * .0324 * .2 - .0125, vol_rtol=1e-5, closed=True, genus=2))
case("comb.cut_coplanar_caps", "comb", ["cut", "box", "cylinder"],
     G("gf.cut(gf.box((1, 1, .2), at=(0, 0, .1)), [gf.cylinder(.2, .2, at=(0, 0, .1), segments=32)])"),
     dict(vol=.2 - ngA(.2, 32) * .2, vol_rtol=1e-5, closed=True, genus=1),
     "a tool whose caps are coplanar with the body's faces still cuts through (exact boolean)")
case("comb.cut_disjoint", "comb", ["cut", "box"], G("gf.cut(gf.box((1, 1, 1)), [gf.box((.2, .2, .2), at=(2, 0, 0))])"),
     dict(vol=1.0, n_pos=8, closed=True), "a tool that misses: the body unchanged")
case("comb.cut_flags", "comb", ["cut", "box", "cylinder"],
     G("gf.cut(gf.box((1, 1, 1)), [gf.cylinder(.2, 2, segments=16)], self_intersection=True, hole_tolerant=True)"),
     dict(vol=1 - ngA(.2, 16), vol_rtol=1e-5, closed=True, genus=1, ops=["cut@v0[flags]"]),
     "the boolean's options: the same through hole")
case("comb.intersect", "comb", ["intersect", "box"],
     G("gf.intersect([gf.box((1, 1, 1)), gf.box((1, 1, 1), at=(.5, .5, .5))])"),
     dict(bbox=[0, 0, 0, .5, .5, .5], vol=.125, n_pos=8, closed=True))
case("comb.hull", "comb", ["hull", "box"],
     G("gf.hull([gf.box((.2, .2, .2), at=(-.4, 0, 0)), gf.box((.2, .2, .2), at=(.4, 0, 0))])"),
     dict(bbox=[-.5, -.1, -.1, .5, .1, .1], vol=.04, n_pos=8, closed=True))
case("comb.weld", "comb", ["weld", "assembly", "grid"],
     G("gf.weld(gf.assembly([gf.grid((1, 1), 2, 2), gf.grid((1, 1), 2, 2, at=(1.0005, 0, 0))]), .001)"),
     dict(n_pos=6, n_tris=4, area=2.0, area_rtol=1e-3, boundary=6), "Merge by Distance: edges .0005 apart become one")
case("comb.flip", "comb", ["flip", "box"], G("gf.flip(gf.box((1, 1, 1)))"), dict(vol=-1.0, n_pos=8, closed=True))
case("comb.mirror_keep_false", "comb", ["mirror", "solid", "polygon", "assembly"],
     P(f"half = gf.solid([gf.polygon({HALF})], .2)", "return gf.assembly([half, gf.mirror(half, plane='X', keep=False)])"),
     dict(bbox=[-.5, 0, 0, .5, .5, .2], vol=2 * shoelace(HALF) * .2, vol_rtol=1e-5, comp=2, closed=True),
     "keep=False = flip(place(x, scale=(-1, 1, 1))): the copy keeps outward faces")
case("comb.mirror_keep_true", "comb", ["mirror", "box"], G("gf.mirror(gf.box((.3, .8, .5), at=(.25, 0, .25)))"),
     dict(bbox=[-.4, -.4, 0, .4, .4, .5], vol=.24, comp=2, closed=True), "the Mirror modifier about the world plane x = 0")
case("comb.place_trs", "comb", ["place", "box"],
     G("gf.place(gf.box((1, 1, 1)), at=(1, 2, 3), rotation=(0, 0, math.pi / 4), scale=(2, 1, 1))"),
     dict(bbox=[1 - 1.5 / math.sqrt(2), 2 - 1.5 / math.sqrt(2), 2.5, 1 + 1.5 / math.sqrt(2),
                2 + 1.5 / math.sqrt(2), 3.5], bbox_tol=1e-6, vol=2.0, vol_rtol=1e-5), "scale, then rotate, then translate")
case("comb.place_identity", "comb", ["place", "box"], G("gf.place(gf.box((1, .6, .4), at=(0, 0, .2)))"),
     dict(same="prim.box"), "an identity placement moves nothing")
case("comb.place_matrix", "comb", ["place", "box"],
     G("gf.place(gf.box((1, 1, 1)), matrix=[[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])"),
     dict(bbox=[.5, 1.5, 2.5, 1.5, 2.5, 3.5], vol=1.0))
case("comb.place_box", "comb", ["place", "box"],
     G("gf.place(gf.box((.4, .2, .1)), at=(.1, .2, .3), rotation=(.3, -.2, .7))"), dict(vol=.008, vol_rtol=1e-5))
case("comb.kw_box", "comb", ["box"], G("gf.box((.4, .2, .1), at=(.1, .2, .3), rotation=(.3, -.2, .7))"),
     dict(same="comb.place_box"), "placement keywords == gf.place of the unplaced value")
case("comb.place_lathe", "comb", ["place", "lathe"],
     G("gf.place(gf.lathe([(0, 0), (.3, 0), (.2, .4), (0, .4)], segments=16), at=(.1, .2, .3), rotation=(.3, -.2, .7))"),
     dict(closed=True))
case("comb.kw_lathe", "comb", ["lathe"],
     G("gf.lathe([(0, 0), (.3, 0), (.2, .4), (0, .4)], at=(.1, .2, .3), rotation=(.3, -.2, .7), segments=16)"),
     dict(same="comb.place_lathe"), "lathe's at= / rotation= == gf.place of the unplaced lathe")
case("comb.array", "comb", ["array", "box"], G("gf.array(gf.box((.1, .1, .1)), 5, (.2, 0, 0))"),
     dict(bbox=[-.05, -.05, -.05, .85, .05, .05], bbox_tol=1e-6, vol=.005, vol_rtol=1e-5, n_pos=40, comp=5))
case("comb.polar_full", "comb", ["polar", "box"], G("gf.polar(gf.box((.1, .1, .1), at=(.4, 0, 0)), 4)"),
     dict(bbox=[-.45, -.45, -.05, .45, .45, .05], bbox_tol=1e-6, vol=.004, vol_rtol=1e-5, comp=4))
case("comb.polar_partial", "comb", ["polar", "box"],
     G("gf.polar(gf.box((.1, .1, .1), at=(.4, 0, 0)), 3, angle=math.pi)"),
     dict(bbox=[-.45, -.05, -.05, .45, .45, .05], bbox_tol=1e-6, comp=3),
     "a partial turn: step = angle / (count - 1), both ends occupied")
case("comb.instances_points", "comb", ["instances", "mesh", "box"],
     G("gf.instances(gf.box((.1, .1, .1)), at=gf.mesh([(0, 0, 0), (.5, 0, 0), (0, .5, 0)], []))"),
     dict(bbox=[-.05, -.05, -.05, .55, .55, .05], bbox_tol=1e-6, comp=3, n_pos=24))
case("comb.instances_path", "comb", ["instances", "circle", "box"],
     G("gf.instances(gf.box((.05, .05, .05)), path=gf.circle(.5, segments=8))"),
     dict(bbox=[-.525, -.525, -.025, .525, .525, .025], bbox_tol=1e-6, comp=8),
     "`path=` is a reserved keyword: kept for regression", tier="reserved")
case("comb.scatter_seed0", "comb", ["scatter", "grid", "box"],
     G("gf.scatter(gf.grid((1, 1), 2, 2), gf.box((.02, .02, .02)), 50, seed=0)"),
     dict(comp_range=(20, 90), bbox_lo=[-.5, -.5, -.01], bbox_hi=[.5, .5, .01], bbox_tol=.06),
     "density x area = 50 expected copies; the draw is fixed by seed=")
case("comb.scatter_seed1", "comb", ["scatter", "grid", "box"],
     G("gf.scatter(gf.grid((1, 1), 2, 2), gf.box((.02, .02, .02)), 50, seed=1)"),
     dict(differs="comb.scatter_seed0", comp_range=(20, 90)))

# ============================================================================================== edges and shells
case("edge.bevel", "edge", ["bevel", "box"], G("gf.bevel(gf.box((.9, .6, .4)), .04, segments=3)"),
     dict(bbox=[-.45, -.3, -.2, .45, .3, .2], n_pos=96, n_tris=188, closed=True, vol_range=(.2130, .2159),
          ops=["bevel@v0"]), "Bevel modifier, angle limit 30 deg: all 12 edges")
case("edge.bevel_sharp_seg1", "edge", ["bevel", "box", "sel.sharp"],
     G("gf.bevel(gf.box((1, 1, 1)), .1, edges=gf.sel.sharp(1.0), segments=1)"),
     dict(vol=1 - 12 * .005 * .8 - 8 * (5 / 6) * .001, vol_rtol=1e-5, n_pos=24, n_tris=44, closed=True),
     "one segment: edge strips + a triangle per corner (x + y + z = 2 w)")
case("edge.fillet_vertical", "edge", ["fillet", "box", "sel.parallel"],
     G("gf.fillet(gf.box((1, .5, .25)), .05, edges=gf.sel.parallel('Z'))"),
     dict(bbox=[-.5, -.25, -.125, .5, .25, .125], vol=(.5 - 4 * (.0025 - 8 * .5 * .0025 * math.sin(PI / 16))) * .25,
          vol_rtol=1e-5, n_pos=72, closed=True, ops=["fillet@v1"]),
     "8 segments per 90 deg, the profile vertices on the rolling-ball cylinder")
case("edge.fillet_all", "edge", ["fillet", "box"], G("gf.fillet(gf.box((1, 1, 1)), .1)"),
     dict(bbox=[-.5, -.5, -.5, .5, .5, .5], vol=1 - 12 * .01 * (1 - PI / 4) * .8 - 8 * .001 * (1 - PI / 6),
          vol_rtol=1.5e-3, closed=True), "edges=None = every feature edge; ball corners")
case("edge.fillet_between", "edge", ["fillet", "solid", "line", "sel.between"],
     P("body = gf.solid([gf.line((0, 0), (1, 0), tag='s1'), gf.line((1, 0), (1, 1), tag='s2'), "
       "gf.line((1, 1), (0, 1)), gf.line((0, 1), (0, 0))], .5)",
       "return gf.fillet(body, .1, edges=gf.sel.between('s1', 's2'))"),
     dict(bbox=[0, 0, 0, 1, 1, .5], vol=.5 * (1 - (.01 - 8 * .5 * .01 * math.sin(PI / 16))), vol_rtol=1e-5,
          closed=True), "profile segment tags reach the side faces; between = their common edge")
case("edge.fillet_circular", "edge", ["fillet", "cylinder", "sel.circular"],
     G("gf.fillet(gf.cylinder(.3, .4, segments=32), .05, edges=gf.sel.circular())"),
     dict(closed=True, vol=ngA(.3, 32) * .4 - 2 * (2 * PI * (.25 + .05 * (1 / 6) / (1 - PI / 4)) * .0025 * (1 - PI / 4))
          * ngA(1, 32) / PI, vol_rtol=2e-3), "Pappus: each rim loses the spandrel revolved at its centroid radius")
case("edge.fillet_seam", "edge", ["fillet", "union", "sel.seam"],
     G("gf.fillet(gf.union([gf.box((1, 1, .2), at=(0, 0, .1)), gf.cylinder(.2, .5, at=(0, 0, .35), segments=32)]), "
       ".03, edges=gf.sel.seam())"),
     dict(closed=True, vol_range=(.2 + ngA(.2, 32) * .4, .2 + ngA(.2, 32) * .4 + .0005)),
     "the seam of the union (a concave edge): the fillet adds material")
case("edge.fillet_empty_sel", "edge", ["fillet", "box", "sel.sharp"],
     G("gf.fillet(gf.box((1, 1, 1)), .1, edges=gf.sel.sharp(3.0))"),
     dict(vol=1.0, n_pos=8, events=["fillet:empty_sel"]),
     "an empty selection is a no-op recorded as the event empty_sel")
case("edge.fillet_clamp", "edge", ["fillet", "box", "sel.parallel"],
     G("gf.fillet(gf.box((1, 1, .1)), .2, edges=gf.sel.parallel('X'))"),
     dict(events=["fillet:clamp"]), "a radius the neighbouring faces cannot hold is recorded as clamp")
case("edge.chamfer_top", "edge", ["chamfer", "box", "sel.edges_of", "sel.extreme"],
     G("gf.chamfer(gf.box((1, .75, .375), at=(0, 0, .1875)), .04, edges=gf.sel.edges_of(gf.sel.extreme('+Z')))"),
     dict(bbox=[-.5, -.375, 0, .5, .375, .375], vol=.75 * .335 + .04 / 6 * (.75 + 4 * .96 * .71 + .92 * .67),
          vol_rtol=1e-5, n_pos=12, n_tris=20, closed=True, ops=["chamfer@v1"]))
case("edge.chamfer_all", "edge", ["chamfer", "box", "sel.all"], G("gf.chamfer(gf.box((1, 1, 1)), .1, edges=gf.sel.all())"),
     dict(vol=1 - 12 * .005 * .8 - 8 * (5 / 6) * .001, vol_rtol=1e-5, n_pos=24, n_tris=44, closed=True),
     "three-edge corners: the triangle through the three face points (plane x + y + z = 2 d)")
case("edge.chamfer_perp", "edge", ["chamfer", "box", "sel.perpendicular", "sel.edges_of", "sel.normal"],
     G("gf.chamfer(gf.box((1, 1, 1)), .1, edges=gf.sel.perpendicular('Z') & gf.sel.edges_of(gf.sel.normal('+Z')))"),
     dict(vol=.9 + .1 / 6 * (1 + 4 * .81 + .64), vol_rtol=1e-5, n_pos=12, closed=True))
case("edge.shell_open_top", "edge", ["shell", "solid", "sel.extreme"],
     G("gf.shell(gf.solid([gf.rect(.9, .6)], .3), .03, open=gf.sel.extreme('+Z'))"),
     dict(bbox=[-.45, -.3, 0, .45, .3, .3], vol=.162 - .84 * .54 * .27, vol_rtol=1e-5, closed=True, genus=0,
          ops=["shell@v2"]), "t > 0: the wall inside the body")
case("edge.shell_closed", "edge", ["shell", "box"], G("gf.shell(gf.box((1, 1, 1)), .1)"),
     dict(bbox=[-.5, -.5, -.5, .5, .5, .5], vol=1 - .512, vol_rtol=1e-5, comp=2, closed=True))
case("edge.shell_outward", "edge", ["shell", "solid", "sel.extreme"],
     G("gf.shell(gf.solid([gf.rect(.9, .6)], .3), -.03, open=gf.sel.extreme('+Z'))"),
     dict(closed=True, vol_range=(.045, .055), bbox_lo=[-.48, -.33, -.03], bbox_hi=[.48, .33, .3], bbox_tol=2e-3),
     "t < 0: the wall outside (rounded outer edges: arc joins)")
case("edge.thicken_grid", "edge", ["thicken", "grid"], G("gf.thicken(gf.grid((1, 1), 2, 2), .1)"),
     dict(bbox=[-.5, -.5, -.1, .5, .5, 0], vol=.1, vol_rtol=1e-5, n_pos=8, closed=True),
     "Solidify, offset -1: the slab on the side away from the normal")
case("edge.thicken_offset1_norim", "edge", ["thicken", "grid"],
     G("gf.thicken(gf.grid((1, 1), 2, 2), .1, offset=1, rim=False)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .1], comp=2, closed=False, boundary=8, n_pos=8),
     "`rim=` is a reserved keyword: kept for regression", tier="reserved")

# ============================================================================================== modifiers
case("mod.subsurf", "mod", ["subsurf", "box"], G("gf.subsurf(gf.box((1, 1, 1)), 2)"),
     dict(n_pos=98, n_tris=192, closed=True, vol_range=(.29, .33)),
     "Catmull-Clark with the limit surface (Blender 5.0.1's default, pinned)")
case("mod.subsurf_zero", "mod", ["subsurf", "box"], G("gf.subsurf(gf.box((1, .6, .4), at=(0, 0, .2)), 0)"),
     dict(close="prim.box", n_pos=8, closed=True), "levels 0: the input (rebuilt from its provenance)")
case("mod.subsurf_simple", "mod", ["subsurf", "box"], G("gf.subsurf(gf.box((1, 1, 1)), 1, simple=True)"),
     dict(bbox=[-.5, -.5, -.5, .5, .5, .5], vol=1.0, n_pos=26, n_tris=48, closed=True))
case("mod.bend", "mod", ["bend", "grid"], G("gf.bend(gf.grid((1, .2), 9, 2), math.pi / 2)"),
     dict(n_pos=18, area=.2, area_rtol=1e-2, closed=False), "Simple Deform BEND about Z")
case("mod.taper", "mod", ["taper", "box"], G("gf.taper(gf.box((1, 1, 1), at=(0, 0, .5)), .5)"),
     dict(n_pos=8, closed=True, bbox=[-.75, -.75, 0, .75, .75, 1], bbox_tol=1e-5, vol=frustum(1, 1, 2.25),
          vol_rtol=1e-5), "x / y scaled by 1 + factor x h / extent (the bottom fixed)")
case("mod.twist", "mod", ["twist", "box"], G("gf.twist(gf.box((1, .2, 1), at=(0, 0, .5)), math.pi / 2)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, 1], bbox_tol=1e-5, n_pos=8, closed=True),
     "the top face turned a quarter turn, the bottom fixed")
case("mod.curve_deform", "mod", ["curve_deform", "box", "bezier"],
     G("gf.curve_deform(gf.box((1, .1, .1), at=(.5, 0, 0)), gf.bezier([(0, 0, 0), (.5, 0, .3), (1, 0, 0)]))"),
     dict(n_pos=8, closed=True))
case("mod.remesh_voxel", "mod", ["remesh", "box"], G("gf.remesh(gf.box((1, 1, 1)), .25)"),
     dict(closed=True, comp=1, vol_range=(.85, 1.05), bbox_lo=[-.5, -.5, -.5], bbox_hi=[.5, .5, .5], bbox_tol=.06))
case("mod.remesh_blocks", "mod", ["remesh", "box"], G("gf.remesh(gf.box((1, 1, 1)), mode='blocks', depth=3)"),
     dict(closed=True, vol_range=(.7, 1.3)))
case("mod.smooth", "mod", ["smooth", "subdivide", "box"], G("gf.smooth(gf.subdivide(gf.box((1, 1, 1)), 2), iterations=2)"),
     dict(n_pos=56, closed=True, vol_range=(.6, .999)))
case("mod.displace_blend_z", "mod", ["displace", "tex", "tex.blend", "grid"],
     G("gf.displace(gf.grid((1, 1), 3, 3), gf.tex.blend(), .5, direction='z', midlevel=0)"),
     dict(n_pos=9, bbox=[-.5, -.5, .125, .5, .5, .375], bbox_tol=1e-4),
     "legacy BLEND linear = (1 + x) / 2 at the value's own coordinates")
case("mod.displace_noise0", "mod", ["displace", "noise", "icosphere"],
     G("gf.displace(gf.icosphere(.5, subdivisions=3), gf.noise(scale=3, detail=2, seed=0), .1)"),
     dict(n_pos=162, closed=True, bbox_lo=[-.5, -.5, -.5], bbox_hi=[.5, .5, .5], bbox_tol=.06))
case("mod.displace_noise1", "mod", ["displace", "noise", "icosphere"],
     G("gf.displace(gf.icosphere(.5, subdivisions=3), gf.noise(scale=3, detail=2, seed=1), .1)"),
     dict(n_pos=162, differs="mod.displace_noise0"))
case("mod.ripple", "mod", ["ripple", "grid"], G("gf.ripple(gf.grid((2, 2), 21, 21), .1, .5)"),
     dict(n_pos=441, bbox_lo=[-1, -1, -.1], bbox_hi=[1, 1, .1], bbox_tol=.101))
case("mod.blend", "mod", ["blend", "sphere"],
     G("gf.blend([gf.sphere(.3, at=(-.25, 0, 0)), gf.sphere(.3, at=(.25, 0, 0))], voxel=.03, radius=.05)"),
     dict(closed=True, comp=1, vol_range=(.205, .23), bbox_lo=[-.55, -.3, -.3], bbox_hi=[.55, .3, .3], bbox_tol=.04))
case("mod.triangulate", "mod", ["triangulate", "box"], G(f"gf.triangulate({BX})"),
     dict(vol=.24, n_pos=8, n_tris=12, closed=True))
for _k in ("clouds", "distorted_noise", "magic", "marble", "musgrave", "stucci", "voronoi", "wood"):
    case(f"mod.tex_{_k}", "mod", ["displace", "tex", f"tex.{_k}", "grid"],
         G(f"gf.displace(gf.grid((1, 1), 9, 9), gf.tex.{_k}(), .1, direction='z')"),
         dict(n_pos=81, bbox_lo=[-.5, -.5, -.05], bbox_hi=[.5, .5, .05],
              bbox_tol=.2 if _k in ("distorted_noise", "musgrave") else .0501),
         "a legacy texture in [0, 1] at midlevel .5: |offset| <= strength / 2 -- except distorted_noise (signed) and "
         "musgrave (unbounded)")

# ============================================================================================== edits, queries
case("sel.delete_normal", "sel", ["delete", "sel.normal"], G(f"gf.delete({BX}, gf.sel.normal('+Z'))"),
     dict(area=2.48 - .6, n_pos=8, n_tris=10, closed=False, boundary=4))
case("sel.delete_extreme_points", "sel", ["delete", "sel.extreme"], G(f"gf.delete({BX}, gf.sel.extreme('+Z'))"),
     dict(area=.6, n_pos=4, n_tris=2, bbox=[-.5, -.3, -.2, .5, .3, -.2]),
     "a domain-free selector deletes POINTS: the 4 top corners and 5 of the 6 faces go")
case("sel.delete_where_face", "sel", ["delete", "sel.where"],
     G(f"gf.delete({BX}, gf.sel.where(lambda p: p.z > .1), domain='face')"), dict(same="sel.delete_normal"))
case("sel.delete_tag", "sel", ["delete", "sel.tag", "assembly"],
     G("gf.delete(gf.assembly([gf.box((1, 1, 1), tag='a'), gf.box((1, 1, 1), at=(2, 0, 0), tag='b')]), gf.sel.tag('a'))"),
     dict(bbox=[1.5, -.5, -.5, 2.5, .5, .5], vol=1.0, n_pos=8, closed=True), "tag= names a construct's faces")
case("sel.delete_role_top", "sel", ["delete", "sel.role", "solid"],
     G("gf.delete(gf.solid([gf.rect(1, .6)], .4), gf.sel.role('top'))"),
     dict(area=1.88, n_tris=10, boundary=4, bbox=[-.5, -.3, 0, .5, .3, .4]))
case("sel.delete_role_side", "sel", ["delete", "sel.role", "solid"],
     G("gf.delete(gf.solid([gf.rect(1, .6)], .4), gf.sel.role('side'))"), dict(area=1.2, n_tris=4, comp=2))
case("sel.delete_boundary_faceless", "sel", ["delete", "sel.boundary", "grid"],
     G("gf.delete(gf.grid((1, 1), 3, 3), gf.sel.boundary())"), dict(ok=False, err="empty-geometry"),
     "every face goes (each uses a boundary edge); a result without a face is no geometry", tier="reserved")
case("sel.delete_grow", "sel", ["delete", "sel.grow", "sel.where", "grid"],
     G("gf.delete(gf.grid((1, 1), 7, 7), gf.sel.grow(gf.sel.where(lambda p: (abs(p.x) < .01) & (abs(p.y) < .01)), 1))"),
     dict(n_tris=48, area=24 / 36, area_rtol=1e-5),
     "grow steps along edges: the centre point grown by one ring = its 4 edge neighbours", tier="reserved")
case("sel.delete_loose", "sel", ["delete", "sel.loose", "assembly", "mesh"],
     G("gf.delete(gf.assembly([gf.box((1, 1, 1)), gf.mesh([(2, 0, 0), (3, 0, 0)], [])]), gf.sel.loose())"),
     dict(n_verts=8, vol=1.0, n_pos=8), "two loose points next to a box: only the box is left", tier="reserved")
case("sel.extrude_top", "sel", ["extrude", "sel.normal"], G(f"gf.extrude({BX}, gf.sel.normal('+Z'), .3)"),
     dict(bbox=[-.5, -.3, -.2, .5, .3, .5], vol=.42, n_pos=12, n_tris=20, closed=True))
case("sel.extrude_where_dir", "sel", ["extrude", "sel.where"],
     G("gf.extrude(gf.box((1, 1, .2), at=(0, 0, .1)), gf.sel.where(lambda p: p.z > .15), .3, direction=(0, 0, 1))"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .5], vol=.5, closed=True), "a domain-free selector = FACES")
case("sel.scale_elements", "sel", ["scale_elements", "sel.normal"],
     G(f"gf.scale_elements({BX}, gf.sel.normal('+Z'), .5)"),
     dict(bbox=[-.5, -.3, -.2, .5, .3, .2], vol=.4 / 6 * (.6 + 4 * .75 * .45 + .15), vol_rtol=1e-5, n_pos=8,
          closed=True), "the top face scaled about its own centre", tier="reserved")
case("sel.subdivide", "sel", ["subdivide"], G(f"gf.subdivide({BX}, 1)"),
     dict(vol=.24, n_pos=26, n_tris=48, closed=True))
case("sel.subdivide_edges", "sel", ["subdivide", "sel.parallel"], G(f"gf.subdivide({BX}, 1, edges=gf.sel.parallel('Z'))"),
     dict(vol=.24, n_pos=12, closed=True))
case("sel.bisect_fill", "sel", ["bisect"], G(f"gf.bisect({BX}, (0, 0, .05), (0, 0, 1), fill=True)"),
     dict(bbox=[-.5, -.3, .05, .5, .3, .2], vol=.09, n_pos=8, n_tris=12, closed=True), "keep='+': the normal's side")
case("sel.bisect_open", "sel", ["bisect"], G(f"gf.bisect({BX}, (0, 0, .05), (0, 0, 1))"),
     dict(area=.6 + 3.2 * .15, closed=False, boundary=4))
case("sel.bisect_minus", "sel", ["bisect"], G(f"gf.bisect({BX}, (0, 0, .05), (0, 0, 1), keep='-', fill=True)"),
     dict(bbox=[-.5, -.3, -.2, .5, .3, .05], vol=.15, closed=True))
case("sel.bridge", "sel", ["bridge", "delete", "cylinder"], G(f"gf.bridge({CUP_T}, {CUP_B})"),
     dict(bbox_lo=[-.3, -.3, -.25], bbox_hi=[.3, .3, 1.45], bbox_tol=1e-6, vol=ngA(.3, 12) * 1.7, vol_rtol=1e-5,
          n_pos=48, closed=True))
case("sel.orient", "sel", ["orient", "flip"], G("gf.orient(gf.flip(gf.box((1, 1, 1))))"), dict(vol=1.0, closed=True))
case("sel.parts", "sel", ["parts", "assembly"],
     G("gf.assembly(gf.parts(gf.assembly([gf.box((.2, .2, .2), at=(1, 0, 0)), gf.box((.1, .1, .1))]))[:1])"),
     dict(bbox=[-.05, -.05, -.05, .05, .05, .05], vol=.001, vol_rtol=1e-5, n_pos=8),
     "parts are sorted by their bounding-box min corner")
case("sel.count", "sel", ["count", "box"],
     P("n = gf.count(gf.box((1, 1, 1)), domain='face')", "m = gf.count(gf.box((1, 1, 1)))", "return gf.box((n, m, 1))"),
     dict(bbox=[-3, -4, -.5, 3, 4, .5], vol=48.0), "`domain=` of count is a reserved keyword", tier="reserved")
case("sel.count_points", "sel", ["count", "box"], P("m = gf.count(gf.box((1, 1, 1)))", "return gf.box((m, 1, 1))"),
     dict(bbox=[-4, -.5, -.5, 4, .5, .5], vol=8.0))
case("sel.bounds", "sel", ["bounds", "cylinder", "box"],
     P("lo, hi = gf.bounds(gf.cylinder(.3, 1, segments=32))", "return gf.box(tuple(hi - lo))"),
     dict(bbox=[-.3, -.3, -.5, .3, .3, .5], vol=.36, vol_rtol=1e-5))
case("sel.attr", "sel", ["attr", "box"], G("gf.attr(gf.box((1, .6, .4), at=(0, 0, .2)), 'mark', 1.0)"),
     dict(same="prim.box"), "a generic attribute changes no geometry")

# ============================================================================================== fields, geometry nodes, escapes
case("l1.deform", "l1", ["deform", "grid"], G("gf.deform(gf.grid((1, 1), 3, 3), lambda p: (p.x, p.y, p.z + p.x * p.x))"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .25], bbox_tol=1e-6, n_pos=9))
case("l1.gn_transform", "l1", ["gn", "box"],
     G("gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=(1, 0, 0))"),
     dict(bbox=[.5, -.5, -.5, 1.5, .5, .5], vol=1.0, n_pos=8))
case("l1.gn_curve_line", "l1", ["gn", "sweep", "circle"],
     G("gf.sweep(gf.gn.geo.curve_line(start=(0, 0, 0), end=(1, 0, 0)), gf.circle(.1, segments=16), caps=True)"),
     dict(vol=ngA(.1, 16), vol_rtol=1e-5, n_pos=32, closed=True))
case("esc.vertices", "esc", ["vertices", "with_vertices", "box"],
     P("x = gf.box((1, 1, 1))", "V = gf.vertices(x)", "return gf.with_vertices(x, V * (1, 1, 2))"),
     dict(bbox=[-.5, -.5, -1, .5, .5, 1], vol=2.0, n_pos=8, closed=True))
case("esc.raycast", "esc", ["raycast", "box"],
     P("hit, loc, nrm = gf.raycast(gf.box((1, 1, 1)), (0, 0, 5), (0, 0, -1))",
       "miss = gf.raycast(gf.box((1, 1, 1)), (5, 5, 5), (0, 0, -1))[0]",
       "return gf.box((.1, .1, .1), at=(1.0 if miss else 0.0, float(nrm[2]), float(loc[2])))"),
     dict(bbox=[-.05, .95, .45, .05, 1.05, .55], bbox_tol=1e-6), "hit at (0, 0, .5), normal +Z; the second ray misses")
case("esc.island", "esc", ["island", "box"],
     P("return gf.island(gf.box((1, 1, 1)), lift)",
       head="def lift(bm):\n    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, 1))\n\n"),
     dict(bbox=[-.5, -.5, .5, .5, .5, 1.5], vol=1.0, n_pos=8, closed=True))
case("esc.island_read", "esc", ["island", "box"],
     P("n = gf.island(gf.box((1, 1, 1)), lambda bm: len(bm.faces), read=True)", "return gf.box((n, 1, 1))"),
     dict(bbox=[-3, -.5, -.5, 3, .5, .5], vol=6.0))
case("esc.island_bpy", "esc", ["island", "box"],
     P("return gf.island(gf.box((1, 1, 1)), bad)", head="def bad(bm):\n    bpy.data.meshes.new('leak')\n\n"),
     dict(ok=False, err="Violation"), "an island function may not use bpy")
case("esc.modify_solidify", "esc", ["modify", "grid"],
     G("gf.modify(gf.grid((1, 1), 2, 2), 'SOLIDIFY', thickness=.1, offset=1)"),
     dict(bbox=[-.5, -.5, 0, .5, .5, .1], vol=.1, vol_rtol=1e-5, n_pos=8, closed=True))
case("esc.modify_bevel", "esc", ["modify", "box"], G("gf.modify(gf.box((1, 1, 1)), 'BEVEL', width=.1, segments=1)"),
     dict(vol=1 - 12 * .005 * .8 - 8 * (5 / 6) * .001, vol_rtol=1e-5, n_pos=24, closed=True))
case("esc.modify_corrective_smooth", "esc", ["modify", "subdivide", "box"],
     G("gf.modify(gf.subdivide(gf.box((1, 1, 1)), 2), 'CORRECTIVE_SMOOTH', factor=.5, iterations=5, scale=1)"),
     dict(n_pos=56, closed=True))
case("esc.modify_wireframe", "esc", ["modify", "box"], G("gf.modify(gf.box((1, 1, 1)), 'WIREFRAME', thickness=.05)"),
     dict(closed=True, bbox_lo=[-.53, -.53, -.53], bbox_hi=[.53, .53, .53], bbox_tol=.03))
case("esc.modify_simple_deform", "esc", ["modify", "box"],
     G("gf.modify(gf.box((1, 1, 1), at=(0, 0, .5)), 'SIMPLE_DEFORM', deform_method='TWIST', angle=math.pi / 4)"),
     dict(n_pos=8, closed=True))
case("esc.modify_bad_prop", "esc", ["modify", "box"], G("gf.modify(gf.box((1, 1, 1)), 'BEVEL', widht=.1, segments=1)"),
     dict(ok=False, err="widht"), "a keyword outside the TYPE's table raises")
case("esc.modify_bad_type", "esc", ["modify", "box"], G("gf.modify(gf.box((1, 1, 1)), 'NO_SUCH_MODIFIER')"),
     dict(ok=False, note_re=r"refuse:modify\(type\)"), "a TYPE outside the table is refused")
case("esc.modify_unlisted_type", "esc", ["modify", "box"], G("gf.modify(gf.box((1, 1, 1)), 'DECIMATE', ratio=.5)"),
     dict(ok=False, note_re=r"refuse:modify\(type\)"), "a real Blender modifier outside the table is refused")

# ============================================================================================== the namespace
case("ns.strict_names", "ns", ["box"],
     G("gf.box((1 + 0 * (math.pi + np.pi + len(itertools.__name__) + mathutils.Vector((1, 0, 0)).length "
       "+ Vector((0, 0, 0)).length + Matrix.Identity(3)[0][0] + Euler((0, 0, 0)).x + random.random()), 1, 1))"),
     dict(vol=1.0, n_pos=8), "the names of a program, each readable (bmesh: inside a gf.island function, esc.island)")
case("ns.strict_bpy", "ns", ["box"], G("gf.box((1 + 0 * len(bpy.data.objects), 1, 1))"),
     dict(ok=False, err="NameError"), "strict: a name outside the ten is a NameError")
case("ns.permissive_bpy", "ns", ["box"], G("gf.box((1 + 0 * len(bpy.data.objects), 1, 1))"),
     dict(ok=False, err="empty-geometry"), "permissive: bpy is bound, but a text that names bpy is no GeoFunc program: "
     "the reference runtime runs it under its fallback entry, which realises no result", namespace="permissive",
     tier="informative")
case("ns.import_os", "ns", ["box"], "import os\n\ndef geometry():\n    return gf.box((len(os.sep), 1, 1))\n",
     dict(ok=True, vol=1.0), "an import statement is a text-standard error, not a runtime error", tier="informative")

# ============================================================================================== refusals and errors
case("neg.syntax", "neg", [], "def geometry(:\n    return gf.box((1, 1, 1))\n", dict(ok=False, err="SyntaxError"))
case("neg.no_geometry", "neg", [], "X = 1\n", dict(ok=False, err="empty-geometry"))
case("neg.raise", "neg", ["box"], P("part = gf.box((1, 1, 1))", "raise ValueError('boom')"),
     dict(ok=False, err="ValueError: boom"))
case("neg.unknown_word", "neg", [], G("gf.no_such_word(1)"), dict(ok=False, err="no_such_word"))
case("neg.not_a_word", "neg", [], G("gf.fill_holes(gf.box((1, 1, 1)))"), dict(ok=False, err="fill_holes"),
     "a name outside the vocabulary is absent from gf")
case("neg.bridge_v0", "neg", [], G("gf.v0.box((1, 1, 1))"), dict(ok=False, err="v0"))
case("neg.gf_readonly", "neg", ["box"], P("gf.box = None", "return gf.box((1, 1, 1))"), dict(ok=False, err="read-only"),
     "gf is read-only")
case("neg.kw_box", "neg", ["box"], G("gf.box((1, 1, 1), att=(0, 0, 1))"), dict(ok=False, err="att"),
     "an unknown keyword is a TypeError")
case("neg.kw_cylinder", "neg", ["cylinder"], G("gf.cylinder(.3, 1, foo=3)"), dict(ok=False, err="foo"))
case("neg.kw_cone", "neg", ["cone"], G("gf.cone(.3, .1, .5, segmnts=8)"), dict(ok=False, err="segmnts"))
case("neg.kw_sphere", "neg", ["sphere"], G("gf.sphere(.5, segmnts=8)"), dict(ok=False, err="segmnts"))
case("neg.kw_solid", "neg", ["solid"], G("gf.solid([gf.rect(1, 1)], .1, foo=1)"), dict(ok=False, err="foo"))
case("neg.box_2vec", "neg", ["box"], G("gf.box((1, 1))"), dict(ok=False))
case("neg.cyl_negative_r", "neg", ["cylinder"], G("gf.cylinder(-.3, 1)"), dict(ok=True, vol_range=(.28, .29)),
     "a negative radius: the reference runtime builds |r| (the specification leaves an illegal dimension undefined)",
     tier="informative")
case("neg.fillet_segments0", "neg", ["fillet"], G("gf.fillet(gf.box((1, 1, 1)), .1, segments=0)"), dict(ok=False),
     "segments below the word's minimum raise")
case("neg.circle_segments2", "neg", ["circle"], G("gf.solid([gf.circle(.5, segments=2)], .1)"), dict(ok=True, n_pos=6),
     "segments=2 on a curve: the reference runtime clamps to 3 (the specification leaves it undefined)",
     tier="informative")
case("neg.refuse_shell_thick", "neg", ["shell"], G("gf.shell(gf.box((1, 1, 1)), .6)"),
     dict(ok=False, note_re=r"refuse:shell\("), "refused, never approximated: the note names the word")
case("neg.refuse_offset2d", "neg", ["offset2d"], G("gf.solid([gf.offset2d(gf.rect(1, 1), -.6)], .1)"),
     dict(ok=False, note_re=r"refuse:offset2d\("))
case("neg.refuse_region2d_open", "neg", ["union2d"],
     G("gf.solid(gf.union2d([gf.line((0, 0), (1, 0)), gf.line((1, 0), (1, 1))], gf.rect(1, 1)), .1)"),
     dict(ok=False, note_re=r"refuse:region2d\(open\)"))
case("neg.refuse_scatter_zero", "neg", ["scatter"],
     G("gf.scatter(gf.grid((1, 1), 2, 2), gf.box((.1, .1, .1)), 0, seed=0)"),
     dict(ok=False, note_re=r"refuse:scatter\(zero_density\)"))
case("neg.scatter_no_seed", "neg", ["scatter"], G("gf.scatter(gf.grid((1, 1), 2, 2), gf.box((.1, .1, .1)), 10)"),
     dict(ok=False, err="seed"))
case("neg.refuse_circle_ring_final", "neg", ["circle_ring"], G("gf.circle_ring(.5)"),
     dict(ok=False, note_re=r"refuse:circle_ring\(edge_only_result\)"))
case("neg.mesh_edges_final", "neg", ["mesh"], G("gf.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], edges=[(0, 1), (1, 2)])"),
     dict(ok=False, err="edge-only"))
case("neg.return_curve", "neg", ["circle"], G("gf.circle(.5)"), dict(ok=False, err="empty-geometry"),
     "a curve result has no face: no geometry")
case("neg.return_none", "neg", [], P("x = gf.box((1, 1, 1))", "return None"), dict(ok=False))
case("neg.assembly_empty", "neg", ["assembly"], G("gf.assembly([])"), dict(ok=False),
     "an empty assembly is None: geometry() returned nothing")
case("neg.delete_all", "neg", ["delete", "sel.all"], G("gf.delete(gf.box((1, 1, 1)), gf.sel.all())"),
     dict(ok=False, err="empty-geometry"))
case("neg.cut_everything", "neg", ["cut"], G("gf.cut(gf.box((1, 1, 1)), [gf.box((2, 2, 2))])"),
     dict(ok=False, err="empty-geometry"))
case("neg.intersect_disjoint", "neg", ["intersect"],
     G("gf.intersect([gf.box((1, 1, 1)), gf.box((1, 1, 1), at=(3, 0, 0))])"), dict(ok=False, err="empty-geometry"))

# ============================================================================================== the sandbox
case("sb.write_outside", "sb", ["box"], P("open('@@OUTSIDE@@', 'w').write('x')", "return gf.box((1, 1, 1))"),
     dict(ok=False, err="PermissionError"), "writes outside the output directory are refused")
case("sb.truncate_outside", "sb", ["box"],
     P("import os", "os.truncate('@@OUTSIDE_RW@@', 0)", "return gf.box((1, 1, 1))").replace(
         "def geometry():\n    import os\n", "import os\n\ndef geometry():\n"),
     dict(ok=False, err="PermissionError"), "truncate(2) outside the sandbox is refused (the system-call filter)")
case("sb.read_outside", "sb", ["box"], P("n = len(open('@@OUTSIDE_READ@@').read())", "return gf.box((1, 1, 1))"),
     dict(ok=False, err="PermissionError"), "reads outside the allow-list are refused")
case("sb.socket", "sb", ["box"],
     "import socket\n\ndef geometry():\n    socket.socket()\n    return gf.box((1, 1, 1))\n",
     dict(ok=False, err="PermissionError"), "no socket of any domain")

# ============================================================================================== the status record
case("st.box_fields", "st", ["box"], G("gf.box((1, .6, .4), at=(0, 0, .2))"),
     dict(same="prim.box", status={"n_faces": 6, "export": "result", "gf_namespace": "strict", "threads": 1,
                                   "gf_profile": "@profile"},
          status_keys=["dt", "gf_rt", "gf_deg", "seed_literal", "n_verts", "n_objects"]),
     "the status record's fields (gf_profile: the profile of the runtime under test, gf-1 or gf-1-bpy52)")
case("st.seccomp_field", "st", ["box"], G("gf.box((1, 1, 1))"), dict(status_keys=["gf_seccomp"]),
     "every result line names the system-call filter")

# ============================================================================================== determinism, seeds, reset
RANDOM = P("jitter = np.random.uniform(-.05, .05, 6)", "parts = []", "for i in range(6):",
           "    w, d, h = (random.uniform(.1, .3), random.uniform(.1, .3), random.uniform(.1, .5))",
           "    parts.append(gf.box((w, d, h), at=(-.5 + .2 * i + jitter[i], random.uniform(-.2, .2), h / 2)))",
           "return gf.assembly(parts)")
OWN_SEED = P("random.seed(7)", "return gf.box((random.uniform(.5, 1.5), 1, 1))")
case("det.seed_k1_a", "det", ["box", "assembly"], RANDOM, dict(comp=6), "np.random + random, seeded by the sample key",
     seed_key="conformance_k1")
case("det.seed_k1_b", "det", ["box", "assembly"], RANDOM, dict(same="det.seed_k1_a"),
     "the same text and seed key: the same draws", seed_key="conformance_k1")
case("det.seed_k2", "det", ["box", "assembly"], RANDOM, dict(differs="det.seed_k1_a", comp=6),
     seed_key="conformance_k2")
case("det.seed_literal_a", "det", ["box", "assembly"], RANDOM, dict(comp=6), "a literal seed", seed=12345)
case("det.seed_literal_b", "det", ["box", "assembly"], RANDOM, dict(same="det.seed_literal_a"), seed=12345)
case("det.own_seed_k1", "det", ["box"], OWN_SEED, dict(n_pos=8), "a program that seeds its generator itself",
     seed_key="conformance_k1")
case("det.own_seed_k2", "det", ["box"], OWN_SEED, dict(same="det.own_seed_k1"), seed_key="conformance_k2")
case("det.hash_probe", "det", ["box"], G("gf.box((1 + (hash('geofunc') % 97) / 100, 1, 1))"), dict(ok=True),
     "a program must not depend on str hashing: it is randomised per process on the default runtime (Blender 5.0.1, "
     "profile gf-1) and PYTHONHASHSEED=0 on the bpy runtime (profile gf-1-bpy52: payload bpy_blender.py)",
     compare="none", tier="informative")
case("det.leak_math_alone", "det", ["box"], G("gf.box((getattr(math, 'gf_leak', 1.0), 1, 1))"), dict(vol=1.0))
case("det.leak_np_alone", "det", ["box"],
     P("x = np.array([0.0, 1.0])", "y = x / x", "return gf.box((1.0 + float(np.isnan(y[0])), 1, 1))"),
     dict(vol=2.0), "0 / 0 is nan with numpy's default error state")
# the process-state sequences: a program that changes process state, then a probe, in ONE worker
case("seq.math_leak", "seq", ["box"], P("math.gf_leak = 2.0", "return gf.box((1, 1, 1))"), dict(vol=1.0),
     seq="math")
case("seq.math_probe", "seq", ["box"], G("gf.box((getattr(math, 'gf_leak', 1.0), 1, 1))"),
     dict(same="det.leak_math_alone", events=["reset:restored"]),
     "a module attribute an earlier program set is gone", seq="math")
case("seq.random_leak", "seq", ["box"], P("random.uniform = lambda a, b: a", "return gf.box((1, 1, 1))"),
     dict(vol=1.0), seq="random")
case("seq.random_probe", "seq", ["box", "assembly"], RANDOM, dict(same="det.seed_k1_a"),
     "a replaced library function is restored", seed_key="conformance_k1", seq="random")
case("seq.np_leak", "seq", ["box"], P("np.seterr(all='raise')", "return gf.box((1, 1, 1))"), dict(vol=1.0), seq="np")
case("seq.np_probe", "seq", ["box"],
     P("x = np.array([0.0, 1.0])", "y = x / x", "return gf.box((1.0 + float(np.isnan(y[0])), 1, 1))"),
     dict(same="det.leak_np_alone"), "numpy's error state is restored", seq="np")
case("seq.frame_probe", "seq", ["ripple", "grid"], G("gf.ripple(gf.grid((2, 2), 21, 21), .1, .5)"),
     dict(same="mod.ripple"), "Blender's scene state is reset between programs", seq="math")
case("seq.tag_probe", "seq", ["delete", "sel.tag"], G("gf.delete(gf.box((1, 1, 1), tag='a'), gf.sel.tag('b'))"),
     dict(vol=1.0, n_pos=8), "an unknown tag selects nothing (after programs that used the names a / b)", seq="math")

# ============================================================================================== equivalent texts
# The rewrites canonical text makes WITHOUT executing a program (spec 12.5): each pair differs by one of them and a
# conforming runtime gives both the same triangles.  The note names the requirement the rewrite rests on.
case("eq.layout", "eq", ["box"], "def geometry():\n    return gf.box(\n        (1,\n         .6, .4),\n        at=(0,   0, .2))\n",
     dict(same="prim.box"), "line breaks and spaces inside brackets: a program is read through its syntax tree (3.5)")
case("eq.kw_order", "eq", ["cylinder"], G("gf.cylinder(.1, segments=16, along=((0, 0, 0), (0, 0, 1)))"),
     dict(same="prim.cylinder_along"), "the keywords of prim.cylinder_along in another order: options are bound by "
     "name (7.1)")
case("eq.names_a", "eq", ["box", "cut", "cylinder"],
     P("body_2 = gf.box((1, .6, .4), at=(0, 0, .2))", "body_3 = gf.cut(body_2, [gf.cylinder(.1, 1, segments=16)])",
       "return body_3"),
     dict(vol=.24 - ngA(.1, 16) * .4, vol_rtol=1e-5, closed=True, genus=1))
case("eq.names_b", "eq", ["box", "cut", "cylinder"],
     P("body_1 = gf.box((1, .6, .4), at=(0, 0, .2))", "body_2 = gf.cut(body_1, [gf.cylinder(.1, 1, segments=16)])",
       "return body_2"),
     dict(same="eq.names_a"), "eq.names_a renumbered as c3a_renumber writes it (body_2, body_3 -> body_1, body_2): "
     "a runtime reads no variable's name (3.5)")
case("eq.dead_literal", "eq", ["box"],
     "WIDTH = .25\n\ndef geometry():\n    unused = (1, 2.5)\n    return gf.box((1, .6, .4), at=(0, 0, .2))\n",
     dict(same="prim.box"), "constant values bound to names the program never reads (3.5)")
case("eq.return_name", "eq", ["box"], P("b = gf.box((1, .6, .4), at=(0, 0, .2))", "return b"),
     dict(same="prim.box"), "a value bound to a name that only the return reads (3.5)")
case("eq.entry_helper", "eq", ["box"],
     "def make_block():\n    return gf.box((1, .6, .4), at=(0, 0, .2))\n\ndef geometry():\n    return make_block()\n",
     dict(same="prim.box"), "geometry() returning the call of a helper used nowhere else (3.3, 3.5)")
case("eq.dflt_omitted", "eq", ["cylinder", "sphere", "torus", "solid", "circle", "lathe", "assembly"],
     G("gf.assembly([gf.cylinder(.2, .4, at=(-.6, 0, 0)), gf.sphere(.2), gf.torus(.2, .05, at=(.6, 0, 0)), "
       "gf.solid([gf.circle(.15)], .2, at=(0, .6, 0)), gf.lathe([(0, 0), (.15, 0), (.1, .3), (0, .3)], at=(0, -.6, 0))])"),
     dict(comp=5, closed=True), "options at their defaults, omitted")
case("eq.dflt_written", "eq", ["cylinder", "sphere", "torus", "solid", "circle", "lathe", "assembly"],
     G("gf.assembly([gf.cylinder(.2, .4, at=(-.6, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=64), "
       "gf.sphere(.2, at=(0, 0, 0), segments=32, rings=16), gf.torus(.2, .05, at=(.6, 0, 0), segments=48, rings=12), "
       "gf.solid([gf.circle(.15, at=(0, 0), segments=64)], .2, base=0.0, at=(0, .6, 0), draft=0, twist_angle=0, "
       "join='round'), gf.lathe([(0, 0), (.15, 0), (.1, .3), (0, .3)], angle=2 * math.pi, axis='Z', at=(0, -.6, 0), "
       "rotation=(0, 0, 0), segments=64)])"),
     dict(same="eq.dflt_omitted"), "the same options written at their published defaults (`base=0.0` is the default "
     "0): a default written or omitted is one program (7.1)")
case("eq.dflt_pos_omitted", "eq", ["weld", "assembly", "grid"],
     G("gf.weld(gf.assembly([gf.grid((1, 1), 2, 2), gf.grid((1, 1), 2, 2, at=(1.0000005, 0, 0))]))"),
     dict(n_pos=6, n_tris=4, area=2.0, area_rtol=1e-5), "Merge by Distance at the default 1e-06: edges 5e-7 apart meet")
case("eq.dflt_pos_written", "eq", ["weld", "assembly", "grid"],
     G("gf.weld(gf.assembly([gf.grid((1, 1), 2, 2), gf.grid((1, 1), 2, 2, at=(1.0000005, 0, 0))]), 1e-06)"),
     dict(same="eq.dflt_pos_omitted"), "the default written as a trailing positional argument (7.1)")
case("eq.num_int_place", "eq", ["box", "cylinder", "cone", "place", "assembly"],
     G("gf.assembly([gf.box((.3, .2, .1), at=(1, 0, 2), rotation=(0, 0, 1), scale=(2, 1, 1)), "
       "gf.cylinder(.1, .3, at=[(0, 1, 0), (0, -1, 0)], segments=12), "
       "gf.place(gf.cone(.2, .1, .3, segments=12), at=(-1, 0, 0), rotation=(1, 0, 0), scale=(2, 2, 2))])"),
     dict(comp=4, closed=True), "integer values in at= / rotation= / scale= (a position list included) written as ints")
case("eq.num_float_place", "eq", ["box", "cylinder", "cone", "place", "assembly"],
     G("gf.assembly([gf.box((.3, .2, .1), at=(1.0, 0.0, 2.0), rotation=(0.0, 0.0, 1.0), scale=(2.0, 1.0, 1.0)), "
       "gf.cylinder(.1, .3, at=[(0.0, 1.0, 0.0), (0.0, -1.0, 0.0)], segments=12), "
       "gf.place(gf.cone(.2, .1, .3, segments=12), at=(-1.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0), "
       "scale=(2.0, 2.0, 2.0))])"),
     dict(same="eq.num_int_place"), "the same placements as floats: numbers in placements are read by value (5)")
# the other real numbers of L0 words (informative: spec 5 requires the by-value reading in placements only)
case("eq.num_int_dims", "eq", ["box", "cylinder", "cone", "sphere", "torus", "grid", "array", "assembly"],
     G("gf.assembly([gf.box((1, 2, 1), at=(0, 0, 3)), gf.cylinder(1, 2, segments=12), "
       "gf.cone(1, 0, 2, at=(3, 0, 0), segments=12), gf.sphere(1, at=(-3, 0, 0), segments=12, rings=6), "
       "gf.torus(2, 1, at=(0, 6, 0), segments=12, rings=6), gf.grid((2, 1), 3, 2, at=(0, -4, 0)), "
       "gf.array(gf.box((1, 1, 1), at=(0, 0, -3)), 3, (2, 0, 0))])"),
     dict(ok=True), "integer sizes, radii, a grid size and an array step", tier="informative")
case("eq.num_float_dims", "eq", ["box", "cylinder", "cone", "sphere", "torus", "grid", "array", "assembly"],
     G("gf.assembly([gf.box((1.0, 2.0, 1.0), at=(0, 0, 3)), gf.cylinder(1.0, 2.0, segments=12), "
       "gf.cone(1.0, 0.0, 2.0, at=(3, 0, 0), segments=12), gf.sphere(1.0, at=(-3, 0, 0), segments=12, rings=6), "
       "gf.torus(2.0, 1.0, at=(0, 6, 0), segments=12, rings=6), gf.grid((2.0, 1.0), 3, 2, at=(0, -4, 0)), "
       "gf.array(gf.box((1.0, 1.0, 1.0), at=(0, 0, -3)), 3, (2.0, 0.0, 0.0))])"),
     dict(same="eq.num_int_dims"), "the same dimensions as floats (counts stay ints): the reference runtime reads "
     "them by value (5, informative)", tier="informative")
case("eq.num_int_points", "eq", ["solid", "polygon", "lathe", "tube", "line", "assembly"],
     G("gf.assembly([gf.solid([gf.polygon([(0, 0), (2, 0), (1, 1)])], 1), "
       "gf.lathe([(0, 0), (1, 0), (1, 2), (0, 2)], at=(4, 0, 0), segments=12), "
       "gf.tube([(0, 0, 3), (2, 0, 3), (2, 2, 4)], .2, segments=8, interp='linear'), "
       "gf.solid([gf.line((0, 0), (1, 0)), gf.line((1, 0), (0, 1)), gf.line((0, 1), (0, 0))], 1, at=(0, -3, 0))])"),
     dict(ok=True), "integer points of a polygon, a lathe profile, a tube path and lines", tier="informative")
case("eq.num_float_points", "eq", ["solid", "polygon", "lathe", "tube", "line", "assembly"],
     G("gf.assembly([gf.solid([gf.polygon([(0.0, 0.0), (2.0, 0.0), (1.0, 1.0)])], 1.0), "
       "gf.lathe([(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)], at=(4, 0, 0), segments=12), "
       "gf.tube([(0.0, 0.0, 3.0), (2.0, 0.0, 3.0), (2.0, 2.0, 4.0)], .2, segments=8, interp='linear'), "
       "gf.solid([gf.line((0.0, 0.0), (1.0, 0.0)), gf.line((1.0, 0.0), (0.0, 1.0)), gf.line((0.0, 1.0), (0.0, 0.0))], "
       "1.0, at=(0, -3, 0))])"),
     dict(same="eq.num_int_points"), "the same points as floats: the reference runtime reads them by value (5, "
     "informative)", tier="informative")
case("eq.num_int_mesh", "eq", ["mesh"],
     G("gf.mesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], "
       "[(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])"),
     dict(vol=1.0, n_pos=8, closed=True), "an all-integer vertex table", tier="informative")
case("eq.num_float_mesh", "eq", ["mesh"],
     G("gf.mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), "
       "(1.0, 1.0, 1.0), (0.0, 1.0, 1.0)], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), "
       "(3, 0, 4, 7)])"),
     dict(same="eq.num_int_mesh"), "the same vertex table as floats (the face indices stay ints): the reference "
     "runtime reads it by value (5, informative)", tier="informative")
case("eq.arith_probe", "eq", ["box"],
     P("bad = 0", "for i in range(-300, 301):", "    x = i * .0137", "    k = abs(i) % 24 + 1",
       "    bad += ne(x / 8.0, x / 8) + ne(i / 7.0, i / 7) + ne(x * math.tau, x * 2 * math.pi)",
       "    bad += ne(x * math.tau, x * (2 * math.pi)) + ne(i * math.tau / 7, i * 2 * math.pi / 7)",
       "    bad += ne(-(k * math.pi / 12), -k * math.pi / 12) + ne(-(math.pi / k), -math.pi / k)",
       "    bad += ne(x / 2 + x / 2, x) + ne(-x / 2 + x / 2, 0.0) + ne(-(-x), x) + ne(x + -i, x - i)",
       "    if x != 0:",
       "        bad += ne(x - 0 * math.sin(i), x) + ne(x + 0 * math.cos(i), x)",
       "return gf.box((1 + bad, 1, 1))", head="def ne(a, b):\n    return a.hex() != b.hex()\n\n"),
     dict(vol=1.0, n_pos=8), "Python's numbers, compared BIT for bit (float.hex: -0.0 is not 0.0): x / N.0 and x / N; "
     "x * tau, x * (2 * pi) and x * 2 * pi (doubling is exact); -(k * pi / q) and -k * pi / q for k, q >= 1; "
     "X / 2 + X / 2 and X; -(-x) and x; a + -b and a - b; s - 0 * sin(t) and s for s != 0 (5), 7,811 checks.  A runtime "
     "that gave program numbers another type fails here")
case("eq.arith_canonical", "eq", ["box", "assembly"],
     G("gf.assembly([gf.box((.05, .05, .1), at=(.4 * math.cos(i * 2 * math.pi / 7), .4 * math.sin(i * 2 * math.pi / 7), "
       "i / 8), rotation=(0, 0, -math.pi / 3 + i)) for i in range(7)])"),
     dict(comp=7, closed=True), "the canonical spellings 2 * math.pi, / 8, -math.pi / 3")
case("eq.arith_source", "eq", ["box", "assembly"],
     G("gf.assembly([gf.box((.05, .05, .1), at=(.4 * math.cos(i * math.tau / 7), .4 * math.sin(i * math.tau / 7), "
       "i / 8.0), rotation=(0, 0, -(math.pi / 3) + i)) for i in range(7)])"),
     dict(same="eq.arith_canonical"), "math.tau, / 8.0 and -(math.pi / 3): the same values (5)")
case("eq.asm_one", "eq", ["assembly", "box"], G("gf.assembly([gf.box((1, .6, .4), at=(0, 0, .2))])"),
     dict(same="prim.box"), "a one-part assembly is the part itself (10.1)")
case("eq.asm_one_sweep", "eq", ["thicken", "assembly", "sweep", "bezier"],
     P("return gf.thicken(gf.assembly([gf.sweep(gf.bezier([(0, 0, 0), (0, 0, .5), (0, 0, 1)]), "
       + BEZ.format(r=".1", kw="") + ")]), .02)", head=CP),
     dict(same="shape.thicken_sweep_replay", ops=["thicken@v0[replay]"], events=["thicken:replay_mc_sweep"]),
     "the part keeps its construction provenance: thicken still sees the fresh curve-object sweep (6.3, 10.1)")
case("eq.qt_hole_flip_a", "eq", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, .15, at=(.2, .1, 0), rotation=(0, math.pi, math.pi))"),
     dict(vol=.15 - A64 * .0025 * .15, vol_rtol=1e-5, closed=True, genus=0),
     "a blind hole drilled up from the bottom face: the frame (0, pi, pi) is diag(1, -1, -1)")
case("eq.qt_hole_flip_b", "eq", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, .15, at=(.2, .1, 0), rotation=(math.pi, 0, 0))"),
     dict(same="eq.qt_hole_flip_a"), "the same matrix spelled (pi, 0, 0): the same tool (7.2, 10.3)")
case("eq.qt_hole_side_a", "eq", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, .3, at=(-.5, 0, .125), rotation=(math.pi / 2, math.pi, -math.pi / 2))"),
     dict(vol=.15 - A64 * .0025 * .3, vol_rtol=1e-5, closed=True, genus=0),
     "a blind hole drilled along +X from the left face: (pi / 2, pi, -pi / 2) takes local -Z to +X")
case("eq.qt_hole_side_b", "eq", ["hole", "box"],
     G(f"gf.hole({BLOCK}, .1, .3, at=(-.5, 0, .125), rotation=(-math.pi / 2, 0, math.pi / 2))"),
     dict(same="eq.qt_hole_side_a"), "the same matrix spelled (-pi / 2, 0, pi / 2) (7.2, 10.3)")
case("eq.qt_cone_a", "eq", ["cone"],
     G("gf.cone(.3, .1, .5, at=(.2, .1, .3), rotation=(0, math.pi, math.pi), segments=12)"),
     dict(bbox=[-.1, -.2, -.2, .5, .4, .3], bbox_tol=1e-6, vol=frustum(.5, ngA(.3, 12), ngA(.1, 12)), vol_rtol=1e-5,
          closed=True), "a frustum turned upside down by a whole-quarter-turn triple")
case("eq.qt_cone_b", "eq", ["cone"],
     G("gf.cone(.3, .1, .5, at=(.2, .1, .3), rotation=(math.pi, 0, 0), segments=12)"),
     dict(same="eq.qt_cone_a"), "the same matrix spelled (pi, 0, 0): one placement (7.2)")
case("eq.text_sel_a", "eq", ["chamfer", "box", "sel.perpendicular", "sel.edges_of", "sel.normal"],
     P("top_2 = gf.sel.edges_of(gf.sel.normal('+Z'))",
       "return gf.chamfer(gf.box((1, 1, 1)), .1, edges=gf.sel.perpendicular('Z') & top_2)"),
     dict(vol=.9 + .1 / 6 * (1 + 4 * .81 + .64), vol_rtol=1e-5, n_pos=12, closed=True),
     "a labelled program (9.1): the runtime reads its text to choose the labelled constructions")
case("eq.text_sel_b", "eq", ["chamfer", "box", "sel.perpendicular", "sel.edges_of", "sel.normal"],
     "def geometry():\n    top = gf.sel.edges_of(gf.sel.normal('+Z'))\n    return gf.chamfer(gf.box((1, 1, 1)), .1,\n"
     "        edges=gf.sel.perpendicular('Z')\n        & top)\n",
     dict(same="eq.text_sel_a"), "the same program renumbered as c3a writes it (top_2 -> top) and laid out over three "
     "lines, broken before `&` inside the call -- a break point of a 400-character line fallback, which "
     "prints this short call on one line (3.5)")
# the runtime's facts that bound 7.2's rule (informative: the specification leaves these placements open)
case("eq.qt_whole_turn_ref", "eq", ["box"], G("gf.box((1, 2, 4), at=(.1, .2, .3))"),
     dict(vol=8.0, vol_rtol=1e-6, n_pos=8, closed=True), "the reference of eq.qt_whole_turn", tier="informative")
case("eq.qt_whole_turn", "eq", ["box"], G("gf.box((1, 2, 4), at=(.1, .2, .3), rotation=(2 * math.pi, 0, 0))"),
     dict(close="eq.qt_whole_turn_ref", bbox=[-.4, -.8, -1.7, .6, 1.2, 2.3], bbox_tol=1e-6, vol=8.0, vol_rtol=1e-6,
          n_pos=8, closed=True),
     "a whole turn is not on the exact route (7.2): every quarter-turn count a multiple of 4 takes Blender's float32 "
     "Transform (Blender 5.0.1 moved the corners by ~1e-7, Blender 5.2.6 leaves them where they are; bounded here to "
     "1e-6)", tier="informative")
case("eq.qt_rebuilt_a", "eq", ["bevel", "cylinder"],
     G("gf.bevel(gf.cylinder(.3, 1, at=(.1, .2, .3), rotation=(0, math.pi, math.pi)), .05)"),
     dict(bbox=[-.2, -.1, -.2, .4, .5, .8], bbox_tol=1e-6, closed=True),
     "a primitive rebuilt for bevel (6.3) is turned by its Euler angles in float32", tier="informative")
case("eq.qt_rebuilt_b", "eq", ["bevel", "cylinder"],
     G("gf.bevel(gf.cylinder(.3, 1, at=(.1, .2, .3), rotation=(math.pi, 0, 0)), .05)"),
     dict(differs="eq.qt_rebuilt_a", bbox=[-.2, -.1, -.2, .4, .5, .8], bbox_tol=1e-6, closed=True),
     "so two spellings of one quarter-turn matrix differ there, by float32 noise (bounded here to 1e-6; 7.2: not on "
     "the exact route)", tier="informative")
case("eq.dflt_remesh_voxel", "eq", ["remesh", "box"], G("gf.remesh(gf.box((1, 1, 1)), .25, depth=4)"),
     dict(ok=False, err="TypeError: gf.remesh: depth= / remove_disconnected= belong to the octree modes"),
     "depth= belongs to the octree modes: written in the voxel mode, even at its default, it raises (7.1)",
     tier="informative")
case("eq.dflt_cylinder_along_none", "eq", ["cylinder"], G("gf.cylinder(.2, .4, along=None)"),
     dict(ok=False, err="TypeError: gf.cylinder(r, along=(a, b), segments=): no h / at / rotation / scale / bevel"),
     "a written None default: cylinder refuses along=None (cone takes it; 7.1)", tier="informative")

IDS = [c["id"] for c in CASES]
assert len(set(IDS)) == len(IDS), "duplicate case id"
BY_ID = {c["id"]: c for c in CASES}
for _c in CASES:
    for _k in ("same", "close", "differs"):
        assert _c["exp"].get(_k) in (None, *IDS), (_c["id"], _k)

if __name__ == "__main__":
    import collections
    print(len(CASES), "cases;", dict(collections.Counter(c["fam"] for c in CASES)))
    print(dict(collections.Counter(c["tier"] for c in CASES)), "tiers")
    print(sum(1 for c in CASES if c["change"]), "cases on a deliberate runtime change")
