# SPDX-License-Identifier: Apache-2.0
"""gf.gn bindings of the nodes Blender 5.2 changed (docs/spec.md 15.2), and the UV sphere's canonical order, on the
runtime under test (harness.runtime_under_test): both runtimes must give each program GeoFunc 1.0's meaning -- the
analytic values below -- or, for the List node Blender 5.2 removed, refuse it clearly on the bpy runtime.  Needs a
runtime ($GEOFUNC_BLENDER, or $GEOFUNC_RUNTIME=bpy with the bpy runtime)."""
import math
import os
import shutil
import sys
import tempfile
import unittest

import geofunc
from geofunc.exec import sandbox as S
from harness import expect, real_blender, runtime_under_test

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "conformance"))
import measure as M  # noqa: E402

LANDLOCK = S.landlock_abi() > 0 and S.seccomp_supported() is None
RING = 16 * math.sin(2 * math.pi / 32) * (1 - .25)            # 32-gon circles of radius 1 and .5, even-odd filled

# name -> (program, what the result must be on every runtime; per-runtime overrides under "binary" / "bpy")
CASES = {
    # Compare: INT with an Epsilon given (5.0.1: present, disabled; 5.2: no such socket, absorbed) -> 5 of 9 faces go
    "compare_int_epsilon": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=3, size_y=3, vertices_x=4, vertices_y=4).mesh
    sel = gf.gn.func.compare_node(gf.gn.geo.input_index(), 5, operation='LESS_THAN', data_type='INT', epsilon=.5)
    return gf.gn.geo.delete_geometry(g, selection=sel, domain='FACE')
""", {"n_tris": 8}),
    # Switch on geometry (5.2's default type is FLOAT; the binding resolves it from the inputs)
    "switch_geometry": ("""
def geometry():
    return gf.gn.func.switch(True, gf.box((1, 1, 1)), gf.box((2, 1, 1)))
""", {"size_x": 2.0}),
    "index_switch_geometry": ("""
def geometry():
    return gf.gn.func.index_switch(gf.box((1, 1, 1)), gf.box((3, 1, 1)), index=1)
""", {"size_x": 3.0}),
    # Mix (float): the binding's factor; and a raw Mix node with its Factor unset -- 5.0.1's 0.5 (5.2's 1.0 pinned back)
    "mix_float": ("""
def geometry():
    x = gf.gn.math.mix(0.0, 4.0, .25)
    return gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=gf.gn.math.combine_xyz(x=x))
""", {"center_x": 1.0}),
    "mix_default_factor": ("""
def geometry():
    x = gf.gn.node('ShaderNodeMix', {'A': 0.0, 'B': 4.0}, {'data_type': 'FLOAT'})
    return gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=gf.gn.math.combine_xyz(x=x))
""", {"center_x": 2.0}),
    # Random Value (5.2 builds the sockets of the data type only): FLOAT, INT, FLOAT_VECTOR, BOOLEAN
    "random_float": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=1, size_y=1, vertices_x=8, vertices_y=8).mesh
    return gf.gn.geo.set_position(g, offset=gf.gn.math.combine_xyz(z=gf.gn.func.random_value(min=.2, max=.3, seed=3)))
""", {"z_in": (.2, .3)}),
    "random_int": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=1, size_y=1, vertices_x=8, vertices_y=8).mesh
    return gf.gn.geo.set_position(g, offset=gf.gn.math.combine_xyz(z=gf.gn.func.random_value(min=2, max=5, seed=1)))
""", {"z_in": (2, 5), "z_integer": True}),
    "random_vector": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=1, size_y=1, vertices_x=8, vertices_y=8).mesh
    return gf.gn.geo.set_position(g, offset=gf.gn.func.random_value(min=(0, 0, 1), max=(0, 0, 2), seed=2))
""", {"z_in": (1, 2), "size_x": 1.0}),
    "random_boolean": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=1, size_y=1, vertices_x=9, vertices_y=9).mesh
    return gf.gn.geo.delete_geometry(g, selection=gf.gn.func.random_boolean(.5, seed=4), domain='FACE')
""", {"n_tris_between": (2, 126)}),
    # Rotate Euler: EULER, and AXIS_ANGLE (5.2: Axis / Angle only in that mode)
    "rotate_euler": ("""
def geometry():
    r = gf.gn.func.rotate_euler((0, 0, 0), (0, 0, math.pi / 2))
    return gf.gn.geo.transform(geometry=gf.box((2, 1, 1)), rotation=r)
""", {"size_x": 1.0}),
    "rotate_euler_axis_angle": ("""
def geometry():
    r = gf.gn.func.rotate_euler_node(rotation=(0, 0, 0), axis=(0, 0, 1), angle=math.pi / 2, rotation_type='AXIS_ANGLE')
    return gf.gn.geo.transform(geometry=gf.box((2, 1, 1)), rotation=r)
""", {"size_x": 1.0}),
    # Capture Attribute (5.2: a Selection input, default true = everywhere, as 5.0.1)
    "capture_attribute": ("""
def geometry():
    g = gf.gn.geo.mesh_grid(size_x=2, size_y=2, vertices_x=3, vertices_y=3).mesh
    cap = gf.gn.geo.capture_attribute(geometry=g, p=gf.gn.geo.input_position())
    moved = gf.gn.geo.transform(geometry=cap.geometry, translation=(5, 0, 0))
    return gf.gn.geo.set_position(moved, position=cap.p)
""", {"x_range": (-1.0, 1.0)}),
    # Fill Curve (5.2: a Fill Rule input, default Even-Odd = 5.0.1's): two concentric circles fill as a ring
    "fill_curve_ring": ("""
def geometry():
    c = gf.gn.geo.join_geometry([gf.gn.geo.curve_circle(radius=1.0), gf.gn.geo.curve_circle(radius=.5)])
    return gf.gn.geo.fill_curve(c)
""", {"area": RING}),
    # Subdivision Surface (5.2: a Quality input, default 3 = 5.0.1's): a cube at level 1, 24 quads
    "subdivision_surface": ("""
def geometry():
    return gf.gn.geo.subdivision_surface(gf.box((1, 1, 1)), level=1, uv_smooth='KEEP_BOUNDARIES')
""", {"n_tris": 48, "closed": True}),
    # Realize Instances (5.2: realize_to_point_domain, pinned off where the runtime builds the node itself)
    "realize_instances": ("""
def geometry():
    pts = gf.gn.geo.mesh_line(start_location=(0, 0, 0), offset=(2, 0, 0), count=3)
    return gf.gn.geo.realize_instances(gf.gn.geo.instance_on_points(pts, gf.box((1, 1, 1))))
""", {"comp": 3, "size_x": 5.0}),
    # the List node: 5.0.1 has it; Blender 5.2 removed it -- a clear refusal on the bpy runtime
    "make_list": ("""
def geometry():
    n = gf.gn.geo.list_length(gf.gn.geo.make_list(count=3, value=1.0))
    return gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=gf.gn.math.combine_xyz(x=n))
""", {"binary": {"ok": True}, "bpy": {"error_starts": "NotImplementedError: gf.gn.geo.make_list: the node "
                                                     "GeometryNodeList is not available on Blender 5.2.6"}}),
    # Get List Item (5.2: data_type replaced): 5.0.1's meaning on the binary, a clear refusal on the bpy runtime
    "list_get_item": ("""
def geometry():
    i = gf.gn.geo.list_get_item(gf.gn.geo.make_list(count=3, value=2.0), index=1)
    return gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=gf.gn.math.combine_xyz(x=i))
""", {"binary": {"size_x": 1.0, "center_x": 2.0}, "bpy": {"error_starts": "NotImplementedError: gf.gn.geo.make_list"}}),
    # Get List Item's own refusal on the bpy runtime (no List node before it); on the binary the program means nothing
    "list_get_item_refused": ("""
def geometry():
    i = gf.gn.geo.list_get_item(gf.gn.geo.input_index(), index=0)
    return gf.gn.geo.transform(geometry=gf.box((1, 1, 1)), translation=gf.gn.math.combine_xyz(x=i))
""", {"binary": {"skip": "the refusal is the bpy runtime's"},
      "bpy": {"error_starts": "NotImplementedError: gf.gn.geo.list_get_item: the node GeometryNodeListGetItem is not "
                              "available on Blender 5.2.6"}}),
    # String to Curves (5.2: its properties became menu sockets, the pivot's default Midpoint): GeoFunc 1.0's pivot is
    # Bottom Left -- test_string_to_curves_pivot compares these three (the glyph "L": straight edges, so its curve's
    # control points bound it)
    "stc_plain": ("""
def geometry():
    s = gf.gn.geo.string_to_curves("L", size=1.0)
    return gf.gn.geo.fill_curve(gf.gn.geo.realize_instances(s.curve_instances))
""", {"ok": True}),
    "stc_turn_default": ("""
def geometry():
    s = gf.gn.geo.string_to_curves("L", size=1.0)
    t = gf.gn.geo.rotate_instances(s.curve_instances, rotation=(0, 0, math.pi), pivot_point=s.pivot_point)
    return gf.gn.geo.fill_curve(gf.gn.geo.realize_instances(t))
""", {"ok": True}),
    "stc_turn_midpoint": ("""
def geometry():
    s = gf.gn.geo.string_to_curves("L", size=1.0, pivot_mode='MIDPOINT')
    t = gf.gn.geo.rotate_instances(s.curve_instances, rotation=(0, 0, math.pi), pivot_point=s.pivot_point)
    return gf.gn.geo.fill_curve(gf.gn.geo.realize_instances(t))
""", {"ok": True}),
}

# the UV sphere's canonical order: three calls of the operator give the same face order (permissive namespace)
UV_SPHERE = """
def geometry():
    ops = []
    for _ in range(3):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
        ops.append([tuple(p.vertices) for p in bpy.context.active_object.data.polygons])
    bms = []
    for _ in range(3):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
        bms.append([tuple(v.index for v in f.verts) for f in bm.faces])
        bm.free()
    if any(o != ops[0] for o in ops) or any(o != bms[0] for o in bms):
        raise RuntimeError("the UV sphere's face order varies between calls")
    return gf.box((1, 1, 1))
"""


# object.transform_apply of a negative scale (permissive namespace): 5.0.1 leaves the faces as they were (signed volume
# -8 for a cube of size 2 scaled (-1, 1, 1)); Blender 5.2's corrective_flip_normals, on by default, would reverse them
# -- the runtime turns it off on 5.2 unless a call names it (compat50.install_apply_orientation_pin)
_APPLY = """
def geometry():
    bpy.ops.mesh.primitive_cube_add(size=2)
    ob = bpy.context.active_object
    ob.scale = (-1, 1, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True{named})
    me = ob.data
    vol = 0.0
    for p in me.polygons:
        vs = [me.vertices[i].co for i in p.vertices]
        for k in range(1, len(vs) - 1):
            vol += vs[0].dot(vs[k].cross(vs[k + 1])) / 6
    if {wrong}:
        raise RuntimeError(f"signed volume {{vol:.3f}} after transform_apply of a negative scale")
    return gf.box((1, 1, 1))
"""
APPLY = {
    "apply_negative_scale": (_APPLY.format(named="", wrong="vol > 0"), {"ok": True}),
    "apply_named_option": (_APPLY.format(named=", corrective_flip_normals=True", wrong="vol < 0"),
                           {"binary": {"error_starts": "TypeError"}, "bpy": {"ok": True}}),
}


class Nodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blender = real_blender()
        cls.dir = tempfile.mkdtemp(prefix="geofunc_nodes52_")
        items = [{"id": k, "text": text} for k, (text, _want) in CASES.items()]
        cls.res = geofunc.run_many(items, os.path.join(cls.dir, "out"), workers=4, blender=cls.blender, timeout=300,
                                   sandbox=LANDLOCK)
        cls.shim = geofunc.run_many([{"id": "uv_sphere", "text": UV_SPHERE}], os.path.join(cls.dir, "shim"), workers=1,
                                    blender=cls.blender, timeout=300, sandbox=LANDLOCK, strict=False)["uv_sphere"]
        cls.apply = geofunc.run_many([{"id": k, "text": t} for k, (t, _w) in APPLY.items()],
                                     os.path.join(cls.dir, "apply"), workers=2, blender=cls.blender, timeout=300,
                                     sandbox=LANDLOCK, strict=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_uv_sphere_order(self):
        """the shim that keeps the UV sphere's faces in one canonical order (h_geo cannot see an order
        change): three calls of the operator, one order"""
        rec = self.shim
        self.assertTrue(rec["ok"], f"{rec.get('error')}\n{rec.get('traceback')}")
        if runtime_under_test() == "bpy":
            self.assertTrue(rec["gf_bpy"]["uv_sphere_order_shim"])

    def test_transform_apply_orientation(self):
        """object.transform_apply of a negative scale keeps the faces as Blender 5.0.1 leaves them (GeoFunc 1.0's
        orientation) on either runtime; a call that names corrective_flip_normals gets it on Blender 5.2 (5.0.1 has no
        such option)"""
        for name, (_t, want) in APPLY.items():
            with self.subTest(case=name):
                want = dict({k: v for k, v in want.items() if k not in ("binary", "bpy")},
                            **want.get(runtime_under_test(), {}))
                rec = self.apply[name]
                if "error_starts" in want:
                    self.assertFalse(rec["ok"], rec)
                    self.assertTrue(str(rec.get("error")).startswith(want["error_starts"]), rec.get("error"))
                else:
                    self.assertTrue(rec["ok"], f"{rec.get('error')}\n{rec.get('traceback')}")
        if runtime_under_test() == "bpy":
            self.assertTrue(self.apply["apply_negative_scale"]["gf_bpy"]["apply_orientation_pin"])

    def test_string_to_curves_pivot(self):
        """String to Curves' pivot: a half turn of the glyph about its default pivot (Bottom Left, GeoFunc 1.0's) puts
        its top right where its bottom left was; about an explicit Midpoint it keeps its box"""
        bb = {}
        for k in ("stc_plain", "stc_turn_default", "stc_turn_midpoint"):
            rec = self.res[k]
            self.assertTrue(rec["ok"], f"{k}: {rec.get('error')}\n{rec.get('traceback')}")
            bb[k] = M.measure(rec["glb"])["bbox"]          # Blender's frame: the glyph lies in XY
        p, d, m = bb["stc_plain"], bb["stc_turn_default"], bb["stc_turn_midpoint"]
        self.assertGreater(p[3] - p[0], .1)
        self.assertGreater(p[4] - p[1], .1)
        self.assertAlmostEqual(d[3], p[0], places=4)
        self.assertAlmostEqual(d[4], p[1], places=4)
        self.assertAlmostEqual(d[3] - d[0], p[3] - p[0], places=4)
        for i in (0, 1, 3, 4):
            self.assertAlmostEqual(m[i], p[i], places=4)

    def check(self, name):
        text, want = CASES[name]
        want = dict({k: v for k, v in want.items() if k not in ("binary", "bpy")}, **want.get(runtime_under_test(), {}))
        rec = self.res[name]
        if "skip" in want:
            self.skipTest(want["skip"])
        if "error_starts" in want:
            self.assertFalse(rec["ok"], rec)
            self.assertTrue(str(rec.get("error")).startswith(want["error_starts"]), rec.get("error"))
            return
        self.assertTrue(rec["ok"], f"{rec.get('error')}\n{rec.get('traceback')}")
        self.assertEqual(rec["gf_profile"], expect()["profile"])
        self.assertEqual(rec["gf_rt"]["profile"], expect()["profile"])               # the run's profile throughout
        m = M.measure(rec["glb"])
        bb = m["bbox"]                       # in Blender's frame (meshsig reads the GLB back to Z up)
        V, _T, _c = M.meshsig.soup(rec["glb"])
        for k, v in want.items():
            if k == "n_tris":
                self.assertEqual(m["n_tris"], v)
            elif k == "n_tris_between":
                self.assertTrue(v[0] <= m["n_tris"] <= v[1], m["n_tris"])
            elif k == "size_x":
                self.assertAlmostEqual(bb[3] - bb[0], v, places=5)
            elif k == "center_x":
                self.assertAlmostEqual((bb[3] + bb[0]) / 2, v, places=5)
            elif k == "x_range":
                self.assertAlmostEqual(bb[0], v[0], places=5)
                self.assertAlmostEqual(bb[3], v[1], places=5)
            elif k == "z_in":                 # measure / meshsig give Blender's frame (Z up)
                self.assertGreaterEqual(bb[2], v[0] - 1e-6)
                self.assertLessEqual(bb[5], v[1] + 1e-6)
                self.assertGreater(bb[5] - bb[2], 0)                       # not one value for every point
            elif k == "z_integer":
                self.assertTrue(all(abs(p[2] - round(p[2])) < 1e-6 for p in V))
            elif k == "area":
                self.assertAlmostEqual(m["area"], v, places=4)
            elif k in ("comp", "closed"):
                self.assertEqual(m[k], v)
            elif k == "ok":
                pass
            else:
                self.fail(f"unknown expectation {k}")


for _name in CASES:
    def _t(self, _n=_name):
        self.check(_n)
    _t.__name__ = f"test_{_name}"
    setattr(Nodes, _t.__name__, _t)


if __name__ == "__main__":
    unittest.main()
