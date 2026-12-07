# SPDX-License-Identifier: Apache-2.0
""".0a3, flat hole floors (change -W32"""
import hashlib
import os
import shutil
import struct
import tempfile
import unittest
import warnings

import geofunc
import meshsig
from geofunc.exec import sandbox as S
from harness import golden, real_blender

LANDLOCK = S.landlock_abi() > 0
BLOCK = "gf.box((1, .6, .25), at=(0, 0, .125))"
DOWN, PLUS_X = (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)
EPS = 1e-5          # positions: float32 of canon1-unit values
NTOL = 1e-5         # a corner normal is the face normal: dot > 1 - NTOL


def prog(*body):
    return "def geometry():\n    block = " + BLOCK + "\n" + "".join(f"    {ln}\n" for ln in body)


PROGRAMS = {
    "blind": (prog("return gf.hole(block, .14, .15, at=(0, 0, .25))"), (0, 0, .25), DOWN,
              [(.15, 0.0, .07)], [(.07, 0.0, .15, (0.0, .15))],
              ("179d7783bb005c241e8d", "102a6179abbceb81366d", 139, 274, 221), 285),
    "cbore": (prog("return gf.hole(block, .14, .15, at=(0, 0, .25), cbore=(.26, .05))"), (0, 0, .25), DOWN,
              [(.15, 0.0, .07), (.05, .07, .13)], [(.13, 0.0, .05, (0.0, .05)), (.07, .05, .15, (.05, .15))],
              ("6a4235816fbe805580b4", "3b156342dfaae4f8424e", 267, 530, 349), 541),
    "side": (prog("return gf.hole(block, .1, .3, at=(-.5, 0, .125), rotation=(math.pi / 2, math.pi, -math.pi / 2))"),
             (-.5, 0, .125), PLUS_X, [(.3, 0.0, .05)], [(.05, 0.0, .3, (0.0, .3))],
             ("27e252417cbeaad66732", "704ae8c4ca7b5bb0c614", 137, 270, 217), 281),
    "through": (prog("return gf.hole(block, .2, at=(0, 0, .25))"), (0, 0, .25), DOWN, [],
                [(.1, 0.0, .25, (0.0, .25))], ("5d537d8bfc93201559d5", "6f497735b423c27a92e7", 140, 280, 288), 288),
    "csink": (prog("return gf.hole(block, .1, at=(0, 0, .25), csink=(.2, math.pi / 2))"), (0, 0, .25), DOWN, [],
              [(.05, .05, .25, (.25,))], ("1719159ba262a270f25e", "ff1e04a3af49b74c5fbf", 204, 408, 352), 352),
    "tip": (prog("return gf.hole(block, .1, .15, at=(0, 0, .25), tip=2.0595)"), (0, 0, .25), DOWN, [],
            [(.05, 0.0, .15, (0.0,))], ("f24558d93bf7297cf9bf", "05e892bcc4329f4e4af5", 139, 274, 221), 221),
}


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a):
    n = _dot(a, a) ** 0.5
    return (a[0] / n, a[1] / n, a[2] / n) if n > 0 else (0.0, 0.0, 0.0)


def triangles(path):
    """[(positions (3 world points), corner normals (3 unit vectors))] of a GLB in file order (tests/meshsig.py's
    scene order and Z-up frame; the runtime's node transforms are rotations / axis flips, applied to the normals too)"""
    js, bin_ = meshsig.read_glb(path)
    nodes, scenes = js.get("nodes", []), js.get("scenes", [])
    roots = scenes[js.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))
    out = []
    stack = [(r, meshsig._YUP) for r in reversed(roots)]
    while stack:
        ni, parent = stack.pop()
        node = nodes[ni]
        M = meshsig._mul(parent, meshsig._local(node))
        if "mesh" in node:
            for prim in js["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                pos = meshsig.accessor(js, bin_, prim["attributes"]["POSITION"])[0]
                nrm = meshsig.accessor(js, bin_, prim["attributes"]["NORMAL"])[0]
                idx = meshsig.accessor(js, bin_, prim["indices"])[0]
                (a, b, c, tx), (d, e, f, ty), (g, h, i, tz) = M[0], M[1], M[2]

                def P(k):
                    x, y, z = pos[3 * k], pos[3 * k + 1], pos[3 * k + 2]
                    return (x * a + y * b + z * c + tx + 0.0, x * d + y * e + z * f + ty + 0.0,
                            x * g + y * h + z * i + tz + 0.0)

                def N(k):
                    x, y, z = nrm[3 * k], nrm[3 * k + 1], nrm[3 * k + 2]
                    return _unit((x * a + y * b + z * c, x * d + y * e + z * f, x * g + y * h + z * i))
                for t in range(0, len(idx) - 2, 3):
                    ks = idx[t:t + 3]
                    out.append(([P(k) for k in ks], [N(k) for k in ks]))
        for child in reversed(node.get("children", [])):
            stack.append((child, M))
    return out


def h_seq(tris):
    flat = [c for ps, _n in tris for p in ps for c in p]
    return hashlib.sha1(struct.pack(f"<{len(flat)}d", *flat)).hexdigest()[:20]


def frame(p, O, u):
    """(depth along u from the entry O, distance from the axis) of a point"""
    v = _sub(p, O)
    s = _dot(v, u)
    w = (v[0] - s * u[0], v[1] - s * u[1], v[2] - s * u[2])
    return s, _dot(w, w) ** 0.5


def face_normal(ps):
    a, b = _sub(ps[1], ps[0]), _sub(ps[2], ps[0])
    return _unit((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


class FlatFloors(unittest.TestCase):
    """the hole programs on this runtime: flat floors / steps, smooth radial bores, 's triangles in its order"""

    @classmethod
    def setUpClass(cls):
        cls.blender = real_blender()
        cls.dir = tempfile.mkdtemp(prefix="geofunc_hole_flat_")
        items = [{"id": k, "text": t[0], "seed_key": k} for k, t in PROGRAMS.items()]
        items.append({"id": "program_hole", "code": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  "programs", "hole.py"), "seed_key": "hole"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cls.res = geofunc.run_many(items, os.path.join(cls.dir, "out"), blender=cls.blender, sandbox=LANDLOCK,
                                       timeout=300, workers=2, extra_objects=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_every_program_runs(self):
        for k in list(PROGRAMS) + ["program_hole"]:
            with self.subTest(program=k):
                self.assertTrue(self.res[k].get("ok"), self.res[k].get("error"))

    def test_floors_flat_bores_smooth_and_the_triangles_unchanged(self):
        for name, (text, O, u, faces, bores, old, n_glb) in PROGRAMS.items():
            with self.subTest(program=name):
                glb = self.res[name]["glb"]
                tris = triangles(glb)
                sig = meshsig.signature(glb)
                self.assertEqual((sig["h_geo"], h_seq(tris), sig["n_pos"], sig["n_tris"]), old[:4])
                self.assertEqual(sig["n_glb_verts"], n_glb)
                self.assertEqual(sig["n_glb_verts"] > old[4], bool(faces))
                # every triangle of a floor / step: its face normal is -u (it faces the entry) and every corner
                # normal is the face normal (flat)
                for depth, r0, r1 in faces:
                    on = [(ps, ns) for ps, ns in tris
                          if all(abs(frame(p, O, u)[0] - depth) < EPS and r0 - EPS <= frame(p, O, u)[1] <= r1 + EPS
                                 for p in ps)]
                    self.assertGreaterEqual(len(on), 32, (depth, r0, r1))
                    for ps, ns in on:
                        fn = face_normal(ps)
                        self.assertGreater(-_dot(fn, u), 1 - NTOL)
                        self.assertTrue(all(_dot(n, fn) > 1 - NTOL for n in ns), (ps, ns))
                for r, d0, d1, flat_rings in bores:
                    on = [(ps, ns) for ps, ns in tris
                          if all(abs(frame(p, O, u)[1] - r) < EPS and d0 - EPS <= frame(p, O, u)[0] <= d1 + EPS
                                 for p in ps) and abs(_dot(face_normal(ps), u)) < 1e-4]
                    self.assertGreaterEqual(len(on), 64, (r, d0, d1))
                    n_ring = 0
                    for ps, ns in on:
                        fn = face_normal(ps)
                        self.assertTrue(any(_dot(n, fn) < 1 - 1e-4 for n in ns), (ps, ns))
                        for p, n in zip(ps, ns):
                            if any(abs(frame(p, O, u)[0] - d) < EPS for d in flat_rings):
                                n_ring += 1
                                self.assertLess(abs(_dot(n, u)), 1e-4, (p, n))
                    self.assertGreaterEqual(n_ring, 64 * len(flat_rings), (r, flat_rings))

    def test_the_golden_program(self):
        """tests/programs/hole.py (two through holes, a blind counterbored one): the reference runtime's triangles (tests/golden), 's order (h_seq) and its 865 GLB vertices + 192 (the floor's ring, the step's two)"""
        glb = self.res["program_hole"]["glb"]
        sig = meshsig.signature(glb)
        want = golden()["programs"]["hole"]
        self.assertEqual((sig["h_geo"], sig["n_pos"], sig["n_tris"]), (want["h_geo"], want["n_pos"], want["n_tris"]))
        self.assertEqual(h_seq(triangles(glb)), "8bb51e57c5b1cf917368")
        self.assertEqual(sig["n_glb_verts"], 865 + 192)


if __name__ == "__main__":
    unittest.main()
