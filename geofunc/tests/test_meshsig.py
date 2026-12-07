# SPDX-License-Identifier: Apache-2.0
"""The triangle digest the golden tests compare."""
import importlib.util
import os
import random
import sys
import unittest

import meshsig
from harness import TempDirCase, write_glb

CUBE_V = [(x, y, z) for x in (-.5, .5) for y in (-.25, .25) for z in (0.0, .75)]
CUBE_T = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
          (0, 6, 4), (1, 5, 7), (1, 7, 3)]


def reference():
    """the reference signature (the development repository's meshsig tool; needs numpy)"""
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (os.environ.get("GEOFUNC_TEST_REPO"), os.path.dirname(os.path.dirname(here))):
        path = os.path.join(root, "tools", "gf_meshsig.py") if root else None
        if path and os.path.isfile(path):
            try:
                import numpy  # noqa: F401
            except ImportError:
                return None
            spec = importlib.util.spec_from_file_location("_reference_gf_meshsig", path)
            mod = importlib.util.module_from_spec(spec)
            old = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.dont_write_bytecode = old
            return mod
    return None


class Digest(TempDirCase):
    def glb(self, name, parts, nodes=None):
        p = os.path.join(self.tmp, name)
        write_glb(p, parts, nodes)
        return p

    def test_counts(self):
        s = meshsig.signature(self.glb("a.glb", [(CUBE_V, CUBE_T)]))
        self.assertEqual((s["n_glb_verts"], s["n_pos"], s["n_tris"], s["n_prims"], s["n_nodes"]), (8, 8, 12, 1, 1))
        self.assertRegex(s["h_geo"], r"^[0-9a-f]{20}$")

    def test_order_does_not_matter(self):
        rng = random.Random(1)
        base = meshsig.signature(self.glb("a.glb", [(CUBE_V, CUBE_T)]))["h_geo"]
        for k in range(5):
            perm = list(range(8))
            rng.shuffle(perm)
            verts = [None] * 8
            for old, new in enumerate(perm):
                verts[new] = CUBE_V[old]
            tris = [tuple(perm[i] for i in t) for t in CUBE_T]
            tris = [t[r:] + t[:r] for t, r in zip(tris, (rng.randrange(3) for _ in tris))]     # rotated: same winding
            rng.shuffle(tris)
            self.assertEqual(meshsig.signature(self.glb(f"p{k}.glb", [(verts, tris)]))["h_geo"], base)
        # split vertices (as normals split them) and two objects instead of one
        soup_v = [CUBE_V[i] for t in CUBE_T for i in t]
        soup_t = [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(len(CUBE_T))]
        self.assertEqual(meshsig.signature(self.glb("s.glb", [(soup_v, soup_t)]))["h_geo"], base)
        two = [(CUBE_V, CUBE_T[:5]), (CUBE_V, CUBE_T[5:])]
        self.assertEqual(meshsig.signature(self.glb("t.glb", two))["h_geo"], base)

    def test_what_does_matter(self):
        base = meshsig.signature(self.glb("a.glb", [(CUBE_V, CUBE_T)]))
        flipped = [(a, c, b) for a, b, c in CUBE_T]
        f = meshsig.signature(self.glb("f.glb", [(CUBE_V, flipped)]))
        self.assertNotEqual(f["h_geo"], base["h_geo"])
        self.assertEqual(f["h_pos"], base["h_pos"])                      # the same points, another surface
        moved = [(x + 1e-6, y, z) for x, y, z in CUBE_V]
        self.assertNotEqual(meshsig.signature(self.glb("m.glb", [(moved, CUBE_T)]))["h_geo"], base["h_geo"])
        self.assertNotEqual(meshsig.signature(self.glb("l.glb", [(CUBE_V, CUBE_T[:-1])]))["h_geo"], base["h_geo"])

    def test_frame_and_node_transforms(self):
        """positions are world positions in Blender's frame: (x, y, z) = (x, -z, y) of the file"""
        tri = [(1.0, 2.0, 3.0), (2.0, 2.0, 3.0), (1.0, 3.0, 3.0)]
        V, _T, _c = meshsig.soup(self.glb("a.glb", [(tri, [(0, 1, 2)])]))
        self.assertEqual(V[0], (1.0, -3.0, 2.0))
        V, _T, _c = meshsig.soup(self.glb("b.glb", [(tri, [(0, 1, 2)])], [{"translation": [10, 0, 0], "scale": [2, 2, 2]}]))
        self.assertEqual(V[0], (12.0, -6.0, 4.0))
        a = meshsig.signature(self.glb("c.glb", [(tri, [(0, 1, 2)])], [{"translation": [1, 0, 0]}]))
        shifted = [(x + 1.0, y, z) for x, y, z in tri]
        b = meshsig.signature(self.glb("d.glb", [(shifted, [(0, 1, 2)])]))
        self.assertEqual(a["h_geo"], b["h_geo"])
        zero = meshsig.signature(self.glb("z.glb", [([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [(0, 1, 2)])]))
        nzero = meshsig.signature(self.glb("n.glb", [([(-0.0, 0.0, -0.0), (1.0, -0.0, 0.0), (0.0, 1.0, 0.0)], [(0, 1, 2)])]))
        self.assertEqual(zero["h_geo"], nzero["h_geo"])                  # -0.0 is the same point as 0.0

    def test_empty(self):
        self.assertEqual(meshsig.signature(self.glb("e.glb", []))["h_geo"], "empty")

    def test_parity_with_the_reference(self):
        ref = reference()
        if ref is None:
            self.skipTest("needs numpy and the Code-Any-Shape development repository")
        rng = random.Random(7)
        cases = [("cube", [(CUBE_V, CUBE_T)], None),
                 ("two", [(CUBE_V, CUBE_T[:5]), (CUBE_V, CUBE_T[5:])], [{"translation": [.25, -1.5, 3.0]}, {"scale": [2, .5, 1]}]),
                 ("degenerate", [(CUBE_V, [(0, 0, 1), (2, 1, 1), (3, 3, 3), (5, 4, 4)])], None),
                 ("flip", [(CUBE_V, CUBE_T)], [{"scale": [-1, 1, 1], "translation": [0, 0, .125]}])]
        for k in range(6):
            n = rng.randint(4, 60)
            verts = [tuple(rng.choice((0.0, -0.0, .5, rng.uniform(-2, 2))) for _ in range(3)) for _ in range(n)]
            tris = [tuple(rng.randrange(n) for _ in range(3)) for _ in range(rng.randint(1, 120))]
            cases.append((f"rnd{k}", [(verts, tris)], [{"translation": [rng.uniform(-1, 1) for _ in range(3)]}] if k % 2 else None))
        for name, parts, nodes in cases:
            p = self.glb(name + ".glb", parts, nodes)
            mine, theirs = meshsig.signature(p), ref.signature(p)
            for key in ("h_geo", "h_pos", "n_pos", "n_tris", "n_glb_verts", "n_prims", "n_nodes"):
                self.assertEqual(mine[key], theirs[key], (name, key))


if __name__ == "__main__":
    unittest.main()
