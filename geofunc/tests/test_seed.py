# SPDX-License-Identifier: Apache-2.0
"""The seed rule and the program file a worker runs."""
import hashlib
import importlib.util
import os
import random
import sys
import unittest

import geofunc
from geofunc.exec import program
from geofunc.exec.program import export_text, read_program, resolve_seed, seed_for, work_id


def monorepo_exporter():
    """the reference implementation (the development repository's exporter), loaded from
    $GEOFUNC_TEST_REPO or from the repository this directory sits in; None when there is none"""
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (os.environ.get("GEOFUNC_TEST_REPO"), os.path.dirname(os.path.dirname(here))):
        path = os.path.join(root, "tools", "gf_export.py") if root else None
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_reference_gf_export", path)
            mod = importlib.util.module_from_spec(spec)
            old = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.dont_write_bytecode = old
            return mod
    return None


class SeedRule(unittest.TestCase):
    def test_definition(self):
        """the first 32 bits of sha256(str(key))"""
        for key in ("a", "chair_012", "", 7, 3.5, None, "ключ", "x" * 1000):
            want = int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)
            self.assertEqual(seed_for(key), want)
            self.assertTrue(0 <= seed_for(key) <= program.SEED_MAX)
        self.assertEqual(seed_for("alarm_clock_000001"), 1879697395)
        self.assertEqual(seed_for(7), seed_for("7"))
        self.assertIs(geofunc.seed_for, seed_for)

    def test_vendored_runtime_states_the_same_rule(self):
        """the runtime's own definition, read from its source (it is not importable outside Blender)"""
        src = open(os.path.join(geofunc.payload.root(), geofunc.payload.RUNTIME_PKG, "rt_base.py"), encoding="utf-8").read()
        self.assertIn("return int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)", src)
        self.assertIn("seed_for(key) = int(sha256(str(key))[:8], 16)", geofunc.payload.manifest()["seed_rule"])

    def test_parity_with_the_reference_on_1000_random_keys(self):
        ref = monorepo_exporter()
        if ref is None:
            self.skipTest("the Code-Any-Shape development repository is not here; set GEOFUNC_TEST_REPO")
        rng = random.Random(20261124)
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./: é中"
        keys = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60))) for _ in range(990)]
        keys += [0, 1, -5, 2 ** 40, 1.5, None, True, ("a", 1), "", " "]
        self.assertEqual(len(keys), 1000)
        for key in keys:
            self.assertEqual(seed_for(key), ref.seed_for(key), repr(key))
        for i, key in enumerate(keys[:200]):
            text = "def geometry():\n    return gf.box((1, 1, 1))" + ("\n" if i % 2 else "") + ("\n" if i % 3 == 0 else "")
            self.assertEqual(export_text(text, seed_for(key)), ref.export_text(text, key), repr(key))


class Seeds(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(resolve_seed(seed_key="k"), seed_for("k"))
        self.assertEqual(resolve_seed(seed=12), 12)
        self.assertEqual(resolve_seed(default_key="stem"), seed_for("stem"))
        self.assertEqual(resolve_seed(seed=0), 0)
        with self.assertRaises(ValueError):
            resolve_seed(seed_key="k", seed=1)
        with self.assertRaises(ValueError):
            resolve_seed()
        for bad in (-1, 2 ** 32, 1.5, "3", True):
            with self.assertRaises(ValueError):
                resolve_seed(seed=bad)

    def test_export_form(self):
        self.assertEqual(export_text("a = 1", 5), "a = 1\n# geofunc-seed: 5\n")
        self.assertEqual(export_text("a = 1\n", 5), "a = 1\n# geofunc-seed: 5\n")
        body = export_text("# geofunc-seed: 1\nx = 2\n", 9)
        self.assertEqual(program.SEED_LINE.findall(body)[-1], "9")          # the worker reads the LAST line
        self.assertTrue(body.startswith("# geofunc-seed: 1\nx = 2\n"))       # no line of the text moves
        with self.assertRaises(ValueError):
            export_text("a = 1", -1)

    def test_read_program(self):
        import pathlib
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "part.py")
            with open(p, "w") as f:
                f.write("def geometry():\n    return 1\n")
            self.assertEqual(read_program(p), ("def geometry():\n    return 1\n", p))
            self.assertEqual(read_program(pathlib.Path(p))[1], p)
            self.assertEqual(read_program("def geometry(): return gf.box((1, 1, 1))")[1], None)
            self.assertEqual(read_program("x = 1\ny = 2\n"), ("x = 1\ny = 2\n", None))
            with self.assertRaises(FileNotFoundError):
                read_program(os.path.join(d, "missing.py"))
            with self.assertRaises(FileNotFoundError):
                read_program(pathlib.Path(d) / "missing.py")
            with self.assertRaises(TypeError):
                read_program(3)

    def test_work_ids(self):
        for plain in ("0", "chair_012", "a.b-c+d=e", "part__0074_00743315", "x" * 120):
            self.assertEqual(work_id(plain), plain)
        for odd in ("a/b", "../x", "", " lead", "é", "x" * 121, "a b", ".hidden", "-dash"):
            w = work_id(odd)
            self.assertRegex(w, r"^x[0-9a-f]{24}$", odd)
            self.assertEqual(w, work_id(odd))
        self.assertNotEqual(work_id("a/b"), work_id("a/c"))


if __name__ == "__main__":
    unittest.main()
