# SPDX-License-Identifier: Apache-2.0
"""The vocabulary listing."""
import io
import json
import unittest
from contextlib import redirect_stdout

import geofunc
from geofunc import cli


class Words(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = geofunc.words()
        cls.by_name = {w["name"]: w for w in cls.words}

    def test_counts(self):
        kinds = [w["kind"] for w in self.words]
        self.assertEqual(kinds.count("selector"), 16)
        self.assertEqual(len([k for k in kinds if k not in ("selector", "texture")]), 88)
        self.assertEqual(len(self.by_name), len(self.words))             # no name twice

    def test_records(self):
        for w in self.words:
            self.assertEqual(set(w), {"name", "call", "signature", "returns", "kind", "section", "layer",
                                      "version", "semantics"})
            self.assertTrue(w["call"].startswith("gf." + w["name"]), w["call"])
            self.assertIsInstance(w["semantics"], str)
            self.assertLessEqual(len(w["semantics"]), 210)
        described = sum(1 for w in self.words if w["semantics"])
        self.assertGreater(described, len(self.words) - 5)

    def test_known_words(self):
        for name in ("box", "cylinder", "cut", "union", "hole", "solid", "lathe", "sweep", "fillet", "mirror",
                     "array", "text", "loft", "shell", "chamfer", "gn", "island", "sel.sharp", "sel.extreme",
                     "tex.clouds"):
            self.assertIn(name, self.by_name)
        self.assertEqual(self.by_name["box"]["call"],
                         "gf.box(size, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), tag=None)")
        self.assertEqual(self.by_name["box"]["returns"], "Mesh")
        self.assertEqual(self.by_name["text"]["returns"], "Profile")
        self.assertEqual(self.by_name["gn"]["call"], "gf.gn.<name>(...)")

    def test_versions_are_the_profile_s(self):
        """the operation versions the profile gf-1 runs"""
        want = {"fillet": "v1", "hole": "v2", "lathe": "v1", "loft": "v1", "shell": "v2", "solid": "v1",
                "sweep": "v1", "bevel": "v0", "box": "v0"}
        self.assertEqual({k: self.by_name[k]["version"] for k in want}, want)

    def test_words_outside_the_language_are_not_listed(self):
        for name in ("aim", "align", "coil", "fit", "ngon", "tag", "wave", "x", "ops", "v0"):
            self.assertNotIn(name, self.by_name)

    def test_sections_in_order(self):
        keys = [tuple(int(x) for x in w["section"].split(".")) for w in self.words]
        self.assertEqual(keys, sorted(keys))

    def test_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["words", "--json"]), 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["language"], "gf4")
        self.assertEqual(out["registry_version"], geofunc.REGISTRY_VERSION)
        self.assertEqual(out["words"], self.words)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["words"]), 0)
        text = buf.getvalue()
        self.assertIn("88 words", text.splitlines()[0])
        self.assertIn("gf.cylinder(r, h=None, *", text)


if __name__ == "__main__":
    unittest.main()
