# SPDX-License-Identifier: Apache-2.0
""".0a3, the boolean audit (-A2b"""
import ast
import json
import os
import unittest
import warnings

import geofunc
import meshsig
from geofunc.exec import launcher as L
from geofunc.exec import sandbox as S
from harness import TempDirCase, real_blender

LANDLOCK = S.landlock_abi() > 0

# name -> (text, {word: [verdict of each call, in call order]})
CASES = {
    "cut_far": ("def geometry():\n    a = gf.box((1, 1, 1))\n    return gf.cut(a, [gf.box((.2, .2, .2), at=(5, 0, 0))])\n",
                {"cut": ["noop"]}),
    "cut_flush": ("def geometry():\n    a = gf.box((1, 1, 1))\n"
                  "    return gf.cut(a, [gf.box((.2, .2, .2), at=(0, 0, .6))])\n", {"cut": ["noop"]}),
    "cut_real": ("def geometry():\n    a = gf.box((1, 1, 1))\n    return gf.cut(a, [gf.box((.2, .2, 2))])\n",
                 {"cut": ["changed"]}),
    "cut_none": ("def geometry():\n    a = gf.box((1, 1, 1))\n    return gf.cut(a, [])\n", {"cut": ["identity"]}),
    "hole_far": ("def geometry():\n    a = gf.box((1, 1, .2))\n    return gf.hole(a, .1, at=(3, 3, .1))\n",
                 {"hole": ["noop"]}),
    "hole_real": ("def geometry():\n    a = gf.box((1, 1, .2))\n    return gf.hole(a, .1, at=(0, 0, .1))\n",
                  {"hole": ["changed"]}),
    "intersect_inside": ("def geometry():\n    return gf.intersect([gf.box((.5, .5, .5)), gf.box((2, 2, 2))])\n",
                         {"intersect": ["noop"]}),
    "unions": ("def geometry():\n"
               "    a = gf.union([gf.box((1, 1, 1)), gf.box((1, 1, 1), at=(3, 0, 0))])\n"
               "    b = gf.union([gf.box((1, 1, 1), at=(0, 3, 0)), gf.box((.2, .2, .2), at=(0, 3, 0))])\n"
               "    c = gf.union([gf.box((1, 1, 1), at=(0, 6, 0))])\n"
               "    d = gf.union([gf.box((1, 1, 1), at=(0, 9, 0)), gf.box((1, 1, 1), at=(.5, 9, 0))])\n"
               "    return gf.assembly([a, b, c, d])\n",
               {"union": ["disjoint", "absorbed", "identity", "fused"]}),
    # one site, three executions: the first cuts, the other two miss -- the site is not dead
    "loop": ("def geometry():\n    x = gf.box((1, 1, 1))\n    for i in range(3):\n"
             "        x = gf.cut(x, [gf.box((.2, .2, 2), at=(2 * i, 0, 0))])\n    return x\n",
             {"cut": ["changed", "noop", "noop"]}),
    # a site inside a helper of the program, a call written over two lines, a comprehension
    "helper": ("def tool(p):\n    return gf.cylinder(.05, 2, at=p)\n\n"
               "def drill(x, p):\n    return gf.cut(x, [tool(p)])\n\n"
               "def geometry():\n    x = gf.box((1, 1, .2))\n    x = drill(x, (4, 0, 0))\n"
               "    x = gf.cut(x,\n        [gf.box((.1, .1, 1), at=(.3, 0, 0))])\n"
               "    parts = [gf.cut(gf.box((.2, .2, .2), at=(0, 3 + k, 0)), [gf.box((.1, .1, .1), at=(9, 9, 9))])\n"
               "             for k in range(2)]\n"
               "    return gf.assembly([x] + parts)\n",
               {"cut": ["noop", "changed", "noop", "noop"]}),
}


def ast_calls(text, word):
    """[(lineno, col_offset, end_lineno, end_col_offset)] of the gf.<word>(...) calls of a text, source order"""
    out = []
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == word \
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "gf":
            out.append((n.lineno, n.col_offset, n.end_lineno, n.end_col_offset))
    return sorted(out)


class Commands(unittest.TestCase):
    """no Blender: the worker command and the stamp of each mode"""

    def test_worker_command(self):
        a = L.worker_cmd("blender", "run.py", "w.json", "s.jsonl", "claims")
        b = L.worker_cmd("blender", "run.py", "w.json", "s.jsonl", "claims", mode="audit")
        self.assertNotIn("--mode", a)
        self.assertEqual(b[:len(a)], a)
        self.assertEqual(b[len(a):], ["--mode", "audit"])
        with self.assertRaises(ValueError):
            L.worker_cmd("blender", "run.py", "w.json", "s.jsonl", "claims", mode="p1-gate")

    def test_run_many_refuses_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            geofunc.run_many([], "/nonexistent/geofunc_audit_test", mode="lift-compare", blender="/nonexistent")


class Audit(TempDirCase):
    """the boolean audit on programs whose answer is known"""

    @classmethod
    def setUpClass(cls):
        cls.blender = real_blender()

    def many(self, texts, mode, out, **kw):
        kw.setdefault("blender", self.blender)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("timeout", 300)
        kw.setdefault("workers", 2)
        kw.setdefault("extra_objects", False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run_many([{"id": k, "text": t, "seed_key": k} for k, t in texts], out, mode=mode, **kw)

    def test_verdicts_sites_events_and_geometry(self):
        texts = [(k, t) for k, (t, _w) in CASES.items()]
        ex = self.many(texts, "exec", os.path.join(self.tmp, "exec"))
        au = self.many(texts, "audit", os.path.join(self.tmp, "audit"))
        with open(os.path.join(self.tmp, "audit", "runtime.json")) as f:
            self.assertEqual(json.load(f)["mode"], "audit")
        with open(os.path.join(self.tmp, "exec", "runtime.json")) as f:
            self.assertEqual(json.load(f)["mode"], "exec")
        for name, (text, want) in CASES.items():
            with self.subTest(program=name):
                e, a = ex[name], au[name]
                self.assertTrue(e["ok"] and a["ok"], (e.get("error"), a.get("error")))
                self.assertNotIn("gf_audit", e)                         # mode exec: no audit
                # the audit realises values after the export: the GLB is the one mode exec writes
                self.assertEqual(meshsig.signature(a["glb"])["h_geo"], meshsig.signature(e["glb"])["h_geo"])
                ga = a["gf_audit"]
                self.assertEqual((ga["skipped"], ga["errors"], ga["unsited"], ga["dropped"]), (0, 0, 0, 0), ga)
                got = {}
                for r in ga["recs"]:
                    got.setdefault(r["w"], []).append(r["k"])
                self.assertEqual(got, want, ga["recs"])
                # every site is a gf.<word>(...) call of the text, with the same line / column numbers
                for w in want:
                    sites = sorted((s["line"], s["col"], s["end_line"], s["end_col"]) for s in ga["sites"]
                                   if s["w"] == w)
                    self.assertEqual(sites, ast_calls(text, w))
                # the events and their classes
                ev = a["gf_rt"]["events"]
                for w, ks in want.items():
                    for k in set(ks):
                        if k in ("changed", "fused"):
                            self.assertNotIn(f"{w}:{k}", ev)
                        else:
                            self.assertEqual(ev.get(f"{w}:{k}"), ks.count(k))
                if any(k in ("noop", "identity", "absorbed") for ks in want.values() for k in ks):
                    self.assertGreaterEqual(a["gf_deg"].get("noop", 0), 1)
                self.assertNotIn("unclassified", a["gf_deg"])
        # the imprint: a flush tool removes nothing but cuts its outline into the face
        flush = [r for r in au["cut_flush"]["gf_audit"]["recs"]][0]
        self.assertGreater(flush["dnv"], 0)
        far = au["cut_far"]["gf_audit"]["recs"][0]
        self.assertEqual((far["dnv"], far["dnf"]), (0, 0))
        # the values are realised in batches (one evaluation for all of a program's values here), none alone
        ga = au["unions"]["gf_audit"]
        self.assertGreaterEqual(ga["batches"], 1)
        self.assertEqual((ga["singles"], ga.get("batch_fail", 0)), (0, 0))
        # dead = every execution of the site a noop / an identity
        loop = au["loop"]["gf_audit"]["sites"]
        self.assertEqual([(s["n"], s["dead"]) for s in loop], [(3, False)])
        helper = {(s["line"], s["dead"]) for s in au["helper"]["gf_audit"]["sites"]}
        self.assertEqual(helper, {(5, True), (10, False), (12, True)})

    def test_a_directory_holds_one_mode(self):
        out = os.path.join(self.tmp, "one")
        t = [("a", CASES["cut_far"][0])]
        self.assertTrue(self.many(t, "exec", out)["a"]["ok"])
        with self.assertRaises(ValueError) as cm:
            self.many(t, "audit", out)
        self.assertIn("mode", str(cm.exception))

    def test_a_failed_program_keeps_its_count(self):
        t = [("f", "def geometry():\n    a = gf.cut(gf.box((1, 1, 1)), [gf.box((.1, .1, .1), at=(3, 0, 0))])\n"
                   "    raise ValueError('boom')\n")]
        rec = self.many(t, "audit", os.path.join(self.tmp, "fail"))["f"]
        self.assertFalse(rec["ok"])
        self.assertEqual((rec["gf_audit"]["calls"], rec["gf_audit"]["measured"]), (1, 0))
        self.assertEqual(rec["gf_audit"]["not_measured"], "program failed")

    def test_run_one_program(self):
        out = os.path.join(self.tmp, "one.glb")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rec = geofunc.run(CASES["hole_far"][0], out, seed_key="hole_far", blender=self.blender, sandbox=LANDLOCK,
                              extra_objects=False, mode="audit")
        self.assertTrue(rec["ok"], rec.get("error"))
        self.assertEqual(rec["gf_rt"]["events"].get("hole:noop"), 1)


class KeywordOrder(unittest.TestCase):
    """cylinder / cone list `along` before `segments` (the printer's canonical order)"""

    def test_registry_signatures(self):
        sig = {w["name"]: w["call"] for w in geofunc.words()}
        for w in ("cylinder", "cone"):
            with self.subTest(word=w):
                s = sig[w]
                self.assertLess(s.index("along="), s.index("segments="), s)


if __name__ == "__main__":
    unittest.main()
