# SPDX-License-Identifier: Apache-2.0
"""The conformance suite as unittest (docs/spec.md, "Conformance").

Static layer (no Blender): every name of the vocabulary (``geofunc.words()``: words, texture kinds, selectors) has a
case; every case text parses (but the syntax-error case); relations name existing cases; every case that is
compared with a golden record has one.

Execution layer (needs ``$GEOFUNC_BLENDER``, a Blender 5.0.1; skipped without it): the whole table is run once through
``geofunc.run_many`` (run_conformance.run_suite) and every case is one test, failing with the checks it missed.
``GEOFUNC_CONFORMANCE_TIERS`` (default core,reserved,informative) chooses the tiers; ``GEOFUNC_CONFORMANCE_ALL=1``
also runs the cases newer than the geofunc under test.
"""
import ast
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import geofunc  # noqa: E402
import cases as C  # noqa: E402
import run_conformance as RC  # noqa: E402

RC.geofunc = geofunc
BLENDER_ENV = "GEOFUNC_BLENDER"


class Static(unittest.TestCase):
    def test_every_vocabulary_name_has_a_case(self):
        covered = {w for c in C.CASES for w in c["words"]}
        names = {w["name"] for w in geofunc.words()}
        missing = sorted(names - covered)
        self.assertEqual(missing, [], f"vocabulary names without a conformance case: {missing}")

    def test_texts_parse(self):
        for c in C.CASES:
            if c["id"] == "neg.syntax":
                continue
            with self.subTest(case=c["id"]):
                ast.parse(RC.fill(c["text"], "/nonexistent"))
                self.assertIn("def geometry", c["text"]) if c["id"] != "neg.no_geometry" else None

    def test_relations_and_fields(self):
        ids = set(C.IDS)
        for c in C.CASES:
            with self.subTest(case=c["id"]):
                for k in ("same", "close", "differs"):
                    if k in c["exp"]:
                        self.assertIn(c["exp"][k], ids)
                self.assertIn(c["tier"], ("core", "reserved", "informative"))
                self.assertIn(c["compare"], ("h_geo", "tol_equal_tris", "none"))
                if c["since"]:
                    self.assertTrue(c["change"], "a case newer than the base runtime names its change")

    def test_golden_covers_the_cases(self):
        """both golden files (the default runtime's, profile gf-1, and the bpy runtime's, gf-1-bpy52) cover every case
        that compares"""
        for kind, path in sorted(RC.GOLDENS.items()):
            with self.subTest(runtime=kind):
                gold = RC.load_golden(path).get("cases", {})
                if not gold:
                    self.skipTest("no golden file")
                want = [c["id"] for c in RC.selected(("core", "reserved", "informative")) if c["compare"] != "none"]
                missing = [i for i in want if i not in gold]
                self.assertEqual(missing, [], f"cases without a golden record: {missing}")

    def test_a_golden_record_holds_no_path_of_the_recording_machine(self):
        """the recorders write the run's work directory as <work> (a sandbox case's error names its file below it)"""
        work = os.path.join(os.path.abspath(os.sep), "tmp", "geofunc_conformance_x1", "cand")
        rec = {"ok": False, "kind": "PermissionError", "note": f"refused at {work}/outside",
               "error": f"PermissionError: [Errno 13] Permission denied: '{work}/outside/secret.txt'"}
        g = RC.golden_record(rec, workdir=work)
        self.assertEqual(g["error"], "PermissionError: [Errno 13] Permission denied: '<work>/outside/secret.txt'")
        self.assertEqual(g["note"], "refused at <work>/outside")
        self.assertEqual(RC.golden_record(rec)["error"], rec["error"])          # no work directory given: as recorded
        for path in RC.GOLDENS.values():
            gold = RC.load_golden(path).get("cases", {})
            for cid in ("sb.read_outside", "sb.truncate_outside", "sb.write_outside"):
                if cid in gold:
                    self.assertIn("'<work>/outside/", gold[cid]["error"], cid)

class Execution(unittest.TestCase):
    """one test per case (added below); the table runs once, in setUpClass"""

    @classmethod
    def setUpClass(cls):
        kind = os.environ.get("GEOFUNC_RUNTIME") or "binary"
        blender = os.environ.get(BLENDER_ENV) if kind == "binary" else None
        if kind == "binary" and not blender:
            raise unittest.SkipTest(f"set {BLENDER_ENV} to a Blender 5.0.1 binary to run the conformance programs")
        if kind == "bpy":
            from geofunc.exec import bpyrt
            try:
                home, source = bpyrt.locate()
            except bpyrt.BlenderNotFound:
                home, source = None, None
            if home is None or (source != bpyrt.INSTALL_ENV and not bpyrt.python_of(home)):
                raise unittest.SkipTest("GEOFUNC_RUNTIME=bpy: run `geofunc setup` (or set GEOFUNC_BPY_HOME), or "
                                        "install the extra geofunc[bpy] on Python 3.13, to run the conformance "
                                        "programs on the bpy runtime")
        tiers = tuple(t for t in os.environ.get("GEOFUNC_CONFORMANCE_TIERS", "core,reserved,informative").split(",")
                      if t)
        workers = max(1, min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))
        cls.cases, cls.recs, cls.res, cls.info = RC.run_suite(
            blender=blender, workers=workers, tiers=tiers, all_versions=os.environ.get("GEOFUNC_CONFORMANCE_ALL") == "1",
            runtime=kind)
        cls.ran = {c["id"] for c in cls.cases}

    def _case(self, cid):
        if cid not in self.ran:
            self.skipTest("tier not selected")
        r = self.res.get(cid, {"status": "skip", "why": "not run"})
        if r["status"] == "skip":
            self.skipTest(r["why"])
        self.assertEqual(r["status"], "pass", r.get("why"))


def _add(cid):
    def t(self):
        self._case(cid)
    t.__name__ = "test_" + cid.replace(".", "__")
    t.__doc__ = cid
    setattr(Execution, t.__name__, t)


for _c in C.CASES:
    _add(_c["id"])


if __name__ == "__main__":
    unittest.main()
