# SPDX-License-Identifier: Apache-2.0
"""The launcher's own logic, against a stand-in for Blender (harness.fake_blender): the command
line and environment of a worker, records, time-outs, crashes, failed resets, resuming, refusals,
confinement, the program namespace and the optional curve add-on.  No Blender needed."""
import json
import os
import signal
import subprocess
import sys
import time
import unittest
import warnings

import geofunc
from geofunc import payload
from geofunc.exec import blender as B
from geofunc.exec import launcher as L
from geofunc.exec import sandbox as S
from geofunc import extra as X
from geofunc.exec.program import seed_for
from harness import FakeEnv, TempDirCase, fake_blender

LANDLOCK = S.landlock_abi() > 0 and S.seccomp_supported() is None
NEED_LANDLOCK = "this platform has no Landlock or no seccomp filter"


class FakeCase(TempDirCase, FakeEnv):
    def setUp(self):
        super().setUp()
        self.set_reads()
        self.bl = fake_blender(self.tmp)
        self.out = os.path.join(self.tmp, "out")
        self._poll, self._startup, self._per = L.POLL, L.STARTUP_MIN, L.MAX_PER_RUN
        L.POLL = 0.05
        B._PROBES.clear()

    def tearDown(self):
        L.POLL, L.STARTUP_MIN, L.MAX_PER_RUN = self._poll, self._startup, self._per
        self.unset_reads()
        super().tearDown()

    def many(self, items, **kw):
        kw.setdefault("workers", 2)
        kw.setdefault("blender", self.bl)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("extra_objects", False)          # deterministic command lines (TestExtraObjects tests it)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run_many(items, kw.pop("out", self.out), **kw)

    def starts(self, out=None):
        with open(os.path.join(out or self.out, "status.jsonl")) as f:
            return [json.loads(ln)["id"] for ln in f if '"phase"' in ln]

    def pids(self, out=None):
        with open(os.path.join(out or self.out, "status.jsonl")) as f:
            return [json.loads(ln)["pid"] for ln in f if '"phase"' in ln]


class Records(FakeCase):
    def test_every_item_gets_its_record(self):
        res = self.many([{"id": f"p{i}", "text": f"x = {i}\n"} for i in range(5)])
        self.assertEqual(sorted(res), [f"p{i}" for i in range(5)])
        for uid, rec in res.items():
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["id"], uid)
            self.assertEqual(rec["glb"], os.path.join(self.out, "glb", uid + ".glb"))
            self.assertTrue(os.path.isfile(rec["glb"]))
            self.assertEqual(rec["seed_literal"], seed_for(uid))              # no seed given: the id is the key
            self.assertEqual(rec["code_name"], uid + ".py")
        self.assertEqual(sorted(self.starts()), sorted(res))

    def test_seeds(self):
        res = self.many([{"id": "a", "text": "x = 1\n", "seed_key": "row-7"},
                         {"id": "b", "text": "x = 1\n", "seed": 17},
                         {"id": "c", "text": "x = 1\n", "seed": 0}])
        self.assertEqual([res[k]["seed_literal"] for k in "abc"], [seed_for("row-7"), 17, 0])
        with open(os.path.join(self.out, "code", "b.py")) as f:
            self.assertEqual(f.read(), "x = 1\n# geofunc-seed: 17\n")

    def test_code_file_and_glb_path(self):
        src = os.path.join(self.tmp, "prog.py")
        with open(src, "w") as f:
            f.write("y = 2\n")
        glb = os.path.join(self.out, "meshes", "deep", "one.glb")
        res = self.many([{"id": "one", "code": src, "glb": glb}])
        self.assertEqual(res["one"]["glb"], glb)
        self.assertTrue(os.path.isfile(glb))
        self.assertEqual(open(src).read(), "y = 2\n")                          # the caller's file is only read

    def test_odd_ids(self):
        ids = ["a/b", "weird id", "é", "../up", "x" * 300, "plain"]
        res = self.many([{"id": i, "text": "x = 1\n"} for i in ids])
        self.assertEqual(sorted(res), sorted(ids))
        self.assertTrue(all(r["ok"] and r["id"] == i for i, r in res.items()))
        self.assertTrue(all(os.path.realpath(r["glb"]).startswith(self.out + os.sep) for r in res.values()))

    def test_integer_ids(self):
        res = self.many([{"id": 3, "text": "x = 1\n"}])
        self.assertEqual(list(res), ["3"])

    def test_empty_list(self):
        self.assertEqual(self.many([]), {})

    def test_a_failing_program_does_not_stop_the_others(self):
        res = self.many([{"id": "good", "text": "x = 1\n"}, {"id": "bad", "text": "# fake: raise\n"}])
        self.assertTrue(res["good"]["ok"])
        self.assertFalse(res["bad"]["ok"])
        self.assertEqual(res["bad"]["error"], "ValueError: boom")
        self.assertNotIn("glb", res["bad"])

    def test_workers_are_recycled(self):
        res = self.many([{"id": f"p{i}", "text": "x = 1\n"} for i in range(7)], workers=1, per_worker=2)
        self.assertTrue(all(r["ok"] for r in res.values()))
        self.assertEqual(len(self.starts()), 7)
        self.assertEqual(len(set(self.pids())), 4)                              # 2 + 2 + 2 + 1 programs
        with open(os.path.join(self.out, "runtime.json")) as f:
            self.assertEqual(json.load(f)["per_worker"], 2)

    def test_one_program_per_process(self):
        res = self.many([{"id": f"p{i}", "text": "x = 1\n"} for i in range(4)], workers=2, per_worker=1,
                        out=os.path.join(self.tmp, "one"))
        self.assertTrue(all(r["ok"] for r in res.values()))
        self.assertEqual(len(set(self.pids(os.path.join(self.tmp, "one")))), 4)
        with self.assertRaises(ValueError):
            self.many([{"id": "a", "text": "x = 1\n"}], per_worker=0)


class Worker(FakeCase):
    def test_command_line_and_environment(self):
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, sandbox=LANDLOCK)
        rec = res["e"]
        self.assertEqual(rec["argv"], [
            "-b", "--factory-startup", "-t", "1", "--python", payload.runner(), "--",
            "--list", os.path.join(self.out, "work.json"), "--status", os.path.join(self.out, "status.jsonl"),
            "--claims", os.path.join(self.out, "claims"), "--max-per-run", "150",       # per_worker's default
            "--namespace", "strict"])                                                  # the default namespace
        names = set(rec["env"]) - {"LC_CTYPE"}                                 # (Python's own locale coercion)
        self.assertEqual(names, {"HOME", "PATH", "USER", "REPO", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "MKL_NUM_THREADS", "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                                 "XDG_DATA_HOME", "XDG_STATE_HOME", "GF_SANDBOXED", "PYTHONDONTWRITEBYTECODE",
                                 "GEOFUNC_SECCOMP", "GEOFUNC_READS"})                # what the launcher set
        if LANDLOCK:
            self.assertTrue(rec["env_values"]["GEOFUNC_SECCOMP"].startswith(S.seccomp_module().DEFAULT_POLICY + ":"))
            self.assertTrue(rec["env_values"]["GEOFUNC_READS"].startswith("restricted:"))
        self.assertEqual(rec["env_values"]["PATH"], "/usr/bin:/bin")
        self.assertEqual(rec["env_values"]["OMP_NUM_THREADS"], "1")
        self.assertEqual(rec["env_values"]["USER"], os.environ.get("USER", "geofunc"))
        self.assertEqual(rec["cwd"], os.path.join(self.out, "cwd"))
        self.assertEqual(rec["env_values"]["HOME"], os.path.join(self.out, "cwd"))

    def test_user_is_always_set(self):
        old = os.environ.pop("USER", None)
        try:
            res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1)
            self.assertEqual(res["e"]["env_values"]["USER"], "geofunc")
        finally:
            if old is not None:
                os.environ["USER"] = old

    def test_stamp(self):
        self.many([{"id": "a", "text": "x = 1\n"}])
        with open(os.path.join(self.out, "runtime.json")) as f:
            st = json.load(f)
        self.assertEqual(st["runtime_sha256"], payload.manifest()["runtime_sha256"])
        self.assertEqual(st["geofunc"], geofunc.__version__)
        self.assertEqual((st["namespace"], st["extra_objects"]), ("strict", None))
        self.assertEqual((st["blender"], st["threads"], st["profile"]), ("Blender 5.0.1", 1, "gf-1"))
        want = {"launcher": LANDLOCK, "landlock_abi": S.landlock_abi()}
        if LANDLOCK:
            want.update(reads="allow-list", seccomp=S.seccomp_module().DEFAULT_POLICY, dev="device files")
        self.assertEqual(st["sandbox"], want)
        self.assertEqual(st["registry_version"], geofunc.REGISTRY_VERSION)
        self.assertIs(st["isolate"], False)

    def test_a_hang_is_killed_and_booked(self):
        t0 = time.time()
        res = self.many([{"id": "h", "text": "# fake: hang\n"}, {"id": "a", "text": "x = 1\n"},
                         {"id": "b", "text": "x = 1\n"}], timeout=1.5, workers=2)
        self.assertLess(time.time() - t0, 30)
        self.assertEqual(res["h"], {"id": "h", "ok": False, "error": "hang: no result within 2s"})
        self.assertTrue(res["a"]["ok"] and res["b"]["ok"])

    def test_a_crash_is_booked(self):
        res = self.many([{"id": "c", "text": "# fake: crash\n"}] + [{"id": f"p{i}", "text": "x = 1\n"} for i in range(4)],
                        workers=1)
        self.assertEqual(res["c"], {"id": "c", "ok": False, "error": "blender-crash"})
        self.assertTrue(all(res[f"p{i}"]["ok"] for i in range(4)))

    def test_a_worker_that_cannot_run_aborts_the_run(self):
        dead = fake_blender(self.tmp, mode="dead", name="dead")
        with self.assertRaises(geofunc.WorkerError) as cm:
            self.many([{"id": "a", "text": "x = 1\n"}], blender=dead, idle_limit=3)
        self.assertIn("fake blender: cannot run", str(cm.exception))            # the worker log's tail

    def test_a_worker_stuck_at_start_up_is_killed(self):
        stuck = fake_blender(self.tmp, mode="stuck", name="stuck")
        L.STARTUP_MIN = 0.3
        t0 = time.time()
        with self.assertRaises(geofunc.WorkerError):
            self.many([{"id": "a", "text": "x = 1\n"}], blender=stuck, idle_limit=2, timeout=0.2, workers=1)
        self.assertLess(time.time() - t0, 30)

    def test_no_worker_outlives_its_driver(self):
        code = ("import sys, geofunc, warnings\n"
                "warnings.simplefilter('ignore')\n"
                "geofunc.run_many([{'id': 'h', 'text': '# fake: hang\\n'}], sys.argv[1], blender=sys.argv[2], "
                f"sandbox={LANDLOCK}, timeout=600)\n")
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(geofunc.__file__))))
        p = subprocess.Popen([sys.executable, "-c", code, self.out, self.bl], env=env)
        try:
            pid, status = None, os.path.join(self.out, "status.jsonl")
            for _ in range(600):
                if os.path.exists(status):
                    lines = [json.loads(ln) for ln in open(status) if ln.strip()]
                    if lines:
                        pid = lines[0]["pid"]
                        break
                time.sleep(0.05)
            self.assertIsNotNone(pid, "the worker never started")
            os.kill(pid, 0)                                                      # alive
            p.send_signal(signal.SIGTERM)
            self.assertEqual(p.wait(timeout=60), 128 + signal.SIGTERM)
            for _ in range(200):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                self.fail("the worker outlived its driver")
        finally:
            if p.poll() is None:
                p.kill()


class Resume(FakeCase):
    def test_only_what_is_missing_runs(self):
        first = self.many([{"id": f"p{i}", "text": f"x = {i}\n"} for i in range(3)])
        again = self.many([{"id": f"p{i}", "text": f"x = {i}\n"} for i in range(5)])
        self.assertEqual(sorted(self.starts()), [f"p{i}" for i in range(5)])     # each started exactly once
        self.assertEqual(sorted(again), [f"p{i}" for i in range(5)])
        self.assertEqual({k: again[k] for k in first}, first)

    def test_a_changed_program_is_refused(self):
        self.many([{"id": "a", "text": "x = 1\n"}])
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "a", "text": "x = 2\n"}])
        self.assertIn("another program text or seed", str(cm.exception))
        with self.assertRaises(ValueError):
            self.many([{"id": "a", "text": "x = 1\n", "seed": 5}])
        self.assertEqual(self.starts(), ["a"])                                   # nothing ran
        self.assertTrue(self.many([{"id": "a", "text": "x = 1\n"}])["a"]["ok"])   # the same item: its record

    def test_another_runtime_is_refused(self):
        self.many([{"id": "a", "text": "x = 1\n"}])
        stamp = os.path.join(self.out, "runtime.json")
        st = json.load(open(stamp))
        st["runtime_sha256"] = "0" * 64
        json.dump(st, open(stamp, "w"))
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "b", "text": "x = 1\n"}])
        self.assertIn("another output directory", str(cm.exception))
        os.remove(stamp)
        with self.assertRaises(ValueError):
            self.many([{"id": "b", "text": "x = 1\n"}])                          # results without a stamp

    def test_a_program_cut_short_by_a_dead_driver_is_booked(self):
        os.makedirs(self.out)
        self.many([{"id": "a", "text": "x = 1\n"}])
        with open(os.path.join(self.out, "status.jsonl"), "a") as f:
            f.write(json.dumps({"id": "b", "phase": "start", "pid": 1}) + "\n")
        with open(os.path.join(self.out, "items.json")) as f:
            known = json.load(f)
        res = self.many([{"id": "a", "text": "x = 1\n"}, {"id": "b", "text": "x = 1\n"}])
        self.assertEqual(res["b"]["error"], "blender-crash")
        self.assertIn("a", known)


class Namespace(FakeCase):
    """the program namespace: strict by default, permissive on request; part of the run's identity"""

    def test_strict_is_the_default_and_permissive_is_asked_for(self):
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1)
        argv = res["e"]["argv"]
        self.assertEqual(argv[argv.index("--namespace") + 1], "strict")
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, strict=False,
                        out=os.path.join(self.tmp, "perm"))
        argv = res["e"]["argv"]
        self.assertEqual(argv[argv.index("--namespace") + 1], "permissive")
        with open(os.path.join(self.tmp, "perm", "runtime.json")) as f:
            self.assertEqual(json.load(f)["namespace"], "permissive")

    def test_resuming_in_another_namespace_is_refused(self):
        self.many([{"id": "a", "text": "x = 1\n"}])
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "b", "text": "x = 1\n"}], strict=False)
        self.assertIn("namespace", str(cm.exception))


class Resets(FakeCase):
    """a worker whose reset fails stops before the program; the program runs again in a fresh worker"""

    def test_a_failed_reset_reruns_the_program(self):
        res = self.many([{"id": "r", "text": "# fake: reset_fail_once\n"}] +
                        [{"id": f"p{i}", "text": "x = 1\n"} for i in range(3)], workers=1)
        self.assertTrue(all(r["ok"] for r in res.values()), res)
        self.assertEqual(res["r"]["reset_retries"], 1)
        self.assertNotIn("reset_retries", res["p0"])
        self.assertEqual(self.starts().count("r"), 1)                           # no start line for the failed try
        with open(os.path.join(self.out, "worker_events.jsonl")) as f:
            ev = [json.loads(ln) for ln in f]
        self.assertEqual([(e["event"], e["id"]) for e in ev], [("reset_failed", "r")])

    def test_a_systematic_failure_aborts(self):
        with self.assertRaises(geofunc.WorkerError) as cm:
            self.many([{"id": "r", "text": "# fake: reset_fail\n"}, {"id": "a", "text": "x = 1\n"}], workers=1)
        self.assertIn("systematic", str(cm.exception))
        with open(os.path.join(self.out, "worker_events.jsonl")) as f:
            self.assertEqual(len(f.readlines()), L.RESET_RETRIES)

    def test_a_reset_that_hangs_is_killed_and_rerun(self):
        L.STARTUP_MIN = 1.0
        t0 = time.time()
        res = self.many([{"id": "a", "text": "x = 1\n"}, {"id": "h", "text": "# fake: reset_hang_once\n"}],
                        workers=1, timeout=1)
        self.assertLess(time.time() - t0, 60)
        self.assertTrue(res["a"]["ok"] and res["h"]["ok"], res)
        self.assertEqual(res["h"]["reset_retries"], 1)


class ExtraObjects(FakeCase):
    """the optional curve add-on (geofunc-extra-objects): found, verified, handed to the workers"""

    def sibling(self):
        """a verified add-on directory: the installed distribution, $GEOFUNC_EXTRA_OBJECTS or the sibling source
        tree next to this checkout; skip without one"""
        if os.environ.get("GEOFUNC_TEST_NO_EXTRA") == "1":     # test a geofunc-only installation as one
            raise unittest.SkipTest("GEOFUNC_TEST_NO_EXTRA=1")
        try:
            info = X.find()
        except X.ExtraObjectsError:
            info = None
        if info:
            return info["dir"]
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        d = os.path.join(here, "geofunc-extra-objects", "src", "geofunc_extra_objects")
        if os.path.isdir(os.path.join(d, X.ADDON)):
            return d
        raise unittest.SkipTest("no geofunc-extra-objects here")

    def test_the_directory_reaches_the_worker(self):
        d = self.sibling()
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, extra_objects=d)
        argv = res["e"]["argv"]
        self.assertEqual(argv[argv.index("--extra-objects") + 1], d)
        with open(os.path.join(self.out, "runtime.json")) as f:
            st = json.load(f)["extra_objects"]
        self.assertEqual((st["tree_sha256"], st["files"]), (X.ADDON_TREE_SHA256, X.ADDON_FILES))
        self.assertEqual(X.find(os.path.join(d, X.ADDON))["dir"], d)             # the add-on directory itself

    def test_without_it_no_option_is_passed(self):
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, extra_objects=False)
        self.assertNotIn("--extra-objects", res["e"]["argv"])

    def test_an_unverified_add_on_is_refused(self):
        bad = os.path.join(self.tmp, "fake_extra", X.ADDON)
        os.makedirs(bad)
        with open(os.path.join(bad, "__init__.py"), "w") as f:
            f.write("bl_info = {}\n")
        with self.assertRaises(X.ExtraObjectsError):
            self.many([{"id": "a", "text": "x = 1\n"}], extra_objects=os.path.dirname(bad))
        self.assertFalse(os.path.exists(self.out))
        old = os.environ.get(X.ENV_VAR)
        os.environ[X.ENV_VAR] = os.path.dirname(bad)
        try:
            with self.assertRaises(X.ExtraObjectsError):                       # named in the environment: no fall-through
                X.find()
            self.assertIsNone(X.find(False))
        finally:
            if old is None:
                os.environ.pop(X.ENV_VAR, None)
            else:
                os.environ[X.ENV_VAR] = old

    def test_resuming_with_another_add_on_is_refused(self):
        d = self.sibling()
        self.many([{"id": "a", "text": "x = 1\n"}], extra_objects=d)
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "b", "text": "x = 1\n"}], extra_objects=False)
        self.assertIn("curve add-on", str(cm.exception))


class Refusals(FakeCase):
    def test_items(self):
        for items, word in (([{"id": "a", "text": "x\n"}, {"id": "a", "text": "y\n"}], "duplicate"),
                            ([{"id": "a"}], "exactly one"),
                            ([{"id": "a", "text": "x\n", "code": __file__}], "exactly one"),
                            ([{"text": "x\n"}], "'id'"),
                            ([{"id": "a", "text": "x\n", "glb": os.path.join(self.tmp, "elsewhere.glb")}], "not below"),
                            ([{"id": "a", "text": "x\n", "seed": 1, "seed_key": "k"}], "not both"),
                            ([{"id": "a", "text": "x\n", "seed": -1}], "seed must be")):
            with self.assertRaises(ValueError) as cm:
                self.many(items)
            self.assertIn(word, str(cm.exception))
        self.assertFalse(os.path.exists(self.out))                               # refused before anything is made
        with self.assertRaises(FileNotFoundError):
            self.many([{"id": "a", "code": os.path.join(self.tmp, "missing.py")}])

    def test_other_blender_versions(self):
        for version in ("4.2.3 LTS", "5.0.0", "5.0.10", "5.1.0", "4.5.16"):
            other = fake_blender(self.tmp, version=version, name="b" + version.split()[0])
            with self.assertRaises(geofunc.BlenderVersionError) as cm:
                self.many([{"id": "a", "text": "x\n"}], blender=other)
            self.assertIn("5.0.1", str(cm.exception))
            with self.assertRaises(geofunc.BlenderVersionError):
                geofunc.find_blender(other)
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual(geofunc.find_blender(self.bl), self.bl)

    def test_not_a_blender(self):
        junk = os.path.join(self.tmp, "junk")
        with open(junk, "w") as f:
            f.write("#!/bin/sh\necho hello\n")
        os.chmod(junk, 0o755)
        with self.assertRaises(geofunc.BlenderVersionError):
            geofunc.find_blender(junk)
        with self.assertRaises(geofunc.BlenderNotFound):
            geofunc.find_blender(os.path.join(self.tmp, "nothing-here"))
        plain = os.path.join(self.tmp, "plain.txt")
        open(plain, "w").close()
        with self.assertRaises(geofunc.BlenderNotFound):
            geofunc.find_blender(plain)                                          # not executable

    def test_where_blender_is_looked_for(self):
        """the argument, then $GEOFUNC_BLENDER, then PATH; the first one named decides"""
        d1, d2 = os.path.join(self.tmp, "one"), os.path.join(self.tmp, "two")
        os.makedirs(d1)
        os.makedirs(d2)
        arg, env_bl, on_path = fake_blender(self.tmp, name="arg"), fake_blender(d1), fake_blender(d2)
        old = {k: os.environ.get(k) for k in ("PATH", B.ENV_VAR)}
        try:
            os.environ["PATH"] = d2
            os.environ[B.ENV_VAR] = env_bl
            self.assertEqual(B.locate(arg), (arg, "argument"))
            self.assertEqual(B.locate(), (env_bl, "$GEOFUNC_BLENDER"))
            del os.environ[B.ENV_VAR]
            self.assertEqual(B.locate(), (on_path, "PATH"))
            os.environ[B.ENV_VAR] = os.path.join(self.tmp, "gone")              # named but missing: no fall-through
            with self.assertRaises(geofunc.BlenderNotFound):
                B.locate()
            del os.environ[B.ENV_VAR]
            os.environ["PATH"] = self.tmp + os.sep + "empty"
            with self.assertRaises(geofunc.BlenderNotFound):
                B.locate()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_a_broken_payload_runs_nothing(self):
        old = payload.BASE_RUNTIME_SHA256              # CHANGES.json then no longer agrees with the package
        payload.BASE_RUNTIME_SHA256 = "f" * 64
        try:
            with self.assertRaises(geofunc.PayloadError):
                self.many([{"id": "a", "text": "x\n"}])
        finally:
            payload.BASE_RUNTIME_SHA256 = old
        self.assertFalse(os.path.exists(self.out))


class Confinement(FakeCase):
    @unittest.skipUnless(LANDLOCK, NEED_LANDLOCK)
    def test_the_launcher_confines_writes_to_the_output_directory(self):
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        leak, inside = os.path.join(outside, "leak.txt"), os.path.join(self.out, "cwd", "inside.txt")
        res = self.many([{"id": "out", "text": f"# fake: escape {leak}\n"},
                         {"id": "in", "text": f"# fake: escape {inside}\n"}], sandbox=True)
        self.assertEqual((res["out"]["escaped"], res["out"]["escape_error"]), (False, "PermissionError"))
        self.assertEqual(os.listdir(outside), [])
        self.assertTrue(res["in"]["escaped"])
        self.assertTrue(os.path.isfile(inside))

    @unittest.skipUnless(LANDLOCK, NEED_LANDLOCK)
    def test_pooled_workers_write_only_their_own_places(self):
        """a pooled worker may write its scratch, the claims, the status file and the GLB directories -- not
        the program files of the call (a later program's text), the driver's records or the directory itself"""
        targets = {"code": os.path.join(self.out, "code", "b.py"), "items": os.path.join(self.out, "items.json"),
                   "stamp": os.path.join(self.out, "runtime.json"), "root": os.path.join(self.out, "new.txt")}
        res = self.many([{"id": f"w_{k}", "text": f"# fake: escape {p}\n"} for k, p in targets.items()] +
                        [{"id": "b", "text": "x = 1\n"}], workers=1, sandbox=True)
        for k in targets:
            self.assertEqual((res[f"w_{k}"]["escaped"], res[f"w_{k}"]["escape_error"]), (False, "PermissionError"), k)
        with open(targets["code"]) as f:
            self.assertNotIn("leak", f.read())

    @unittest.skipUnless(LANDLOCK, NEED_LANDLOCK)
    def test_a_link_at_another_programs_glb_is_refused(self):
        """a GLB that is not a regular file of its own (a link a later program planted) is no result"""
        target = os.path.join(self.tmp, "elsewhere.glb")
        with open(target, "wb") as f:
            f.write(b"glTF-not-this-program's")
        victim = os.path.join(self.out, "glb", "victim.glb")
        res = self.many([{"id": "victim", "text": "x = 1\n"},
                         {"id": "z_attacker", "text": f"# fake: symlink {victim} {target}\n"}], workers=1,
                        sandbox=True)
        self.assertTrue(res["z_attacker"]["planted"])
        self.assertFalse(res["victim"]["ok"])
        self.assertEqual(res["victim"]["error"], "glb: a symbolic link")

    @unittest.skipUnless(LANDLOCK, NEED_LANDLOCK)
    def test_a_fifo_in_the_claims_does_not_stop_the_driver(self):
        """the driver opens nothing a program planted without O_NONBLOCK and a regular-file check"""
        t0 = time.time()
        res = self.many([{"id": "a_fifo", "text": "# fake: claimfifo z_late\n"}, {"id": "z_late", "text": "x = 1\n"}],
                        workers=1, sandbox=True)
        self.assertLess(time.time() - t0, 60)
        self.assertTrue(res["a_fifo"]["planted"])
        self.assertTrue(res["z_late"]["ok"], res["z_late"])

    def test_without_the_sandbox_there_is_a_warning_and_no_confinement(self):
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        leak = os.path.join(outside, "leak.txt")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = geofunc.run_many([{"id": "out", "text": f"# fake: escape {leak}\n"}], self.out, blender=self.bl,
                                   sandbox=False)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) and "WITHOUT the sandbox" in str(w.message)
                            for w in caught))
        self.assertTrue(res["out"]["escaped"])
        self.assertTrue(os.path.isfile(leak))

    def test_sandbox_true_needs_landlock(self):
        old = S.landlock_abi
        S.landlock_abi = lambda: 0
        try:
            with self.assertRaises(geofunc.SandboxUnavailable):
                geofunc.run_many([{"id": "a", "text": "x\n"}], self.out, blender=self.bl)
        finally:
            S.landlock_abi = old
        self.assertFalse(os.path.exists(self.out))

    def test_selftest(self):
        r = subprocess.run([sys.executable, os.path.abspath(S.__file__), "--selftest"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS", r.stdout)


class Isolate(FakeCase):
    """isolate=True -- every program in a process and a directory of its own"""

    def test_every_program_in_its_own_process_and_directory(self):
        res = self.many([{"id": f"p{i}", "text": "# fake: env\n"} for i in range(5)], isolate=True, workers=3)
        self.assertTrue(all(r["ok"] for r in res.values()), res)
        self.assertEqual(len({r["argv"][r["argv"].index("--list") + 1] for r in res.values()}), 5)
        self.assertEqual(len(set(self.pids())), 5)
        for uid, r in res.items():
            argv = r["argv"]
            self.assertEqual(argv[argv.index("--max-per-run") + 1], "1")
            self.assertEqual(r["cwd"], os.path.join(self.out, "items", uid, "cwd"))
            self.assertEqual(r["glb"], os.path.join(self.out, "glb", uid + ".glb"))
            self.assertTrue(os.path.isfile(r["glb"]))
        self.assertFalse(os.path.exists(os.path.join(self.out, "items")))     # removed after the run
        with open(os.path.join(self.out, "runtime.json")) as f:
            st = json.load(f)
        self.assertEqual((st["isolate"], st["per_worker"]), (True, 1))
        self.assertEqual(sorted(self.starts()), sorted(res))                    # the call's status file has them all

    @unittest.skipUnless(LANDLOCK, NEED_LANDLOCK)
    def test_a_program_reaches_nothing_of_another(self):
        """another program's directory, the call's status file and code are out of reach (writes)"""
        other = os.path.join(self.out, "items", "z_victim", "status.jsonl")
        res = self.many([{"id": "a_attacker", "text": f"# fake: escape {other}\n"},
                         {"id": "b_attacker", "text": f"# fake: escape {os.path.join(self.out, 'status.jsonl')}\n"},
                         {"id": "c_attacker", "text": f"# fake: escape {os.path.join(self.out, 'code', 'x.py')}\n"},
                         {"id": "z_victim", "text": "x = 1\n"}], isolate=True, workers=1, sandbox=True)
        for k in ("a_attacker", "b_attacker", "c_attacker"):
            self.assertFalse(res[k]["escaped"], k)
        self.assertTrue(res["z_victim"]["ok"])

    def test_hang_crash_and_failure(self):
        t0 = time.time()
        res = self.many([{"id": "h", "text": "# fake: hang\n"}, {"id": "c", "text": "# fake: crash\n"},
                         {"id": "r", "text": "# fake: raise\n"}, {"id": "a", "text": "x = 1\n"}],
                        isolate=True, workers=2, timeout=1.5)
        self.assertLess(time.time() - t0, 60)
        self.assertEqual(res["h"], {"id": "h", "ok": False, "error": "hang: no result within 2s"})
        self.assertEqual(res["c"], {"id": "c", "ok": False, "error": "blender-crash"})
        self.assertEqual(res["r"]["error"], "ValueError: boom")
        self.assertTrue(res["a"]["ok"])

    def test_a_failed_reset_reruns_the_program(self):
        res = self.many([{"id": "r", "text": "# fake: reset_fail_once\n"}, {"id": "a", "text": "x = 1\n"}],
                        isolate=True, workers=1)
        self.assertTrue(all(r["ok"] for r in res.values()), res)
        self.assertEqual(res["r"]["reset_retries"], 1)
        with self.assertRaises(geofunc.WorkerError):
            self.many([{"id": "r", "text": "# fake: reset_fail\n"}], isolate=True, workers=1,
                      out=os.path.join(self.tmp, "sys"))

    def test_resume_and_mixing_schedules(self):
        first = self.many([{"id": f"p{i}", "text": "x = 1\n"} for i in range(2)], isolate=True)
        again = self.many([{"id": f"p{i}", "text": "x = 1\n"} for i in range(3)], isolate=True)
        self.assertEqual({k: again[k] for k in first}, first)
        self.assertEqual(sorted(self.starts()), ["p0", "p1", "p2"])
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "p3", "text": "x = 1\n"}])                      # pooled into an isolated directory
        self.assertIn("isolate", str(cm.exception))

    def test_a_worker_that_cannot_run_aborts_the_run(self):
        dead = fake_blender(self.tmp, mode="dead", name="dead")
        with self.assertRaises(geofunc.WorkerError):
            self.many([{"id": "a", "text": "x = 1\n"}], blender=dead, idle_limit=3, isolate=True)


class Single(FakeCase):
    def one(self, program, out, **kw):
        kw.setdefault("blender", self.bl)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("extra_objects", False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run(program, out, **kw)

    def test_a_file(self):
        src = os.path.join(self.tmp, "chair_012.py")
        with open(src, "w") as f:
            f.write("x = 1\n")
        out = os.path.join(self.tmp, "results", "deep", "chair.glb")
        rec = self.one(src, out)
        self.assertTrue(rec["ok"])
        self.assertEqual((rec["glb"], rec["id"]), (out, "chair_012"))
        self.assertTrue(os.path.isfile(out))
        self.assertEqual(rec["seed_literal"], seed_for("chair_012"))            # the file's stem is the seed key
        self.assertEqual(self.one(src, out, seed_key="other")["seed_literal"], seed_for("other"))
        self.assertEqual(self.one(src, out, seed=3)["seed_literal"], 3)

    def test_text(self):
        out = os.path.join(self.tmp, "t.glb")
        self.assertEqual(self.one("x = 1\n", out, seed_key="k")["seed_literal"], seed_for("k"))
        with self.assertRaises(ValueError):
            self.one("x = 1\n", out)                                             # text needs a seed
        with self.assertRaises(ValueError):
            self.one("x = 1\n", out, seed_key="k", seed=1)

    def test_a_failed_run_leaves_no_older_result(self):
        out = os.path.join(self.tmp, "t.glb")
        with open(out, "w") as f:
            f.write("an older result")
        rec = self.one("# fake: raise\n", out, seed=1)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["error"], "ValueError: boom")
        self.assertFalse(os.path.exists(out))

    def test_a_failed_run_keeps_its_traceback_and_log(self):
        """the worker's directory is removed, its traceback and log tail are in the record"""
        rec = self.one("# fake: raise\n", os.path.join(self.tmp, "t.glb"), seed=1)
        self.assertIn("Traceback (most recent call last)", rec["traceback"])
        self.assertIn("ValueError: boom", rec["worker_log"])

    def test_nothing_is_left_in_the_temporary_directory(self):
        """run()'s own directory below $TMPDIR is removed -- a temporary directory of the test's own (the machine's
        /tmp holds other runs' directories while they run: two suites on one machine would make this test fail)"""
        import tempfile
        d = os.path.join(self.tmp, "tmpdir")
        os.makedirs(d)
        old_dir, old_env = tempfile.tempdir, os.environ.get("TMPDIR")
        tempfile.tempdir = os.environ["TMPDIR"] = d
        try:
            self.one("x = 1\n", os.path.join(self.tmp, "t.glb"), seed=1)
        finally:
            tempfile.tempdir = old_dir
            if old_env is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = old_env
        self.assertEqual(sorted(os.listdir(d)), [])


if __name__ == "__main__":
    unittest.main()
