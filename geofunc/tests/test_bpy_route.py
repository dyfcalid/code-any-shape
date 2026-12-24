# SPDX-License-Identifier: Apache-2.0
"""The opt-in bpy runtime of geofunc 1.1.0 (profile gf-1-bpy52) through the launcher, against stand-ins
(harness.fake_bpy_runtime, harness.fake_blender): which runtime is chosen and how, what is refused, the worker's
command and environment, one CPU per live worker across concurrent calls, the read allow-list, the stamp and the
records, resuming, the doctor and the command line; the environment geofunc runs in as that runtime (the extra
geofunc[bpy]) and the extra's pins.  No Blender, no bpy needed."""
import json
import os
import subprocess
import sys
import threading
import unittest
import warnings

import geofunc
from geofunc import payload
from geofunc.exec import blender as B
from geofunc.exec import bpyrt as R
from geofunc.exec import launcher as L
from geofunc.exec import runtimes as RT
from geofunc.exec import sandbox as S
from harness import FakeEnv, TempDirCase, fake_blender, fake_bpy_runtime

LANDLOCK = S.landlock_abi() > 0 and S.seccomp_supported() is None


class BpyCase(TempDirCase, FakeEnv):
    """a fake bpy runtime in self.home and a fake Blender 5.0.1 binary in self.bl; $GEOFUNC_* cleared, and the
    environment the suite runs in hidden from the lookup (exec/bpyrt.environment: class Environment stands in for it)"""

    ENV = ("GEOFUNC_RUNTIME", "GEOFUNC_BPY_HOME", "GEOFUNC_BLENDER", "XDG_CACHE_HOME")

    def setUp(self):
        super().setUp()
        self.set_reads()
        self._env = {k: os.environ.pop(k, None) for k in self.ENV}
        self.home = fake_bpy_runtime(os.path.join(self.tmp, "rt"))
        self.bl = fake_blender(self.tmp)
        self.out = os.path.join(self.tmp, "out")
        self._poll = L.POLL
        L.POLL = 0.05
        R._PROBES.clear()
        B._PROBES.clear()
        self._lookup = (R.environment, R.user_site_bpy)
        R.environment, R.user_site_bpy = (lambda: None), (lambda: None)

    def tearDown(self):
        R.environment, R.user_site_bpy = self._lookup
        L.POLL = self._poll
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.unset_reads()
        super().tearDown()

    def many(self, items, **kw):
        kw.setdefault("workers", 2)
        kw.setdefault("sandbox", LANDLOCK)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run_many(items, kw.pop("out", self.out), **kw)

    def stamp(self, out=None):
        with open(os.path.join(out or self.out, "runtime.json")) as f:
            return json.load(f)


class Selection(BpyCase):
    def test_the_default_is_the_binary(self):
        """no runtime named: the Blender 5.0.1 binary, profile gf-1, exactly as in geofunc 1.0.2"""
        self.assertEqual(RT.kind(), "binary")
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, blender=self.bl)
        self.assertEqual(res["e"]["gf_profile"], "gf-1")
        self.assertEqual(res["e"]["argv"][:2], ["-b", "--factory-startup"])         # the binary, no entry script
        self.assertNotIn("GEOFUNC_CPU", res["e"]["env"])                           # not bound to a CPU
        st = self.stamp()
        self.assertEqual((st["runtime"], st["profile"], st["blender"]), ("binary", "gf-1", "Blender 5.0.1"))
        self.assertNotIn("blender_python", st)

    def test_runtime_bpy(self):
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, runtime="bpy", bpy_home=self.home)
        rec = res["e"]
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["gf_profile"], "gf-1-bpy52")
        self.assertEqual(rec["argv"][:3], ["-s", "-B", R.entry()])
        self.assertEqual(rec["argv"][3:9], ["-b", "--factory-startup", "-t", "1", "--python", payload.runner()])
        st = self.stamp()
        self.assertEqual((st["runtime"], st["profile"], st["blender"]), ("bpy", "gf-1-bpy52", "Blender 5.2.6"))
        self.assertEqual((st["blender_python"], st["blender_numpy"], st["blender_malloc"]),
                         ("3.13.18", "2.5.5", "tbbmalloc_proxy"))
        self.assertEqual((st["bpy_home"], st["bpy_lock_sha256"]), (self.home, R.LOCK_SHA256))
        self.assertEqual(st["blender_bin"], os.path.realpath(R.python_of(self.home)))

    def test_from_the_environment(self):
        os.environ["GEOFUNC_RUNTIME"] = "bpy"
        os.environ["GEOFUNC_BPY_HOME"] = self.home
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1)
        self.assertEqual(res["a"]["gf_profile"], "gf-1-bpy52")
        os.environ["GEOFUNC_RUNTIME"] = "blender"
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "a", "text": "x = 1\n"}], out=os.path.join(self.tmp, "o2"))
        self.assertIn("GEOFUNC_RUNTIME", str(cm.exception))

    def test_geofunc_blender_still_names_the_binary(self):
        """$GEOFUNC_BLENDER = a Blender binary (code_any_shape/render.py reads it too) and the bpy runtime together"""
        os.environ["GEOFUNC_BLENDER"] = self.bl
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1, runtime="bpy", bpy_home=self.home)
        self.assertEqual(res["a"]["gf_profile"], "gf-1-bpy52")
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1, out=os.path.join(self.tmp, "o2"))
        self.assertEqual(res["a"]["gf_profile"], "gf-1")
        self.assertEqual(geofunc.find_blender(), self.bl)

    def test_contradictions(self):
        with self.assertRaises(ValueError):
            self.many([{"id": "a", "text": "x = 1\n"}], runtime="bpy", blender=self.bl)
        with self.assertRaises(ValueError):
            self.many([{"id": "a", "text": "x = 1\n"}], runtime="binary", bpy_home=self.home, blender=self.bl)
        with self.assertRaises(ValueError):
            self.many([{"id": "a", "text": "x = 1\n"}], runtime="BPY")
        self.assertFalse(os.path.exists(self.out))

    def test_an_argument_beats_the_environment(self):
        """$GEOFUNC_RUNTIME=bpy and code written for 1.0.x that names its binary: blender= without runtime= runs the
        binary; a contradiction names where each side came from; the doctor follows the same rule"""
        os.environ["GEOFUNC_RUNTIME"] = "bpy"
        os.environ["GEOFUNC_BPY_HOME"] = self.home
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1, blender=self.bl)
        self.assertEqual(res["a"]["gf_profile"], "gf-1")
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1, out=os.path.join(self.tmp, "o2"))
        self.assertEqual(res["a"]["gf_profile"], "gf-1-bpy52")
        self.assertEqual(geofunc.doctor(blender=self.bl, run=False)["runtime"], "binary")
        with self.assertRaises(ValueError) as cm:
            RT.select("bpy", blender=self.bl)
        self.assertIn('runtime="bpy"', str(cm.exception))
        os.environ["GEOFUNC_RUNTIME"] = "binary"
        with self.assertRaises(ValueError) as cm:
            RT.select(bpy_home=self.home)
        self.assertIn("$GEOFUNC_RUNTIME=binary", str(cm.exception))
        del os.environ["GEOFUNC_RUNTIME"]
        with self.assertRaises(ValueError) as cm:
            RT.select(bpy_home=self.home)
        self.assertIn("the default runtime", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            RT.select(blender=self.bl, bpy_home=self.home)
        self.assertIn("pass one of them", str(cm.exception))

    def test_where_the_bpy_runtime_is_looked_for(self):
        """the argument, then $GEOFUNC_BPY_HOME, then $XDG_CACHE_HOME/geofunc/bpy-5.2.6 (else ~/.cache); the first
        named decides"""
        cache = os.path.join(self.tmp, "cache")
        os.environ["XDG_CACHE_HOME"] = cache
        self.assertEqual(R.default_dir(), os.path.join(cache, "geofunc", "bpy-5.2.6"))
        with self.assertRaises(geofunc.BlenderNotFound) as cm:
            R.locate()
        self.assertIn("geofunc setup", str(cm.exception))
        fake_bpy_runtime(R.default_dir())
        self.assertEqual(R.locate(), (R.default_dir(), "default"))
        os.environ["GEOFUNC_BPY_HOME"] = self.home
        self.assertEqual(R.locate(), (self.home, "$GEOFUNC_BPY_HOME"))
        other = fake_bpy_runtime(os.path.join(self.tmp, "other"))
        self.assertEqual(R.locate(other), (other, "argument"))
        os.environ["GEOFUNC_BPY_HOME"] = os.path.join(self.tmp, "gone")             # named but missing
        with self.assertRaises(geofunc.BlenderNotFound):
            R.locate()


class Accepted(BpyCase):
    """only a complete runtime of `geofunc setup` from this lock, with the probe's fields, numpy 2.5.5 and
    TBB's malloc proxy; never a Blender binary"""

    def refused(self, home, why):
        R._PROBES.clear()
        with self.assertRaises((geofunc.BlenderVersionError, geofunc.BlenderNotFound)) as cm:
            RT.select("bpy", bpy_home=home)
        self.assertIn(why, str(cm.exception))
        return str(cm.exception)

    def test_the_fake_is_accepted(self):
        rt = RT.select("bpy", bpy_home=self.home)
        self.assertEqual((rt.kind, rt.profile, rt.home), ("bpy", "gf-1-bpy52", self.home))
        self.assertEqual(rt.command(), [R.python_of(self.home), "-s", "-B", R.entry()])

    def test_a_blender_binary_is_refused(self):
        msg = self.refused(self.bl, "not a directory")
        self.assertIn("GEOFUNC_BLENDER", msg)
        binary_dir = os.path.join(self.tmp, "bin52")
        os.makedirs(binary_dir)
        fake_blender(binary_dir, version="5.2.6", name="blender")
        self.refused(binary_dir, "did not make")

    def test_an_interrupted_setup_is_refused(self):
        msg = self.refused(fake_bpy_runtime(os.path.join(self.tmp, "a"), record=False), "interrupted")
        self.assertIn("completes it", msg)
        self.assertNotIn("--force", msg)                    # setup redoes an interrupted setup without --force
        msg = self.refused(fake_bpy_runtime(os.path.join(self.tmp, "b"), stamp=False), "did not make")
        self.assertIn("--dir DIR", msg)                     # setup leaves a directory it did not make alone

    def test_two_runtimes_on_one_interpreter(self):
        """a venv's python3 links to its base interpreter, which two runtimes can share (`geofunc setup --python X`
        twice): each is accepted as itself, in either order, in one process (the probe cache keys on the venv)"""
        fields = {"prefix": "@venv", "bpy module": "@venv/lib/python3.13/site-packages/bpy"}
        a = fake_bpy_runtime(os.path.join(self.tmp, "a"), fields=fields)
        b = fake_bpy_runtime(os.path.join(self.tmp, "b"), fields=fields)
        pb = os.path.join(b, "venv", "bin", "python3")
        os.remove(pb)
        os.symlink(os.path.join(a, "venv", "bin", "python3"), pb)
        self.assertEqual(os.path.realpath(pb), os.path.realpath(os.path.join(a, "venv", "bin", "python3")))
        for first, second in ((a, b), (b, a)):
            R._PROBES.clear()
            for home in (first, second):
                rt = RT.select("bpy", bpy_home=home)
                self.assertEqual(rt.home, home)
                self.assertEqual(os.path.realpath(rt.info["prefix"]), os.path.realpath(os.path.join(home, "venv")))

    def test_another_lock_is_refused(self):
        msg = self.refused(fake_bpy_runtime(os.path.join(self.tmp, "a"), lock="0" * 64), "not from this geofunc's lock")
        self.assertIn("geofunc setup --force", msg)

    def test_the_pinned_distributions(self):
        self.refused(fake_bpy_runtime(os.path.join(self.tmp, "a"), dists={"bpy": "5.2.6", "numpy": "2.5.5"}),
                     "tbb missing")
        self.refused(fake_bpy_runtime(os.path.join(self.tmp, "b"),
                                      dists={"bpy": "5.2.6", "numpy": "2.4.0", "tbb": "2023.2.0"}), "numpy 2.4.0")

    def test_the_probe(self):
        for fields, why in (({"numpy": "2.4.0"}, "numpy 2.4.0"), ({"malloc": "libc"}, "malloc proxy"),
                            ({"python": "3.12.9"}, "Python 3.12.9"),
                            ({"bpy module": "/elsewhere/bpy"}, "no bpy module"),
                            ({"base prefix": os.path.expanduser("~")}, "home directory")):
            with self.subTest(fields=fields):
                self.refused(fake_bpy_runtime(os.path.join(self.tmp, "x" + str(len(os.listdir(self.tmp)))),
                                              fields=fields), why)
        for version in ("5.0.1", "5.2.5", "5.2.60", "5.3.0"):
            with self.subTest(version=version):
                self.refused(fake_bpy_runtime(os.path.join(self.tmp, "v" + version), version=version), "not Blender")

    def test_no_bpy_fields_is_a_binary(self):
        """a stand-in that prints only Blender's version lines (a binary, not the module) is refused by the probe"""
        home = fake_bpy_runtime(os.path.join(self.tmp, "a"))
        fake_blender(os.path.join(home, "venv", "bin"), version="5.2.6", name="python3")      # no bpy fields
        self.refused(home, "no bpy module")

    def test_doctor_reports_the_refusal(self):
        rep = geofunc.doctor(runtime="bpy", bpy_home=fake_bpy_runtime(os.path.join(self.tmp, "a"),
                                                                       fields={"numpy": "2.4.0"}), run=False)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("numpy 2.4.0" in p for p in rep["problems"]))
        self.assertEqual(rep["runtime"], "bpy")


class ReadAllowList(BpyCase):
    """the read allow-list: the runtime's directory is added only with setup's stamp or a pyvenv.cfg, symlinks
    resolved; never the root, the home directory or a directory above it"""

    def test_read_dirs(self):
        info = R.check(self.home)
        dirs = R.read_dirs(self.home, info)
        self.assertEqual(dirs, [os.path.realpath(self.home), os.path.realpath(os.path.join(self.home, "venv")),
                                os.path.realpath(os.path.join(self.home, "python"))])
        bare = os.path.join(self.tmp, "bare")
        os.makedirs(bare)
        self.assertEqual(R.read_dirs(bare, {}), [])                                  # no stamp, no pyvenv.cfg
        link = os.path.join(self.tmp, "link")
        os.symlink(self.home, link)
        self.assertEqual(R.read_dirs(link, {})[0], os.path.realpath(self.home))       # the link resolved first
        home = os.path.expanduser("~")
        self.assertEqual(R.read_dirs(home, {"prefix": home, "base_prefix": os.sep}), [])   # never $HOME or /
        self.assertTrue(R.too_wide(home) and R.too_wide(os.sep) and R.too_wide(os.path.dirname(home)))
        self.assertFalse(R.too_wide(self.home))

    def test_the_launcher_uses_them(self):
        rt = RT.select("bpy", bpy_home=self.home)
        got = L._read_paths(rt, None)
        self.assertEqual(got[:3], R.read_dirs(self.home, rt.info))
        self.assertIn(os.path.realpath(payload.root()), got)
        binary = RT.select("binary", blender=self.bl)
        self.assertEqual(L._read_paths(binary, None)[0], os.path.dirname(os.path.realpath(self.bl)))
        self.assertEqual(L._read_paths(self.bl, None)[0], os.path.dirname(os.path.realpath(self.bl)))


class Cpus(BpyCase):
    """every live bpy worker gets one of the caller's CPUs, spread across concurrent calls"""

    def setUp(self):
        super().setUp()
        self.cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        if len(self.cpus) < 2:
            self.skipTest("needs at least two CPUs")

    def test_one_call_spreads_its_workers(self):
        n = min(3, len(self.cpus))
        res = self.many([{"id": f"e{i}", "text": "# fake: envsleep 1.5\n"} for i in range(n)], workers=n,
                        runtime="bpy", bpy_home=self.home)
        got = sorted(int(r["env_values"]["GEOFUNC_CPU"]) for r in res.values())
        self.assertEqual(len(set(got)), n, got)
        self.assertTrue(set(got) <= set(self.cpus))

    def test_concurrent_runs_spread(self):
        """four geofunc.run() calls in threads at once: four CPUs (1.1.0's first build gave all four the lowest)"""
        n = min(4, len(self.cpus))
        got, errors = {}, []

        def one(i):
            try:
                rec = geofunc.run("# fake: envsleep 2\n", os.path.join(self.tmp, f"r{i}.glb"), seed=i, runtime="bpy",
                                  bpy_home=self.home, sandbox=LANDLOCK)
                got[i] = int(rec["env_values"]["GEOFUNC_CPU"])
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(set(got.values())), n, got)
        self.assertEqual(L._CPUS._use, {})                                           # every CPU given back

    def test_another_process_holds_a_cpu(self):
        """the lock file of the first CPU held elsewhere (another process): the worker takes the next"""
        import fcntl
        d = L._CPUS._lock_dir()
        if d is None:
            self.skipTest("no directory for the CPU locks")
        fd = os.open(os.path.join(d, f"cpu{self.cpus[0]}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            p = subprocess.Popen([sys.executable, "-c", "import fcntl, os, sys, time; fd = os.open(sys.argv[1], "
                                  "os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); "
                                  "time.sleep(60)", os.path.join(d, f"cpu{self.cpus[0]}.lock")],
                                 stdout=subprocess.PIPE, text=True)
            self.addCleanup(p.kill)
            self.assertEqual(p.stdout.readline().strip(), "held")
            res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, runtime="bpy", bpy_home=self.home)
            self.assertNotEqual(int(res["e"]["env_values"]["GEOFUNC_CPU"]), self.cpus[0])
        finally:
            os.close(fd)

    def test_binary_workers_are_not_bound(self):
        res = self.many([{"id": "e", "text": "# fake: env\n"}], workers=1, blender=self.bl)
        self.assertNotIn("GEOFUNC_CPU", res["e"]["env"])


class Records(BpyCase):
    def test_profile_and_resume(self):
        res = self.many([{"id": "a", "text": "x = 1\n"}], workers=1, runtime="bpy", bpy_home=self.home)
        self.assertEqual(res["a"]["gf_profile"], "gf-1-bpy52")
        self.assertIn("gf_bpy", res["a"])
        # a directory of the bpy runtime is not resumed by the binary, nor the other way round
        with self.assertRaises(ValueError) as cm:
            self.many([{"id": "b", "text": "x = 1\n"}], workers=1, blender=self.bl)
        self.assertIn("profile", str(cm.exception))
        out2 = os.path.join(self.tmp, "o2")
        self.many([{"id": "a", "text": "x = 1\n"}], workers=1, blender=self.bl, out=out2)
        with self.assertRaises(ValueError):
            self.many([{"id": "b", "text": "x = 1\n"}], workers=1, runtime="bpy", bpy_home=self.home, out=out2)

    def test_a_failure_names_the_profile(self):
        """a record the launcher writes itself (a crash) names the bpy runtime's profile, in the returned record and in
        the status file; runtime.json's runtime tag is built from the run's profile"""
        for isolate in (False, True):
            out = os.path.join(self.tmp, f"o_{isolate}")
            res = self.many([{"id": "c", "text": "# fake: crash\n"}], workers=1, runtime="bpy", bpy_home=self.home,
                            isolate=isolate, out=out)
            self.assertFalse(res["c"]["ok"])
            self.assertEqual(res["c"]["error"], "blender-crash")
            self.assertEqual(res["c"]["gf_profile"], "gf-1-bpy52")
            lines = [json.loads(ln) for ln in open(os.path.join(out, "status.jsonl")) if ln.strip()]
            final = [x for x in lines if "ok" in x]
            self.assertTrue(final)
            self.assertTrue(all(x.get("gf_profile") == "gf-1-bpy52" for x in final), final)
            self.assertTrue(self.stamp(out)["runtime_tag"].startswith("gf-1-bpy52-"), self.stamp(out)["runtime_tag"])
        out = os.path.join(self.tmp, "o_binary")
        self.many([{"id": "c", "text": "# fake: crash\n"}], workers=1, blender=self.bl, out=out)
        self.assertTrue(self.stamp(out)["runtime_tag"].startswith("gf-1-"))
        self.assertFalse(self.stamp(out)["runtime_tag"].startswith("gf-1-bpy52"))

    def test_run(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rec = geofunc.run("x = 1\n", os.path.join(self.tmp, "a.glb"), seed=1, runtime="bpy", bpy_home=self.home,
                              sandbox=LANDLOCK)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["gf_profile"], "gf-1-bpy52")


class Doctor(BpyCase):
    def test_doctor_bpy(self):
        rep = geofunc.doctor(runtime="bpy", bpy_home=self.home)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((rep["runtime"], rep["geofunc"]["profile"]), ("bpy", "gf-1-bpy52"))
        self.assertEqual(rep["blender"]["version_line"], "Blender 5.2.6")
        self.assertEqual(rep["smoke"]["gf_profile"], "gf-1-bpy52")
        from geofunc._doctor import render
        text = render(rep)
        self.assertIn("bpy runtime", text)
        self.assertIn("gf-1-bpy52", text)

    def test_doctor_default_is_the_binary(self):
        rep = geofunc.doctor(blender=self.bl)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((rep["runtime"], rep["geofunc"]["profile"]), ("binary", "gf-1"))
        with self.assertRaises(ValueError):
            geofunc.doctor(runtime="bpy", blender=self.bl)


class Cli(BpyCase):
    def call(self, *argv):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from geofunc import cli
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:                      # argparse
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_run_and_doctor(self):
        prog = os.path.join(self.tmp, "p.py")
        with open(prog, "w") as f:
            f.write("x = 1\n")
        flags = [] if LANDLOCK else ["--no-sandbox"]
        rc, out, err = self.call("run", prog, "-o", os.path.join(self.tmp, "p.glb"), "--runtime", "bpy",
                                 "--bpy-home", self.home, "--json", *flags)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["gf_profile"], "gf-1-bpy52")
        rc, _, err = self.call("run", prog, "-o", os.path.join(self.tmp, "q.glb"), "--runtime", "bpy",
                               "--blender", self.bl, *flags)
        self.assertEqual(rc, 2)
        self.assertIn("blender=", err)
        rc, _, _ = self.call("run", prog, "-o", os.path.join(self.tmp, "q.glb"), "--runtime", "blender", *flags)
        self.assertEqual(rc, 2)                                                     # argparse: binary or bpy
        rc, out, err = self.call("doctor", "--runtime", "bpy", "--bpy-home", self.home, "--json", "--no-run")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["geofunc"]["profile"], "gf-1-bpy52")
        rc, out, _ = self.call("version", "--json")
        self.assertEqual(json.loads(out)["profiles"], {"binary": "gf-1", "bpy": "gf-1-bpy52"})
        self.assertEqual(json.loads(out)["profile"], "gf-1")

    def test_setup_options(self):
        from geofunc import cli
        a = cli.parser().parse_args(["setup", "--dir", "/x", "--python", "/y", "--force", "--json"])
        self.assertEqual((a.dir, a.python, a.force, a.json), ("/x", "/y", True, True))
        a = cli.parser().parse_args(["run", "p.py", "-o", "o.glb"])
        self.assertEqual((a.runtime, a.bpy_home, a.blender), (None, None, None))


class Environment(BpyCase):
    """the environment geofunc runs in as `pip install "geofunc[bpy]"` leaves it (a stand-in: a venv holding the
    pinned distributions and a fake interpreter): looked for after setup's place, accepted on the lock's pins and the
    same probe, refused -- naming the package, the pin, the extra and `geofunc setup` -- otherwise"""

    def setUp(self):
        super().setUp()
        os.environ["XDG_CACHE_HOME"] = os.path.join(self.tmp, "cache")          # no runtime in setup's place
        self.envdir = self.environment("envroot")
        self._here = (R._here, R.env_site_packages)
        R.environment = self._lookup[0]                                          # the lookup under test
        self.stand_in(self.envdir)

    def tearDown(self):
        R._here, R.env_site_packages = self._here
        super().tearDown()

    def environment(self, name, **kw):
        return os.path.join(fake_bpy_runtime(os.path.join(self.tmp, name), stamp=False, record=False, **kw), "venv")

    def stand_in(self, envdir, version=(3, 13), impl="cpython"):
        """the interpreter geofunc runs on is `envdir`'s (bpyrt._here, bpyrt.env_site_packages)"""
        R._here = lambda: (envdir, os.path.join(envdir, "bin", "python3"), impl, version, "linux", "x86_64")
        R.env_site_packages = lambda: [os.path.join(envdir, "lib", "python3.13", "site-packages")]
        R._PROBES.clear()

    def refused(self, *parts):
        with self.assertRaises(geofunc.BlenderVersionError) as cm:
            RT.select("bpy")
        for part in parts:
            self.assertIn(part, str(cm.exception))
        return str(cm.exception)

    def test_looked_for_after_setups_place(self):
        self.assertEqual(R.locate(), (self.envdir, "environment"))
        fake_bpy_runtime(R.default_dir())
        self.assertEqual(R.locate(), (R.default_dir(), "default"))                  # setup's place first
        os.environ["GEOFUNC_BPY_HOME"] = self.home
        self.assertEqual(R.locate(), (self.home, "$GEOFUNC_BPY_HOME"))
        self.assertEqual(R.locate(self.home), (self.home, "argument"))

    def test_accepted(self):
        rt = RT.select("bpy")
        exe = os.path.join(self.envdir, "bin", "python3")
        self.assertEqual((rt.kind, rt.source, rt.home, rt.exe, rt.profile),
                         ("bpy", "environment", self.envdir, exe, "gf-1-bpy52"))
        self.assertEqual(rt.command()[:3], [exe, "-s", "-B"])
        self.assertEqual(rt.info["dists"], {"bpy": "5.2.6", "numpy": "2.5.5", "tbb": "2023.2.0"})
        st = rt.stamp()
        self.assertEqual((st["bpy_install"], st["bpy_home"], st["bpy_lock_sha256"]), ("environment", self.envdir, None))
        self.assertEqual(RT.select("bpy", bpy_home=self.home).stamp()["bpy_install"], "setup")
        self.assertEqual(rt.read_dirs()[0], os.path.realpath(self.envdir))         # the environment, read only

    def test_another_numpy_is_refused(self):
        """another package moved numpy after the extra was installed"""
        self.stand_in(self.environment("moved", dists={"bpy": "5.2.6", "numpy": "2.4.6", "tbb": "2023.2.0"}))
        msg = self.refused("numpy 2.4.6, not 2.5.5", 'pip install "geofunc[bpy]"', "geofunc setup")
        self.assertNotIn("tbb", msg.split(";")[0])

    def test_what_the_lookup_reads(self):
        """the pins from the environment's own site-packages (their metadata); a distribution without metadata is
        skipped, not an error"""
        site = os.path.join(self.envdir, "lib", "python3.13", "site-packages")
        os.makedirs(os.path.join(site, "broken-1.0.dist-info"))
        self.assertEqual(R.env_dists(), {"bpy": "5.2.6", "numpy": "2.5.5", "tbb": "2023.2.0"})
        R.env_site_packages = self._here[1]                  # the real one: only directories inside the prefix
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        import site as S
        old = S.getsitepackages
        S.getsitepackages = lambda: [site, outside]
        try:
            self.assertEqual(R.env_site_packages(), [site])
        finally:
            S.getsitepackages = old

    def test_never_another_bpy_or_tbb(self):
        self.stand_in(self.environment("old", dists={"bpy": "5.0.1", "numpy": "2.5.5"}))
        self.refused("bpy 5.0.1, not 5.2.6", "no tbb (the runtime needs tbb 2023.2.0)")

    def test_the_probe_decides_too(self):
        """the metadata are the pins, but the interpreter reports another numpy or no TBB proxy"""
        self.stand_in(self.environment("probe", fields={"numpy": "2.4.6"}))
        self.refused("numpy 2.4.6, not 2.5.5", "geofunc setup")
        self.stand_in(self.environment("libc", fields={"malloc": "libc"}))
        self.refused("the allocator 'libc'")

    def test_cpython_313_only(self):
        self.stand_in(self.envdir, version=(3, 12))
        self.refused("cpython 3.12, not CPython 3.13")
        self.stand_in(self.envdir, impl="pypy")
        self.refused("pypy 3.13, not CPython 3.13")

    def test_no_runtime_anywhere(self):
        """no bpy in the environment and none in setup's place: both ways named; on another Python, why the extra
        installed nothing; a bpy of the user site is named and not used"""
        self.stand_in(self.environment("none", dists={"numpy": "2.5.5"}))
        with self.assertRaises(geofunc.BlenderNotFound) as cm:
            R.locate()
        msg = str(cm.exception)
        self.assertIn("geofunc setup", msg)
        self.assertIn('pip install "geofunc[bpy]" installs it beside geofunc', msg)
        self.assertNotIn("installs nothing", msg)
        R._here = lambda: (self.envdir, "/nowhere", "cpython", (3, 11), "linux", "x86_64")
        R.user_site_bpy = lambda: os.path.join(self.tmp, "usersite")
        with self.assertRaises(geofunc.BlenderNotFound) as cm:
            R.locate()
        msg = str(cm.exception)
        self.assertIn("this is cpython 3.11 on linux x86_64, where the extra installs nothing", msg)
        self.assertIn("the bpy of the user site " + os.path.join(self.tmp, "usersite") + " is not used", msg)

    def test_doctor(self):
        rep = geofunc.doctor(runtime="bpy")
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((rep["smoke"]["ok"], rep["smoke"]["gf_profile"]), (True, "gf-1-bpy52"))   # its test program
        bl = rep["blender"]
        self.assertEqual((bl["install"], bl["source"], bl["home"], bl["setup"]),
                         ("environment", "environment", self.envdir, None))
        self.assertNotIn("lock_differences", bl)
        from geofunc._doctor import render
        self.assertIn('installed        in the environment geofunc runs in (pip install "geofunc[bpy]"): bpy 5.2.6, '
                      "numpy 2.5.5, tbb 2023.2.0", render(rep))
        self.stand_in(self.environment("moved", dists={"bpy": "5.2.6", "numpy": "2.4.6", "tbb": "2023.2.0"}))
        rep = geofunc.doctor(runtime="bpy", run=False)
        self.assertFalse(rep["ok"])
        self.assertIn("numpy 2.4.6, not 2.5.5", " ".join(rep["problems"]))

    def test_run(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rec = geofunc.run("x = 1\n", os.path.join(self.tmp, "a.glb"), seed=1, runtime="bpy", sandbox=LANDLOCK)
        self.assertTrue(rec["ok"], rec)
        self.assertEqual(rec["gf_profile"], "gf-1-bpy52")
        res = self.many([{"id": "e1", "text": "x = 1\n"}], runtime="bpy")
        self.assertTrue(res["e1"]["ok"], res["e1"])
        st = self.stamp()
        self.assertEqual((st["runtime"], st["profile"], st["bpy_install"], st["bpy_home"]),
                         ("bpy", "gf-1-bpy52", "environment", self.envdir))


class Extra(unittest.TestCase):
    """the extra bpy (pip install "geofunc[bpy]"): the lock's bpy, numpy and tbb, each on CPython 3.13 on Linux x86-64
    only -- in pyproject.toml beside the tests, and in the installed distribution's metadata"""

    MARKER = "python_version == '3.13' and sys_platform == 'linux' and platform_machine == 'x86_64'"
    DIST = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def pins(self):
        return [f"{r['name']}=={r['version']}" for r in R.LOCK if r["name"] in R.PINNED]

    def test_pyproject(self):
        path = os.path.join(self.DIST, "pyproject.toml")
        if not os.path.isfile(path):
            self.skipTest("no pyproject.toml beside the tests")
        import tomllib
        with open(path, "rb") as f:
            project = tomllib.load(f)["project"]
        self.assertEqual(project["dependencies"], [])
        self.assertEqual(project["optional-dependencies"], {"bpy": [f"{p}; {self.MARKER}" for p in self.pins()]})
        self.assertEqual(self.pins(), ["bpy==5.2.6", "numpy==2.5.5", "tbb==2023.2.0"])

    def test_installed_metadata(self):
        import importlib.metadata as md
        try:
            dist = md.distribution("geofunc")
        except md.PackageNotFoundError:
            self.skipTest("geofunc is not installed")
        if os.path.realpath(str(dist.locate_file("geofunc"))) != os.path.realpath(os.path.dirname(geofunc.__file__)):
            self.skipTest("the geofunc under test is not the installed distribution")
        self.assertEqual(dist.metadata.get_all("Provides-Extra"), ["bpy"])
        reqs = dist.requires or []
        self.assertEqual([r.split(";")[0].strip() for r in reqs], self.pins())
        for r in reqs:
            for part in ('python_version == "3.13"', 'sys_platform == "linux"', 'platform_machine == "x86_64"',
                         'extra == "bpy"'):
                self.assertIn(part, r)


if __name__ == "__main__":
    unittest.main()
