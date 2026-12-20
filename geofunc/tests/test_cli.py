# SPDX-License-Identifier: Apache-2.0
"""The command line and `doctor`, against a stand-in for Blender (no Blender needed)."""
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

import geofunc
from geofunc import cli
from geofunc.exec import blender as B
from geofunc.exec import sandbox as S
from harness import FakeEnv, TempDirCase, fake_blender

LANDLOCK = S.landlock_abi() > 0 and S.seccomp_supported() is None


def call(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = cli.main(list(argv))
        except SystemExit as e:                      # argparse
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


class Cli(TempDirCase, FakeEnv):
    def setUp(self):
        super().setUp()
        self.set_reads()
        self.addCleanup(self.unset_reads)
        self.bl = fake_blender(self.tmp)
        self.prog = os.path.join(self.tmp, "part_7.py")
        with open(self.prog, "w") as f:
            f.write("x = 1\n")
        self.flags = ["--blender", self.bl] + ([] if LANDLOCK else ["--no-sandbox"])
        B._PROBES.clear()

    def test_version(self):
        rc, out, _ = call("version")
        self.assertEqual(rc, 0)
        self.assertIn("geofunc 1.0.2", out)
        self.assertIn(geofunc.runtime_sha256()[:16], out)
        rc, out, _ = call("version", "--json")
        rec = json.loads(out)
        self.assertEqual((rc, rec["geofunc"], rec["language"], rec["profile"]), (0, "1.0.2", "gf4", "gf-1"))
        self.assertEqual(rec["runtime_sha256"], geofunc.runtime_sha256())
        self.assertEqual(rec["fingerprint"], geofunc.fingerprint())

    def test_run(self):
        out = os.path.join(self.tmp, "o", "part.glb")
        rc, text, err = call("run", self.prog, "-o", out, "--json", *self.flags)
        self.assertEqual(rc, 0, err)
        rec = json.loads(text)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["seed_literal"], geofunc.seed_for("part_7"))
        self.assertTrue(os.path.isfile(out))
        rc, text, _ = call("run", self.prog, "-o", out, "--seed", "5", "--json", *self.flags)
        self.assertEqual((rc, json.loads(text)["seed_literal"]), (0, 5))
        rc, text, _ = call("run", self.prog, "-o", out, "--seed-key", "k", *self.flags)
        self.assertEqual(rc, 0)
        self.assertIn("ok  8 vertices", text)

    def test_run_exit_codes(self):
        out = os.path.join(self.tmp, "part.glb")
        bad = os.path.join(self.tmp, "bad.py")
        with open(bad, "w") as f:
            f.write("# fake: raise\n")
        rc, text, err = call("run", bad, "-o", out, "--json", *self.flags)
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(text)["ok"])
        self.assertIn("ValueError: boom", err)
        self.assertFalse(os.path.exists(out))
        rc, _, err = call("run", os.path.join(self.tmp, "missing.py"), "-o", out, *self.flags)
        self.assertEqual(rc, 2)
        self.assertIn("FileNotFoundError", err)
        other = fake_blender(self.tmp, version="4.5.3 LTS", name="old")
        rc, _, err = call("run", self.prog, "-o", out, "--blender", other)
        self.assertEqual(rc, 2)
        self.assertIn("5.0.1", err)
        rc, _, _ = call("run", self.prog, "-o", out, "--seed", "1", "--seed-key", "k", *self.flags)
        self.assertEqual(rc, 2)                                                 # argparse: one or the other

    def test_run_options(self):
        """--permissive asks for the permissive namespace; a failed run prints its traceback"""
        env = os.path.join(self.tmp, "env.py")
        with open(env, "w") as f:
            f.write("# fake: env\n")
        out = os.path.join(self.tmp, "o.glb")
        rc, text, err = call("run", env, "-o", out, "--json", *self.flags)
        argv = json.loads(text)["argv"]
        self.assertEqual((rc, argv[argv.index("--namespace") + 1]), (0, "strict"))
        rc, text, err = call("run", env, "-o", out, "--json", "--permissive", *self.flags)
        argv = json.loads(text)["argv"]
        self.assertEqual((rc, argv[argv.index("--namespace") + 1]), (0, "permissive"))
        bad = os.path.join(self.tmp, "bad.py")
        with open(bad, "w") as f:
            f.write("# fake: raise\n")
        rc, _, err = call("run", bad, "-o", out, *self.flags)
        self.assertEqual(rc, 1)
        self.assertIn("Traceback (most recent call last)", err)

    def test_the_1_0_curve_add_on_options_are_ignored(self):
        """geofunc 1.0.1's --extra-objects DIR / --no-extra-objects (the optional curve add-on) still parse, together
        too, and change nothing: no option reaches the worker"""
        env = os.path.join(self.tmp, "env.py")
        with open(env, "w") as f:
            f.write("# fake: env\n")
        out = os.path.join(self.tmp, "o.glb")
        for extra in (["--extra-objects", os.path.join(self.tmp, "nowhere")], ["--no-extra-objects"],
                      ["--extra-objects", self.tmp, "--no-extra-objects"]):
            with self.subTest(options=extra):
                rc, text, err = call("run", env, "-o", out, "--json", *extra, *self.flags)
                self.assertEqual(rc, 0, err)
                self.assertNotIn("--extra-objects", json.loads(text)["argv"])
        rc, text, err = call("doctor", "--blender", self.bl, "--extra-objects", self.tmp, "--no-run", "--json")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("extra_objects", json.loads(text))

    def test_python_dash_m(self):
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(geofunc.__file__))))
        p = subprocess.run([sys.executable, "-m", "geofunc", "version"], capture_output=True, text=True, env=env,
                           cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("geofunc 1.0.2", p.stdout)
        p = subprocess.run(f"{sys.executable} -m geofunc words | head -3", shell=True, capture_output=True,
                           text=True, env=env, cwd=self.tmp)
        self.assertEqual(p.stderr, "")                                           # a closed pipe is no error
        self.assertEqual(len(p.stdout.splitlines()), 3)


class Doctor(TempDirCase, FakeEnv):
    def setUp(self):
        super().setUp()
        self.set_reads()
        self.addCleanup(self.unset_reads)
        B._PROBES.clear()

    def test_report(self):
        bl = fake_blender(self.tmp)
        rep = geofunc.doctor(blender=bl)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertTrue(rep["payload"]["ok"])
        self.assertEqual(rep["payload"]["runtime_sha256"], geofunc.runtime_sha256())
        self.assertEqual(rep["fonts"]["faces"], 20)
        self.assertNotIn("extra_objects", rep)                                   # no curve add-on since 1.0.2
        rep2 = geofunc.doctor(blender=bl, run=False, extra_objects=os.path.join(self.tmp, "nowhere"))
        self.assertTrue(rep2["ok"], rep2["problems"])                            # 1.0.1's argument: accepted, ignored
        self.assertNotIn("extra_objects", rep2)
        self.assertEqual(rep["payload"]["changes_ok"], True)
        self.assertEqual(rep["sandbox"]["landlock_abi"], S.landlock_abi())
        self.assertEqual(rep["blender"]["version_line"], "Blender 5.0.1")
        self.assertEqual(rep["blender"]["source"], "argument")
        self.assertTrue(rep["smoke"]["ok"])
        self.assertEqual(rep["geofunc"]["version"], geofunc.__version__)
        if LANDLOCK:
            self.assertEqual(rep["sandbox"]["selftest"], "PASS")
            self.assertEqual(rep["sandbox"]["seccomp"]["policy"], S.seccomp_module().DEFAULT_POLICY)
        json.dumps(rep, default=str)

    def test_without_the_test_program(self):
        rep = geofunc.doctor(blender=fake_blender(self.tmp), run=False)
        self.assertTrue(rep["ok"])
        self.assertNotIn("smoke", rep)

    def test_problems(self):
        rep = geofunc.doctor(blender=fake_blender(self.tmp, version="4.2.0"))
        self.assertFalse(rep["ok"])
        self.assertTrue(any("5.0.1" in p for p in rep["problems"]))
        self.assertIsNone(rep["smoke"]["ok"])
        rep = geofunc.doctor(blender=os.path.join(self.tmp, "nowhere"))
        self.assertFalse(rep["ok"])
        rep = geofunc.doctor(blender=fake_blender(self.tmp, mode="dead", name="dead"))
        self.assertFalse(rep["ok"])                                              # starts, but runs no program
        self.assertTrue(any("test program" in p for p in rep["problems"]))

    def test_command(self):
        rc, out, _ = call("doctor", "--blender", fake_blender(self.tmp))
        self.assertEqual(rc, 0, out)
        self.assertIn("OK: programs can run here", out)
        self.assertIn("runtime sha256   " + geofunc.runtime_sha256(), out)
        rc, out, _ = call("doctor", "--blender", fake_blender(self.tmp, version="5.2.4", name="new"), "--json")
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(out)["ok"])
        rc, out, _ = call("doctor", "--blender", os.path.join(self.tmp, "nowhere"), "--no-run")
        self.assertEqual(rc, 1)
        self.assertIn("NOT OK", out)


if __name__ == "__main__":
    unittest.main()
