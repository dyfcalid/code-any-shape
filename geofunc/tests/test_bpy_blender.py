# SPDX-License-Identifier: Apache-2.0
"""The payload's bpy_blender.py -- the bpy runtime's entry, started like the Blender binary -- with stand-ins for
exec and the CPU affinity: Blender's options it reads, the refusal of any thread count but 1, the one exec that puts
TBB's allocator and PYTHONHASHSEED=0 in place (and never a second), and the CPU it binds the process to.  The file is
loaded as a module; nothing imports bpy."""
import importlib.util
import io
import os
import sys
import unittest
from contextlib import redirect_stderr

from geofunc import payload
from harness import TempDirCase


def load():
    spec = importlib.util.spec_from_file_location("geofunc_test_bpy_blender", os.path.join(payload.root(),
                                                                                           "bpy_blender.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Options(unittest.TestCase):
    def setUp(self):
        self.M = load()

    def parse(self, *argv):
        err = io.StringIO()
        with redirect_stderr(err):
            try:
                return self.M._parse(list(argv)), err.getvalue()
            except SystemExit as e:
                return e.code, err.getvalue()

    def test_the_launchers_command(self):
        (opt, head, tail), _ = self.parse("-b", "--factory-startup", "-t", "1", "--python", "run.py", "--", "--list",
                                          "w.json")
        self.assertEqual((opt["background"], opt["factory"], opt["threads"], opt["script"], opt["version"]),
                         (True, True, "1", "run.py", False))
        self.assertEqual(head, ["-b", "--factory-startup", "-t", "1", "--python", "run.py"])
        self.assertEqual(tail, ["--", "--list", "w.json"])
        (opt, _h, _t), _ = self.parse("-b", "--factory-startup", "--version")
        self.assertTrue(opt["version"])
        (opt, _h, _t), _ = self.parse("--background", "--factory-startup", "--threads=1", "-P", "s.py")
        self.assertEqual((opt["threads"], opt["script"]), ("1", "s.py"))

    def test_refusals(self):
        for argv, why in ((("-b", "--factory-startup", "-t", "2", "--python", "s.py"), "one thread only"),
                          (("-b", "--factory-startup", "--threads=0", "--python", "s.py"), "one thread only"),
                          (("--factory-startup", "--python", "s.py"), "usage"),               # no -b
                          (("-b", "--python", "s.py"), "usage"),                              # no --factory-startup
                          (("-b", "--factory-startup"), "usage"),                             # nothing to do
                          (("-b", "--factory-startup", "-noaudio", "--python", "s.py"), "not an option")):
            with self.subTest(argv=argv):
                code, err = self.parse(*argv)
                self.assertEqual(code, 2)
                self.assertIn(why, err)


class Exec(TempDirCase):
    """step 1: one exec with LD_PRELOAD (TBB's malloc proxy) and PYTHONHASHSEED=0, never a second"""

    def setUp(self):
        super().setUp()
        self.M = load()
        self.lib = os.path.join(self.tmp, "lib")
        os.makedirs(self.lib)
        for n in self.M.MALLOC:
            open(os.path.join(self.lib, n), "w").close()
        self.execs = []
        self._env = dict(os.environ)
        self._prefix = sys.prefix
        self._execv = os.execv
        os.execv = lambda exe, argv: self.execs.append((exe, list(argv), dict(os.environ)))
        for k in ("LD_PRELOAD", "PYTHONHASHSEED", self.M.REEXEC):
            os.environ.pop(k, None)

    def tearDown(self):
        os.execv = self._execv
        sys.prefix = self._prefix
        os.environ.clear()
        os.environ.update(self._env)
        super().tearDown()

    def test_malloc_libs(self):
        sys.prefix = self.tmp
        self.assertEqual(self.M.malloc_libs(), [os.path.join(self.lib, n) for n in self.M.MALLOC]
                         if sys.platform.startswith("linux") else [])
        sys.prefix = os.path.join(self.tmp, "none")
        self.assertEqual(self.M.malloc_libs(), [])

    def test_one_exec(self):
        sys.prefix = self.tmp
        self.M._fix()
        self.assertEqual(len(self.execs), 1)
        exe, argv, env = self.execs[0]
        self.assertEqual((exe, argv), (sys.executable, list(sys.orig_argv)))
        self.assertEqual(env["LD_PRELOAD"], " ".join(os.path.join(self.lib, n) for n in self.M.MALLOC))
        self.assertEqual((env["PYTHONHASHSEED"], env[self.M.REEXEC]), ("0", "1"))

    def test_in_place_no_exec(self):
        sys.prefix = self.tmp
        os.environ.update(LD_PRELOAD=" ".join(self.M.malloc_libs()), PYTHONHASHSEED="0")
        self.M._fix()
        self.assertEqual(self.execs, [])

    def test_never_a_second_exec(self):
        """after its exec the process still lacks them (a loader that drops LD_PRELOAD): a warning, no loop"""
        sys.prefix = self.tmp
        os.environ[self.M.REEXEC] = "1"
        err = io.StringIO()
        with redirect_stderr(err):
            self.M._fix()
        self.assertEqual(self.execs, [])
        self.assertIn("not the ones it set", err.getvalue())

    def test_without_the_proxy(self):
        """a runtime without TBB's proxy: PYTHONHASHSEED only, and a warning once it is in place"""
        sys.prefix = os.path.join(self.tmp, "none")
        self.M._fix()
        self.assertEqual(len(self.execs), 1)
        self.assertNotIn("LD_PRELOAD", self.execs[0][2])
        os.environ.update(PYTHONHASHSEED="0")
        err = io.StringIO()
        with redirect_stderr(err):
            self.M._fix()
        self.assertEqual(len(self.execs), 1)
        self.assertIn("no TBB malloc proxy", err.getvalue())


class OneCpu(unittest.TestCase):
    """step 2: the process is bound to one CPU before Blender starts -- $GEOFUNC_CPU when it is one of the allowed,
    else the CPU it runs on (else the first allowed)"""

    def setUp(self):
        self.M = load()
        if not hasattr(os, "sched_setaffinity"):
            self.skipTest("no CPU affinity on this platform")
        self.bound = []
        self.allowed = {2, 5, 7}
        self.M.os = _Os(self.allowed, self.bound)
        self._cpu = os.environ.pop(self.M.CPU, None)

    def tearDown(self):
        if self._cpu is not None:
            os.environ[self.M.CPU] = self._cpu

    def test_the_named_cpu(self):
        self.M.os.environ[self.M.CPU] = "5"
        self.assertEqual(self.M._one_cpu(), 5)
        self.assertEqual(self.bound, [{5}])

    def test_a_cpu_not_allowed_falls_back(self):
        self.M.os.environ[self.M.CPU] = "3"
        cpu = self.M._one_cpu()
        self.assertIn(cpu, self.allowed)
        self.assertEqual(self.bound, [{cpu}])

    def test_one_allowed(self):
        self.M.os = _Os({4}, self.bound)
        self.assertEqual(self.M._one_cpu(), 4)

    def test_no_name(self):
        cpu = self.M._one_cpu()
        self.assertIn(cpu, self.allowed)


class _Os:
    """os with a stand-in CPU affinity (the rest is os)"""

    def __init__(self, allowed, bound):
        self._allowed, self._bound, self.environ = set(allowed), bound, dict(os.environ)

    def sched_getaffinity(self, pid):
        return set(self._allowed)

    def sched_setaffinity(self, pid, cpus):
        self._bound.append(set(cpus))

    def __getattr__(self, name):
        return getattr(os, name)


if __name__ == "__main__":
    unittest.main()
