# SPDX-License-Identifier: Apache-2.0
"""``geofunc setup`` (exec/bpyenv.py) and its lock (exec/bpylock.py) with stand-ins: no network, no bpy.  The download,
the archive, the venv and pip are replaced by functions that make what they would make (harness.fake_bpy_runtime's
layout), so that the steps around them can be checked: the stamp first and the record last, an interrupted setup
redone, a foreign directory never touched, --force, --python validated, the hash-locked pip command in an environment
without the caller's pip settings, a download with another SHA-256 refused."""
import hashlib
import io
import json
import os
import shutil
import sys
import unittest

from geofunc.exec import bpyenv as E
from geofunc.exec import bpylock as K
from geofunc.exec import bpyrt as R
from harness import TempDirCase, fake_blender, fake_bpy_runtime


class Lock(unittest.TestCase):
    def test_form(self):
        names = [r["name"] for r in K.LOCK]
        self.assertEqual(len(names), len(set(names)))
        for r in K.LOCK:
            self.assertRegex(r["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(r["file"].endswith(".whl"), r["file"])
            dist, version = r["file"].split("-")[:2]                # PEP 427: {distribution}-{version}-...
            self.assertEqual((dist.lower(), version), (r["name"].lower().replace("-", "_"), r["version"]), r["file"])
        want = {r["name"]: r["version"] for r in K.LOCK}
        self.assertEqual((want["bpy"], want["numpy"], want["tbb"]), (R.REQUIRED_TEXT, R.NUMPY, R.TBB))
        self.assertEqual(K.LOCK_SHA256, hashlib.sha256(K.requirements_text().encode()).hexdigest())
        for line in K.requirements_text().splitlines():
            self.assertRegex(line, r"^[a-z0-9-]+==[0-9.]+ --hash=sha256:[0-9a-f]{64}$")

    def test_pip_options(self):
        """exactly the lock's wheels: hashes required, wheels only, no dependency resolution, pip isolated, PyPI"""
        for opt in ("--require-hashes", "--no-deps", "--isolated", "--no-cache-dir"):
            self.assertIn(opt, E.PIP_INSTALL)
        self.assertEqual(E.PIP_INSTALL[E.PIP_INSTALL.index("--only-binary") + 1], ":all:")
        self.assertEqual(E.PIP_INSTALL[E.PIP_INSTALL.index("--index-url") + 1], "https://pypi.org/simple")


class Env(unittest.TestCase):
    def test_pip_settings_do_not_reach_setup(self):
        old = dict(os.environ)
        try:
            os.environ.update(PIP_EXTRA_INDEX_URL="https://elsewhere.invalid/simple", PIP_NO_BINARY=":all:",
                              PIP_CONFIG_FILE="/some/pip.conf", PYTHONPATH="/x", VIRTUAL_ENV="/v")
            env = E._env()
            self.assertEqual([k for k in env if k.startswith("PIP_")], ["PIP_CONFIG_FILE"])
            self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("VIRTUAL_ENV", env)
            self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        finally:
            os.environ.clear()
            os.environ.update(old)


class Setup(TempDirCase):
    """setup() with the download, the archive, the venv and pip replaced (no network)"""

    def setUp(self):
        super().setUp()
        self.calls = []
        self._saved = (E._download, E._extract, E._run, E._python_info)
        R._PROBES.clear()
        test = self

        def download(url, dest, sha256, log):
            test.calls.append(("download", url, sha256))
            open(dest, "wb").close()

        def extract(archive, dest):
            test.calls.append(("extract", os.path.basename(archive)))
            os.makedirs(os.path.join(dest, "python", "bin"), exist_ok=True)

        def run(cmd, what, log, timeout=3600):
            cmd = [str(c) for c in cmd]
            test.calls.append(("run", cmd, E._env()))
            if cmd[1:4] == ["-I", "-m", "venv"]:
                fake_bpy_runtime(os.path.dirname(cmd[4]), stamp=False, record=False, dists={})
                shutil.rmtree(os.path.join(os.path.dirname(cmd[4]), "venv", "lib"))
            elif cmd[1:5] == ["-I", "-m", "pip", "install"]:
                root = os.path.dirname(os.path.dirname(os.path.dirname(cmd[0])))
                site = os.path.join(root, "venv", "lib", "python3.13", "site-packages")
                os.makedirs(os.path.join(site, "bpy"), exist_ok=True)
                for r in K.LOCK:
                    os.makedirs(os.path.join(site, f"{r['name'].replace('-', '_')}-{r['version']}.dist-info"))
                os.makedirs(os.path.join(site, "pip-26.3.1.dist-info"))
            return ""
        E._download, E._extract, E._run = download, extract, run

    def tearDown(self):
        E._download, E._extract, E._run, E._python_info = self._saved
        R._PROBES.clear()
        super().tearDown()

    def setup_(self, target, **kw):
        return E.setup(target, log=None, **kw)

    def test_a_link_to_an_empty_directory(self):
        """--dir naming a symbolic link to an empty directory installs the runtime where it points"""
        real = os.path.join(self.tmp, "real")
        os.makedirs(real)
        link = os.path.join(self.tmp, "link")
        os.symlink(real, link)
        self.setup_(link)
        self.assertTrue(os.path.islink(link))
        self.assertTrue(os.path.isfile(os.path.join(real, R.STAMP)))
        R.check(link)                                                      # accepted by the name the user gave

    def test_a_setup(self):
        target = os.path.join(self.tmp, "rt")
        rec = self.setup_(target)
        self.assertEqual((rec["format"], rec["lock_sha256"], rec["profile"]), (R.FORMAT, K.LOCK_SHA256, "gf-1-bpy52"))
        self.assertEqual([w["sha256"] for w in rec["wheels"]], [r["sha256"] for r in K.LOCK])
        self.assertTrue(os.path.isfile(os.path.join(target, R.STAMP)))
        with open(os.path.join(target, R.MARKER)) as f:
            self.assertEqual(json.load(f)["lock_sha256"], K.LOCK_SHA256)
        with open(os.path.join(target, E.LOCK_FILE)) as f:
            self.assertEqual(f.read(), K.requirements_text())
        kinds = [c[0] for c in self.calls]
        self.assertEqual(kinds[:2], ["download", "extract"])
        self.assertEqual(self.calls[0][2], E.PBS[("linux", "x86_64")][1])                 # the pinned archive's hash
        pip = next(c for c in self.calls if c[0] == "run" and c[1][1:5] == ["-I", "-m", "pip", "install"])
        self.assertEqual(pip[1][5:5 + len(E.PIP_INSTALL) - 1], list(E.PIP_INSTALL[1:]))
        self.assertEqual(pip[1][-2:], ["-r", os.path.join(target, E.LOCK_FILE)])
        self.assertEqual(pip[2]["PIP_CONFIG_FILE"], os.devnull)
        self.assertTrue(E.status(target)["complete"])
        R.check(target)                                                    # what every run checks

    def test_kept_unless_forced(self):
        target = os.path.join(self.tmp, "rt")
        self.setup_(target)
        n = len(self.calls)
        self.setup_(target)
        self.assertEqual(len(self.calls), n)                                # complete: nothing done
        self.setup_(target, force=True)
        self.assertGreater(len(self.calls), n)

    def test_an_interrupted_setup_is_redone(self):
        target = os.path.join(self.tmp, "rt")
        fake_bpy_runtime(target, record=False)                             # the stamp, no record
        with open(os.path.join(target, "leftover"), "w") as f:
            f.write("x")
        self.setup_(target)
        self.assertFalse(os.path.exists(os.path.join(target, "leftover")))
        self.assertTrue(E.status(target)["complete"])

    def test_another_lock_is_redone(self):
        target = os.path.join(self.tmp, "rt")
        fake_bpy_runtime(target, lock="0" * 64)
        self.assertFalse(E.status(target)["complete"])
        self.assertIn("lock", E.status(target)["problem"])
        self.setup_(target)
        self.assertTrue(E.status(target)["complete"])

    def test_a_foreign_directory_is_never_touched(self):
        target = os.path.join(self.tmp, "mine")
        os.makedirs(target)
        with open(os.path.join(target, "notes.txt"), "w") as f:
            f.write("keep")
        with self.assertRaises(E.SetupError):
            self.setup_(target)
        self.assertEqual(os.listdir(target), ["notes.txt"])

    def test_python_option(self):
        """--python must be a CPython 3.13 whose installation is not the home directory or above it"""
        target = os.path.join(self.tmp, "rt")
        E._python_info = lambda exe: ((3, 12), "CPython", "3.12.9", os.path.join(self.tmp, "py"))
        with self.assertRaises(E.SetupError) as cm:
            self.setup_(target, python=sys.executable)
        self.assertIn("3.12.9", str(cm.exception))
        E._python_info = lambda exe: ((3, 13), "CPython", "3.13.5", os.path.expanduser("~"))
        with self.assertRaises(E.SetupError) as cm:
            self.setup_(target, python=sys.executable)
        self.assertIn("home directory", str(cm.exception))
        self.assertFalse(os.path.exists(target))                           # refused before anything is made
        E._python_info = lambda exe: ((3, 13), "CPython", "3.13.5", os.path.join(self.tmp, "py"))
        rec = self.setup_(target, python=sys.executable)
        self.assertEqual(rec["python_from"], os.path.realpath(sys.executable))
        self.assertNotIn("download", [c[0] for c in self.calls])

    def test_a_new_environment_that_is_not_the_lock_is_refused(self):
        target = os.path.join(self.tmp, "rt")
        run = E._run

        def run_extra(cmd, what, log, timeout=3600):
            out = run(cmd, what, log, timeout)
            if [str(c) for c in cmd][1:5] == ["-I", "-m", "pip", "install"]:
                site = os.path.join(target, "venv", "lib", "python3.13", "site-packages")
                os.makedirs(os.path.join(site, "requests_toolbelt-1.0.0.dist-info"))
            return out
        E._run = run_extra
        with self.assertRaises(E.SetupError) as cm:
            self.setup_(target)
        self.assertIn("requests-toolbelt", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(target, R.MARKER)))     # no record: an interrupted setup


class Download(TempDirCase):
    def test_another_sha256_is_refused(self):
        import urllib.request
        saved = urllib.request.urlopen

        class Answer(io.BytesIO):
            headers = {"Content-Length": "5"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        urllib.request.urlopen = lambda url, timeout=60: Answer(b"hello")
        try:
            dest = os.path.join(self.tmp, "a.tar.gz")
            with self.assertRaises(E.SetupError) as cm:
                E._download("https://example.invalid/a.tar.gz", dest, "0" * 64, None)
            self.assertIn("expected", str(cm.exception))
            E._download("https://example.invalid/a.tar.gz", dest, hashlib.sha256(b"hello").hexdigest(), None)
        finally:
            urllib.request.urlopen = saved


if __name__ == "__main__":
    unittest.main()
