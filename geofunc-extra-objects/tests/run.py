# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests of geofunc-extra-objects (standard library only).

    python tests/run.py [--src | --installed]

The installed distribution when there is one, else the source tree (../src); the first line says which.
"""
import ast
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
ADDON_TREE_SHA256 = "274e3a3ced398d31b3f4fce4f8d61670af8af1609520adb60fa35a174fdbfab7"   # the verified add-on tree
ADDON_FILES = ("__init__.py", "add_curve_aceous_galore.py", "add_curve_braid.py", "add_curve_celtic_links.py",
               "add_curve_curly.py", "add_curve_simple.py", "add_curve_spirals.py", "add_curve_spirofit_bouncespline.py",
               "add_curve_torus_knots.py", "add_surface_plane_cone.py", "beveltaper_curve.py")


class ExtraObjects(unittest.TestCase):
    def test_the_add_on_is_the_validated_one(self):
        import geofunc_extra_objects as X
        v = X.verify()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["tree_sha256"], ADDON_TREE_SHA256)
        self.assertEqual(sorted(X.files()), sorted(ADDON_FILES))
        self.assertEqual(X.manifest()["tree_sha256"], ADDON_TREE_SHA256)
        self.assertTrue(os.path.isfile(os.path.join(X.root(), X.ADDON, "__init__.py")))

    def test_bl_info_and_licences(self):
        import geofunc_extra_objects as X
        src = open(os.path.join(X.addon_dir(), "__init__.py"), encoding="utf-8").read()
        info = ast.literal_eval(next(n.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
                                     and getattr(n.targets[0], "id", None) == "bl_info"))
        self.assertEqual(info["version"], X.ADDON_VERSION)
        for name in ADDON_FILES:
            head = open(os.path.join(X.addon_dir(), name), encoding="utf-8").read(400)
            want = "MIT" if name == "add_curve_celtic_links.py" else "GPL-2.0-or-later"
            self.assertIn(f"SPDX-License-Identifier: {want}", head, name)

    def test_a_changed_file_is_caught(self):
        import shutil
        import tempfile
        import geofunc_extra_objects as X
        with tempfile.TemporaryDirectory() as d:
            copy = os.path.join(d, X.ADDON)
            shutil.copytree(X.addon_dir(), copy, ignore=shutil.ignore_patterns("__pycache__"))
            for dd, _dirs, names in os.walk(copy):      # copytree keeps the modes (a read-only tree or install)
                os.chmod(dd, 0o755)
                for n in names:
                    os.chmod(os.path.join(dd, n), 0o644)
            self.assertTrue(X.verify(copy)["ok"])
            with open(os.path.join(copy, "add_curve_simple.py"), "a") as f:
                f.write("\n# changed\n")
            v = X.verify(copy)
            self.assertFalse(v["ok"])
            self.assertEqual(v["bad"], ["add_curve_simple.py"])

    def test_importing_the_locator_imports_no_bpy(self):
        import geofunc_extra_objects as X
        code = ("import sys, json, geofunc_extra_objects as X\n"
                "X.verify()\n"
                "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in ('bpy', 'add_curve_extra_objects'))))\n")
        env = dict(os.environ, PYTHONPATH=os.path.dirname(X.root()))
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=os.sep)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [])


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--src" in argv:
        sys.path.insert(0, SRC)
    elif "--installed" not in argv:
        try:
            import geofunc_extra_objects  # noqa: F401
        except ImportError:
            sys.path.insert(0, SRC)
    import geofunc_extra_objects as _X
    print(f"testing geofunc-extra-objects {_X.__version__} at {_X.root()}", flush=True)
    suite = unittest.TestLoader().loadTestsFromTestCase(ExtraObjects)
    sys.exit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
