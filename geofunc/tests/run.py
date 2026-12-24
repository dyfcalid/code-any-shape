# SPDX-License-Identifier: Apache-2.0
"""Run the suite under the Python that runs this file.

    python tests/run.py [-k PATTERN] [--src | --installed]

unittest: the suite needs nothing beyond the standard library.  The tests that execute programs
run on one runtime: by default a Blender 5.0.1 binary, named by the environment variable GEOFUNC_BLENDER
(profile gf-1); with GEOFUNC_RUNTIME=bpy the bpy runtime of `geofunc setup` (GEOFUNC_BPY_HOME, else its
default place) or, without one, of geofunc[bpy] in the environment the suite runs in (profile gf-1-bpy52).  Without
one they are skipped, with a message.

Which geofunc is tested: the installed one when there is one, else the source tree beside the
tests (../src).  ``--src`` / ``--installed`` force one; the first line printed says which.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")


def select(mode):
    """put the geofunc under test first on sys.path (or nowhere: the installed one)"""
    sys.path.insert(0, HERE)
    if mode == "auto":
        try:
            import geofunc
            installed = getattr(geofunc, "__file__", None) is not None      # not a bare directory of that name
        except ImportError:
            installed = False
        for name in [m for m in sys.modules if m == "geofunc" or m.startswith("geofunc.")]:
            del sys.modules[name]
        mode = "installed" if installed else "src"
    if mode == "src":
        sys.path.insert(1, SRC)
    import geofunc
    where = os.path.dirname(os.path.abspath(geofunc.__file__))
    if mode == "installed" and os.path.realpath(where).startswith(os.path.realpath(SRC) + os.sep):
        raise SystemExit(f"--installed: geofunc resolves to the source tree ({where})")
    print(f"testing geofunc {geofunc.__version__} ({mode}) at {where}", flush=True)
    print(f"python {sys.version.split()[0]}; GEOFUNC_RUNTIME = {os.environ.get('GEOFUNC_RUNTIME') or '(unset: binary)'}; "
          f"GEOFUNC_BLENDER = {os.environ.get('GEOFUNC_BLENDER') or '(unset)'}; "
          f"GEOFUNC_BPY_HOME = {os.environ.get('GEOFUNC_BPY_HOME') or '(unset)'}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = "src" if "--src" in argv else "installed" if "--installed" in argv else "auto"
    select(mode)
    loader = unittest.TestLoader()
    if "-k" in argv:
        loader.testNamePatterns = [f"*{argv[argv.index('-k') + 1]}*"]
    suite = loader.discover(HERE, pattern="test_*.py", top_level_dir=HERE)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(0 if result.wasSuccessful() else 1)
