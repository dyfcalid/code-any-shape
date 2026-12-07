# SPDX-License-Identifier: Apache-2.0
"""The package itself: versions, the runtime payload, its manifest and change log, what an import touches, and
the static facts of the runtime since (no import hook, no GPL file, no user path, the registry's tables)."""
import ast
import json
import os
import re
import subprocess
import sys
import unittest

import geofunc
from geofunc import payload

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
DIST = os.path.dirname(SCRIPTS)
# a fixed path of a user or of a cluster: a home / scratch / mount directory (Linux, macOS) or a file URL
USER_PATH_RX = re.compile(r"/(?:home|scratch|mnt|Users)/|file:/{2}")


def user_path_problems(texts):
    """[(name, what)] for every text that holds a fixed user or cluster path (USER_PATH_RX), this machine's home
    directory or the running user's name as a path component (both derived here, never written into a test)"""
    home = os.path.expanduser("~").rstrip(os.sep)
    try:
        import getpass
        user = getpass.getuser()
    except Exception:  # noqa: BLE001  (no user name: that check is skipped)
        user = ""
    needles = [n for n in (home + os.sep if len(home) > 1 else "", os.sep + user + os.sep if len(user) >= 3 else "")
               if n]
    out = []
    for name, text in sorted(texts.items()):
        m = USER_PATH_RX.search(text)
        if m:
            out.append((name, m.group(0)))
        out += [(name, "this machine's home directory or user name") for n in needles if n in text]
    return out


def source_texts(dirs=("tests", "docs"),
                 top=("README.md", "CHANGELOG.md", "NOTICE", "pyproject.toml", "MANIFEST.in", "setup.cfg")):
    """{relpath: text} of the source distribution's own files beside the package: every text file below `dirs` and
    the top-level files `top` (binary files and bytecode caches skipped); {} for a directory that is not there"""
    out = {}
    paths = [os.path.join(DIST, t) for t in top if os.path.isfile(os.path.join(DIST, t))]
    for top_dir in dirs:
        for d, sub, names in os.walk(os.path.join(DIST, top_dir)):
            sub[:] = [x for x in sub if x != "__pycache__"]
            paths += [os.path.join(d, n) for n in names if not n.endswith((".pyc", ".pyo"))]
    for p in sorted(paths):
        with open(p, "rb") as f:
            b = f.read()
        if b"\0" not in b[:8192]:
            out[os.path.relpath(p, DIST).replace(os.sep, "/")] = b.decode("utf-8", "replace")
    return out


def writable_copy(src, dst):
    """a copy of the payload that a test may change: copytree keeps the source's modes (a read-only tree
    or install)"""
    import shutil
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for d, _dirs, names in os.walk(dst):
        os.chmod(d, 0o755)
        for n in names:
            os.chmod(os.path.join(d, n), 0o644)


def payload_sources():
    """{relpath: text} of every Python file of the payload"""
    out = {}
    root = payload.root()
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for n in names:
            if n.endswith(".py"):
                with open(os.path.join(d, n), encoding="utf-8") as f:
                    out[os.path.relpath(os.path.join(d, n), root)] = f.read()
    return out


class Versions(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(geofunc.__version__, "1.0.1")
        self.assertEqual(geofunc.LANGUAGE, "gf4")
        self.assertEqual(geofunc.PROFILE, "gf-1")
        self.assertEqual(geofunc.REGISTRY_VERSION, "1.0")

    def test_registry_version_three_ways(self):
        """the constant read from the registry's source = the manifest's = the loaded registry's"""
        man = payload.manifest()
        self.assertEqual(geofunc.REGISTRY_VERSION, man["registry_version"])
        self.assertEqual(geofunc.REGISTRY_VERSION, payload.load_registry().REGISTRY_VERSION)
        self.assertEqual(man["profile"], geofunc.PROFILE)

    def test_public_names(self):
        for name in geofunc.__all__:
            self.assertTrue(hasattr(geofunc, name), name)
        for name in ("run", "run_many", "find_blender", "doctor", "words", "seed_for"):
            self.assertTrue(callable(getattr(geofunc, name)), name)

    def test_session_is_not_there_yet(self):
        with self.assertRaises(NotImplementedError) as cm:
            geofunc.session()
        self.assertIn("geofunc.run()", str(cm.exception))
        self.assertNotIn("geofunc[bpy]", str(cm.exception))          # no extra names a backend that is not there


class Payload(unittest.TestCase):
    def test_runtime_hash_is_the_manifests(self):
        man = payload.manifest()
        self.assertEqual(geofunc.runtime_sha256(), man["runtime_sha256"])
        self.assertEqual(payload.list_hash(payload.root(), man["runtime_files"]), man["runtime_sha256"])
        self.assertEqual(payload.BASE_RUNTIME_SHA256, man["runtime_sha256"])

    def test_every_file_verifies(self):
        v = payload.verify()
        self.assertTrue(v["ok"], {k: v[k] for k in ("bad", "missing", "extra", "changes_ok") if v.get(k) is not None})
        man = payload.manifest()
        self.assertEqual((v["files"], v["runtime_files"]), (len(man["files"]), len(man["runtime_files"])))
        self.assertEqual(v["format"], "geofunc-payload-1")
        self.assertTrue(v["package_sha256_ok"] and v["runtime_sha256_ok"] and v["changes_ok"])
        self.assertEqual(payload.require()["runtime_sha256"], man["runtime_sha256"])
        self.assertIn("CHANGES.json", man["files"])
        self.assertIn("geofunc_rt/modpin.py", man["runtime_files"])
        for rel in ("geofunc_run.py", "fonts/store.json", "geofunc_rt/registry_data/words_v1.literal"):
            self.assertIn(rel, man["runtime_files"])
        self.assertEqual(man["excluded_modules"], {})

    def test_the_registry(self):
        """load_registry() executes registry.py (its generated block registry_data/words_v1.literal beside it): the
        language's one profile; no host half ships"""
        R = payload.load_registry()
        self.assertEqual(R.REGISTRY_LAYOUT, 2)
        self.assertEqual(sorted(R.PROFILES), ["gf-1"])
        self.assertEqual(R.DEFAULT_PROFILE, "gf-1")
        for name in ("to_json", "admitted", "word_kind"):
            self.assertFalse(hasattr(R, name), name)

    def test_the_change_log(self):
        """CHANGES.json: one baseline -- this release and its runtime hash -- and no change since"""
        ch = payload.changes()
        self.assertEqual(ch["format"], "geofunc-runtime-changes-1")
        self.assertEqual((ch["base"]["version"], ch["base"]["runtime_sha256"]),
                         (payload.BASE_VERSION, payload.BASE_RUNTIME_SHA256))
        self.assertEqual(ch["base"]["version"], geofunc.__version__)
        self.assertEqual(ch["result"]["runtime_sha256"], geofunc.runtime_sha256())
        self.assertEqual(ch["result"]["geofunc"], geofunc.__version__)
        self.assertEqual(ch["changes"], [])

    def test_a_changed_file_is_caught(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            copy = os.path.join(d, "rt")
            writable_copy(payload.root(), copy)
            self.assertTrue(payload.verify(copy)["ok"])
            p = os.path.join(copy, payload.RUNTIME_PKG, "units.py")
            os.chmod(p, 0o644)
            with open(p, "a") as f:
                f.write("\n# changed\n")
            v = payload.verify(copy)
            self.assertFalse(v["ok"])
            self.assertEqual(v["bad"], ["geofunc_rt/units.py"])
            self.assertFalse(v["runtime_sha256_ok"])
            with self.assertRaises(geofunc.PayloadError):
                payload.require(copy)
            with open(os.path.join(copy, "extra.py"), "w") as f:
                f.write("x = 1\n")
            self.assertEqual(payload.verify(copy)["extra"], ["extra.py"])
            # bytecode caches are counted, never compared
            os.makedirs(os.path.join(copy, "tools", "__pycache__"))
            with open(os.path.join(copy, "tools", "__pycache__", "exec_worker.cpython-311.pyc"), "wb") as f:
                f.write(b"\0")
            v = payload.verify(copy)
            self.assertEqual((v["bytecode"], v["extra"]), (1, ["extra.py"]))
            self.assertFalse(payload.verify(os.path.join(d, "nothing"))["present"])

    def test_a_change_log_that_disagrees_is_caught(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            copy = os.path.join(d, "rt")
            writable_copy(payload.root(), copy)
            ch = payload.changes(copy)
            ch["base"]["runtime_sha256"] = "0" * 64
            with open(os.path.join(copy, "CHANGES.json"), "w") as f:
                json.dump(ch, f)
            v = payload.verify(copy)                       # the file's sha256 differs AND the log disagrees
            self.assertFalse(v["ok"])
            self.assertFalse(v["changes_ok"])

    def test_fonts(self):
        f = payload.fonts()
        self.assertTrue(f["present"])
        self.assertEqual((f["faces"], f["bad"]), (20, []))
        self.assertIn("OpenSans-Regular", f["names"])

    def test_third_party_licences_travel_with_the_payload(self):
        root = payload.root()
        for rel in ("LICENSES/BSD-3-Clause.txt", "LICENSES/MIT.txt", "LICENSES/Apache-2.0.txt", "LICENSES/OFL-1.1.txt",
                    "LICENSES/Bitstream-Vera.txt", "LICENSES/procfunc-0.35.1.LICENSE", "LICENSE_MANIFEST.json",
                    "geofunc_rt/_core/LICENSE", "geofunc_rt/_core/NOTICE"):
            self.assertTrue(os.path.isfile(os.path.join(root, rel)), rel)


class NoGpl(unittest.TestCase):
    """the geofunc distribution carries no GPL file (the curve add-on is geofunc-extra-objects)"""

    def test_no_gpl_file(self):
        pkg = os.path.dirname(os.path.abspath(geofunc.__file__))
        self.assertFalse(os.path.exists(os.path.join(payload.root(), "add_curve_extra_objects")))
        for d, dirs, names in os.walk(pkg):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for n in names:
                self.assertFalse(n.startswith("GPL"), os.path.join(d, n))
                if n.endswith(".py"):
                    with open(os.path.join(d, n), encoding="utf-8") as f:
                        head = f.read(2000)
                    self.assertNotRegex(head, r"SPDX-License-Identifier:\s*GPL", os.path.join(d, n))
        lic = json.load(open(os.path.join(payload.root(), "LICENSE_MANIFEST.json")))
        self.assertNotIn("GPL-2.0-or-later", lic["texts"])
        part = {p["part"]: p for p in lic["parts"]}
        self.assertEqual(part["add_curve_extra_objects add-on"]["paths"], [])
        self.assertEqual(part["geofunc runtime"]["licence"], "Apache-2.0")

    def test_the_runtime_registers_the_add_on_on_demand_only(self):
        src = payload_sources()["geofunc_rt/mc.py"]
        tree = ast.parse(src)
        b = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "B")
        self.assertNotIn("_ensure_addon()", ast.get_source_segment(src, b))    # not by every island
        self.assertIn("ExtraObjectsMissing", src)
        self.assertIn("geofunc-extra-objects", src)


class StaticRuntime(unittest.TestCase):
    """facts of the runtime's source that hold without Blender"""

    @classmethod
    def setUpClass(cls):
        cls.src = payload_sources()
        cls.R = payload.load_registry()

    def test_no_procfunc_import_and_no_import_hook(self):
        """the core is imported by its own name; builtins.__import__ is never replaced"""
        n = 0
        for rel in payload.manifest()["runtime_files"]:
            if not rel.endswith(".py"):
                continue
            for node in ast.walk(ast.parse(self.src[rel])):
                if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "procfunc" for a in node.names):
                    n += 1
                if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "procfunc":
                    n += 1
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "__import__"
                                                        for t in node.targets):
                    self.fail(f"{rel}:{node.lineno} assigns __import__")
        self.assertEqual(n, 0)
        self.assertNotIn("import procfunc", self.src["geofunc_rt/gf_ns.py"].split("PRELUDE = (")[1].split(")")[0])
        self.assertIn("class _ProcfuncBlocker", self.src["geofunc_rt/runtime.py"])

    def test_no_user_path(self):
        """fonts / no fixed path of a user or a cluster in shipped code or data (store.json and the licence manifest name the fonts' origins package-relative or by name), nor in the source distribution's tests, docs, scripts and top-level files (a recorded error names a sandbox case's file as <work>/...)"""
        texts = dict(self.src)
        root = payload.root()
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for n in names:
                if n.endswith((".json", ".txt", ".md")):
                    with open(os.path.join(d, n), encoding="utf-8", errors="replace") as f:
                        texts[os.path.relpath(os.path.join(d, n), root)] = f.read()
        self.assertIn("fonts/store.json", texts)
        src = source_texts()
        self.assertIn("tests/test_package.py", src)
        self.assertIn("tests/conformance/golden/blender-5.0.1.json", src)
        texts.update({"<dist>/" + k: v for k, v in src.items()})
        self.assertEqual(user_path_problems(texts), [])
        self.assertIn('"fonts")', self.src["geofunc_rt/words/cad_curve.py"].split("FONT_STORE_DEFAULT = ")[1][:200])

    def test_registry_tables(self):
        R = self.R
        self.assertEqual(R.DEFAULT_PROFILE, "gf-1")
        self.assertEqual(R.PROGRAM_NAMES, ("gf", "math", "np", "random", "itertools", "mathutils", "Vector",
                                           "Matrix", "Euler", "bmesh"))
        self.assertEqual(R.WELD, 2.0e-4)
        self.assertEqual(R.event_class("torus:at_list"), "info")
        self.assertEqual(R.event_class("reset:restored"), "info")
        self.assertEqual(R.KW_CHECKED_WORDS, ("box", "cylinder", "cone", "sphere"))
        self.assertIn("vertices_x", R.checked_keywords("box"))
        self.assertIn("tag", R.checked_keywords("cylinder"))
        self.assertIsNone(R.checked_keywords("torus"))

    def test_cut_has_no_fallback(self):
        """a failing multi-input boolean is the program's error, never retried on the joined tools"""
        tree = ast.parse(self.src["geofunc_rt/cad.py"])
        cut = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cut")
        self.assertFalse([n for n in ast.walk(cut) if isinstance(n, ast.Try)])
        self.assertNotIn("join_geometry", ast.get_source_segment(self.src["geofunc_rt/cad.py"], cut))

    def test_reset_failures_are_not_swallowed(self):
        """no step of the reset is wrapped in `except: pass` any more"""
        src = self.src["geofunc_rt/exec_reset.py"]
        tree = ast.parse(src)
        for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("worker_reset", "reset_program", "reset_state")):
            for h in (n for n in ast.walk(fn) if isinstance(n, ast.ExceptHandler)):
                self.assertFalse(all(isinstance(b, ast.Pass) for b in h.body), f"{fn.name}:{h.lineno} swallows")
        self.assertIn("_NP_SEED = _np.random.seed", self.src["geofunc_rt/rt_base.py"])

    def test_weld_is_one_constant(self):
        for rel in ("geofunc_rt/cad.py", "geofunc_rt/edge_ops.py", "geofunc_rt/words/cad_loft.py",
                    "geofunc_rt/words/cad_sweep.py"):
            self.assertRegex(self.src[rel], r"(?m)^WELD = _R\.WELD", rel)
            self.assertNotRegex(self.src[rel], r"(?m)^WELD = 2", rel)

    def test_status_event_classes(self):
        """every event key has one class; an unknown one is 'unclassified'"""
        R = self.R
        self.assertTrue(set(R.STATUS_EVENTS.values()) <= {"noop", "degraded", "labels", "info"})
        for key, cls in (("fillet:clamp", "degraded"), ("chamfer:chamfer_corner", "degraded"),
                         ("tag:empty_sel", "noop"), ("sweep:attr_fail", "labels"), ("loft:resample_occ", "info"),
                         ("shell:refuse:arc", "info"), ("hole:refuse", "info"), ("modify:prop_skipped", "degraded"),
                         ("thicken:replay_mc_sweep", "info"), ("no:such_event", "unclassified")):
            self.assertEqual(R.event_class(key), cls, key)
        self.assertEqual(R.event_classes({"fillet:clamp": 2, "tag:empty_sel": 1, "x:y": 3}),
                         {"degraded": 2, "noop": 1, "unclassified": 3})

    def test_modifier_tables(self):
        """the pinned tables (the Blender test compares them with a live Blender 5.0.1)"""
        R = self.R
        self.assertEqual(sorted(R.MODIFIER_PINNED), sorted((
            "BEVEL", "SUBSURF", "SOLIDIFY", "SIMPLE_DEFORM", "CURVE", "MIRROR", "SMOOTH", "REMESH", "WELD",
            "CORRECTIVE_SMOOTH", "SCREW", "WIREFRAME", "ARRAY", "BOOLEAN", "DISPLACE", "WAVE")))
        self.assertNotIn("width_pct", R.MODIFIER_PINNED["BEVEL"])                    # aliases of one DNA field
        self.assertNotIn("factor", R.MODIFIER_PINNED["SIMPLE_DEFORM"])
        self.assertNotIn("show_only_control_edges", R.MODIFIER_PINNED["SUBSURF"])
        self.assertEqual(R.MODIFIER_PINNED["BEVEL"]["width"], 0.10000000149011612)
        self.assertEqual(sorted(R.MODIFY_TYPES), ["BEVEL", "CORRECTIVE_SMOOTH", "SCREW", "SIMPLE_DEFORM",
                                                  "SOLIDIFY", "WIREFRAME"])
        for t, keys in R.MODIFY_TYPES.items():
            for k in keys:
                self.assertTrue(k in R.MODIFIER_PINNED[t] or (t, k) in R.MODIFY_NONE_ONLY, (t, k))
        # every modifier the runtime makes is pinned (the NODES modifiers of the GN layer and an unreachable
        # MeshCoder helper aside)
        for rel, text in self.src.items():
            for m in re.finditer(r"modifiers\.new\((.*)\)", text):
                if "NODES" in m.group(1) or "TRIANGULATE" in m.group(1) or rel.startswith("geofunc_rt/_core/"):
                    continue
                window = text[m.end():m.end() + 400]
                self.assertRegex(window, r"pin\(", f"{rel}: {m.group(0)}")


class Fingerprint(unittest.TestCase):
    def test_form_and_stability(self):
        a = geofunc.fingerprint()
        self.assertRegex(a, r"^[0-9a-f]{16}$")
        self.assertEqual(a, geofunc.fingerprint())


class Import(unittest.TestCase):
    def test_import_is_stdlib_only_and_leaves_no_trace(self):
        """a fresh interpreter: importing geofunc and listing the words imports no ``, no bpy, no numpy, adds nothing to sys.path and writes no file into the payload"""
        code = ("import sys, json\n"
                "before = list(sys.path)\n"
                "import geofunc\n"
                "n = len(geofunc.words())\n"
                "geofunc.runtime_sha256(); geofunc.fingerprint()\n"
                "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('geofunc_rt', 'bpy', 'numpy', 'tools',\n"
                "                                                          'add_curve_extra_objects'))\n"
                "print(json.dumps({'n': n, 'bad': bad, 'path_same': before == sys.path,\n"
                "                  'private': [m for m in sys.modules if 'vendored' in m]}))\n")
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(geofunc.__file__))))
        listing = sorted(os.listdir(os.path.join(payload.root(), payload.RUNTIME_PKG)))
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=os.sep)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(out["bad"], [])
        self.assertEqual(out["private"], [])
        self.assertTrue(out["path_same"])
        self.assertGreater(out["n"], 80)
        self.assertEqual(listing, sorted(os.listdir(os.path.join(payload.root(), payload.RUNTIME_PKG))))

    def test_host_code_names_no_repo_module(self):
        """the host side imports neither the development repository's packages nor a fixed user path"""
        root = os.path.dirname(os.path.abspath(geofunc.__file__))
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x not in ("_runtime", "__pycache__")]
            for name in names:
                if name.endswith(".py"):
                    with open(os.path.join(d, name), encoding="utf-8") as f:
                        text = f.read()
                    self.assertIsNone(re.search(r"^\s*(?:from|import)\s+(?:datasets|tools)\b", text, re.M), name)
                    self.assertEqual(user_path_problems({name: text}), [])


if __name__ == "__main__":
    unittest.main()
