# SPDX-License-Identifier: Apache-2.0
"""Programs executed in Blender 5.0.1 (the binary named by $GEOFUNC_BLENDER"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings

import geofunc
import meshsig
from geofunc import extra as X
from geofunc import payload
from geofunc.exec import sandbox as S
from geofunc.exec.program import seed_for
from harness import TempDirCase, golden, programs, real_blender

LANDLOCK = S.landlock_abi() > 0
BOX = "def geometry():\n    return gf.box((1, .6, .4))\n"


def cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def digest(path):
    return meshsig.signature(path)["h_geo"]


ADDON_PROGRAMS = ("lathe_bezier",)          # test programs whose route runs the curve add-on's operators


def extra_dir():
    """the curve add-on these tests run with: geofunc.extra.find() (the installed distribution or
    $GEOFUNC_EXTRA_OBJECTS), else the sibling source tree next to this checkout, else None (the add-on routes are
    then expected to refuse)"""
    if os.environ.get("GEOFUNC_TEST_NO_EXTRA") == "1":         # test a geofunc-only installation as one
        return None
    try:
        info = X.find()
    except X.ExtraObjectsError:
        info = None
    if info:
        return info["dir"]
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    d = os.path.join(here, "geofunc-extra-objects", "src", "geofunc_extra_objects")
    return d if os.path.isdir(os.path.join(d, X.ADDON)) else None


class Golden(unittest.TestCase):
    """every test program, run twice through run_many"""

    @classmethod
    def setUpClass(cls):
        cls.blender = real_blender()
        cls.dir = tempfile.mkdtemp(prefix="geofunc_golden_")
        cls.programs = programs()
        cls.extra = extra_dir()
        cls.runs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for k, strict in (("a", True), ("b", True), ("permissive", False)):
                items = [{"id": name, "code": path} for name, path in cls.programs.items()]
                cls.runs.append(geofunc.run_many(items, os.path.join(cls.dir, k), workers=min(8, cpus()),
                                                 blender=cls.blender, timeout=300, sandbox=LANDLOCK, strict=strict,
                                                 extra_objects=cls.extra or False))
        cls.sig = [{n: meshsig.signature(r["glb"]) for n, r in run.items() if r.get("ok")} for run in cls.runs]

    def expected_ok(self):
        return [n for n in self.programs if self.extra or n not in ADDON_PROGRAMS]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_there_are_enough_programs(self):
        self.assertGreaterEqual(len(self.programs), 12)
        self.assertEqual(sorted(golden()["programs"]), sorted(self.programs))

    def test_every_program_runs(self):
        for run in self.runs:
            failed = {n: r.get("error") for n, r in run.items() if not r.get("ok")}
            self.assertEqual(sorted(failed), sorted(n for n in self.programs if n not in self.expected_ok()))

    def test_without_the_add_on_its_routes_refuse(self):
        """without geofunc-extra-objects the add-on route refuses, naming the distribution"""
        if self.extra:
            self.skipTest("the curve add-on is available here (the refusal is tested by Stage1)")
        for run in self.runs:
            for name in ADDON_PROGRAMS:
                rec = run[name]
                self.assertFalse(rec["ok"])
                self.assertRegex(rec.get("note") or "", r"^refuse:\w+\(extra_objects\)$")
                self.assertIn("geofunc-extra-objects", rec["error"])

    def test_golden_digests(self):
        """the triangles are those the reference executor built from the same programs (the reference runtime),
        in the strict and in the permissive namespace"""
        want = golden()["programs"]
        for name in self.expected_ok():
            for k, sig in zip(("a", "b", "permissive"), self.sig):
                with self.subTest(program=name, run=k):
                    got = sig.get(name, {})
                    self.assertEqual(got.get("h_geo"), want[name]["h_geo"])
                    self.assertEqual((got.get("n_pos"), got.get("n_tris")), (want[name]["n_pos"], want[name]["n_tris"]))

    def test_two_runs_give_the_same_triangles(self):
        for name in self.expected_ok():
            with self.subTest(program=name):
                self.assertEqual(self.sig[0].get(name, {}).get("h_geo"), self.sig[1].get(name, {}).get("h_geo"))

    def test_status_records(self):
        for name, rec in self.runs[0].items():
            if name not in self.expected_ok():
                continue
            with self.subTest(program=name):
                self.assertTrue(rec["ok"])
                self.assertEqual((rec["gf_namespace"], rec["export"]), ("strict", "result"))
                self.assertGreater(rec["n_faces"], 0)
                self.assertIsInstance(rec["gf_deg"], dict)
                self.assertEqual(rec["gf_rt"]["events_dropped"], 0)
                self.assertEqual(rec["id"], name)
                self.assertEqual(rec["threads"], 1)
                self.assertEqual(rec["gf_profile"], geofunc.PROFILE)
                self.assertEqual(rec["seed_literal"], seed_for(name))
                self.assertGreater(rec["n_verts"], 0)
                self.assertGreaterEqual(rec["n_objects"], 1)
                self.assertIsInstance(rec["gf_rt"], dict)
                self.assertTrue(os.path.isfile(rec["glb"]))

    def test_golden_file_names_what_it_was_recorded_with(self):
        """the golden digests name the Blender they were recorded with; this runtime must give the same triangles"""
        g = golden()
        self.assertTrue(g["blender"].startswith("Blender 5.0.1"))

    def test_stamp(self):
        with open(os.path.join(self.dir, "a", "runtime.json")) as f:
            st = json.load(f)
        self.assertEqual(st["runtime_sha256"], geofunc.runtime_sha256())
        self.assertTrue(st["blender"].startswith("Blender 5.0.1"))
        self.assertEqual(st["sandbox"]["launcher"], LANDLOCK)


class One(TempDirCase):
    """geofunc.run"""

    def setUp(self):
        super().setUp()
        self.blender = real_blender()
        self.out = os.path.join(self.tmp, "out", "part.glb")

    def run1(self, program, **kw):
        kw.setdefault("blender", self.blender)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("timeout", 300)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run(program, self.out, **kw)

    def test_a_program_file(self):
        """the seed key defaults to the file's stem: the golden digest of the random program"""
        rec = self.run1(programs()["random_boxes"])
        self.assertTrue(rec["ok"], rec.get("error"))
        self.assertEqual(rec["glb"], self.out)
        self.assertEqual(rec["seed_literal"], seed_for("random_boxes"))
        self.assertEqual(digest(self.out), golden()["programs"]["random_boxes"]["h_geo"])

    def test_the_seed_decides_what_a_random_program_draws(self):
        text = open(programs()["random_boxes"]).read()
        want = golden()["programs"]["random_boxes"]["h_geo"]
        self.assertTrue(self.run1(text, seed=seed_for("random_boxes"))["ok"])
        self.assertEqual(digest(self.out), want)                                # the literal seed of that key
        self.assertTrue(self.run1(text, seed_key="another sample")["ok"])
        other = digest(self.out)
        self.assertNotEqual(other, want)
        self.assertTrue(self.run1(text, seed_key="another sample")["ok"])
        self.assertEqual(digest(self.out), other)                               # and the same draws again

    def test_the_seed_does_not_move_a_program_without_random(self):
        self.assertTrue(self.run1(BOX, seed=1)["ok"])
        a = digest(self.out)
        self.assertTrue(self.run1(BOX, seed=2)["ok"])
        self.assertEqual(digest(self.out), a)

    def test_a_program_that_raises(self):
        rec = self.run1("def geometry():\n    part = gf.box((1, 1, 1))\n    raise ValueError('boom')\n", seed=1)
        self.assertFalse(rec["ok"])
        self.assertIn("ValueError: boom", rec["error"])
        self.assertNotIn("glb", rec)
        self.assertFalse(os.path.exists(self.out))

    def test_a_syntax_error(self):
        rec = self.run1("def geometry(:\n    return 1\n", seed=1)
        self.assertFalse(rec["ok"])
        self.assertIn("SyntaxError", rec["error"])

    def test_a_program_without_geometry(self):
        rec = self.run1("x = 1\n", seed=1)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["error"], "empty-geometry")

    def test_the_entry_is_called_only_in_a_text_that_names_gf(self):
        """geometry() of a text without any `gf.` is not a GeoFunc entry: nothing is built"""
        rec = self.run1("def geometry():\n    raise ValueError('never called')\n", seed=1)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["error"], "empty-geometry")

    def test_an_unknown_word(self):
        rec = self.run1("def geometry():\n    return gf.no_such_word(1)\n", seed=1)
        self.assertFalse(rec["ok"])
        self.assertIn("no_such_word", rec["error"])

    def test_a_program_that_never_ends(self):
        rec = self.run1("def geometry():\n    part = gf.box((1, 1, 1))\n    while True:\n        pass\n    return part\n",
                        seed=1, timeout=5)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["error"], "hang: no result within 5s")
        self.assertFalse(os.path.exists(self.out))

    @unittest.skipUnless(LANDLOCK, "this kernel has no Landlock")
    def test_a_program_cannot_write_outside_its_directory(self):
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        leak = os.path.join(outside, "leak.txt")
        text = f"def geometry():\n    open({leak!r}, 'w').write('x')\n    return gf.box((1, 1, 1))\n"
        rec = self.run1(text, seed=1, sandbox=True)
        self.assertFalse(rec["ok"])
        self.assertIn("PermissionError", rec["error"])
        self.assertEqual(os.listdir(outside), [])
        inside = "def geometry():\n    open('notes.txt', 'w').write('x')\n    return gf.box((1, 1, 1))\n"
        self.assertTrue(self.run1(inside, seed=1, sandbox=True)["ok"])           # its own directory is its to write

    def test_command_line(self):
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(geofunc.__file__))),
                   GEOFUNC_BLENDER=self.blender)
        flags = [] if LANDLOCK else ["--no-sandbox"]
        cmd = [sys.executable, "-m", "geofunc", "run", programs()["cut"], "-o", self.out, "--json"] + flags
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr)
        rec = json.loads(p.stdout)
        self.assertTrue(rec["ok"])
        self.assertEqual(digest(self.out), golden()["programs"]["cut"]["h_geo"])
        bad = os.path.join(self.tmp, "bad.py")
        with open(bad, "w") as f:
            f.write("def geometry():\n    return gf.box()\n")
        p = subprocess.run([sys.executable, "-m", "geofunc", "run", bad, "-o", self.out] + flags,
                           capture_output=True, text=True, env=env, cwd=self.tmp)
        self.assertEqual(p.returncode, 1)
        self.assertIn("failed", p.stderr)
        self.assertFalse(os.path.exists(self.out))


class Fresh(TempDirCase):
    def test_one_program_per_process(self):
        """per_worker=1: every program in a Blender of its own, the same triangles"""
        blender = real_blender()
        extra = extra_dir()
        names = ["bracket", "lathe_bezier", "random_boxes", "text"] if extra else ["bracket", "random_boxes", "text"]
        progs = programs()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = geofunc.run_many([{"id": n, "code": progs[n]} for n in names], self.tmp, workers=min(4, cpus()),
                                   blender=blender, per_worker=1, timeout=300, sandbox=LANDLOCK,
                                   extra_objects=extra or False)
        want = golden()["programs"]
        self.assertEqual({n: digest(res[n]["glb"]) for n in names}, {n: want[n]["h_geo"] for n in names})
        with open(os.path.join(self.tmp, "status.jsonl")) as f:
            pids = [json.loads(ln)["pid"] for ln in f if '"phase"' in ln]
        self.assertEqual(len(set(pids)), len(names))


class Stage1(TempDirCase):
    """.0a1, program by program"""

    def setUp(self):
        super().setUp()
        self.blender = real_blender()

    def many(self, texts, **kw):
        kw.setdefault("blender", self.blender)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("timeout", 300)
        kw.setdefault("workers", 1)
        kw.setdefault("extra_objects", False)
        out = kw.pop("out", os.path.join(self.tmp, "out"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run_many([{"id": k, "text": t, "seed_key": k} for k, t in texts], out, **kw)

    def test_the_strict_namespace(self):
        """strict (the default) = the language's names only; permissive = the runtime's prelude"""
        names = ("def geometry():\n"
                 "    v = Vector((1, 0, 0)) @ Matrix.Identity(3) + Vector(Euler((0, 0, 0)).to_matrix()[0])\n"
                 "    s = math.pi + np.pi + random.random() + len(list(itertools.chain([1]))) + mathutils.Vector((1, 1)).x\n"
                 "    return gf.box((1, 1, 1), at=tuple(v))\n")
        others = {"numpy": "numpy.pi", "functools": "functools.reduce", "procfunc": "procfunc",
                  "NodeDataType": "NodeDataType", "collections": "collections.Counter", "hashlib": "hashlib.sha1"}
        texts = [("names", names)] + [(k, f"def geometry():\n    x = {v}\n    return gf.box((1, 1, 1))\n")
                                      for k, v in others.items()]
        # a text that names bpy is imperative (entry 'call': geometry()'s own objects are the scene's; spec 7.1 G1)
        others["bpy"] = None
        texts.append(("bpy", "def geometry():\n    bpy.ops.mesh.primitive_cube_add()\n    return gf.box((1, 1, 1))\n"))
        strict = self.many(texts, workers=2)
        perm = self.many(texts, workers=2, strict=False, out=os.path.join(self.tmp, "perm"))
        self.assertTrue(strict["names"]["ok"], strict["names"].get("error"))
        self.assertTrue(perm["names"]["ok"], perm["names"].get("error"))
        for k in others:
            with self.subTest(name=k):
                self.assertFalse(strict[k]["ok"])
                self.assertIn(f"NameError: name '{k}' is not defined", strict[k]["error"])
                self.assertTrue(perm[k]["ok"], perm[k].get("error"))
        self.assertEqual((strict["names"]["gf_namespace"], perm["names"]["gf_namespace"]), ("strict", "permissive"))
        island = ("def lift(bm):\n    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, 1))\n\n"
                  "def geometry():\n    return gf.island(gf.box((1, 1, 1)), lift)\n")          # bmesh inside gf.island: strict too (esc.island)
        self.assertTrue(self.many([("island", island)], out=os.path.join(self.tmp, "isl"))["island"]["ok"])

    def test_procfunc_is_not_importable(self):
        """no import hook: `import procfunc` fails in a program (permissive too)"""
        rec = self.many([("p", "import procfunc\ndef geometry():\n    return gf.box((1, 1, 1))\n")],
                        strict=False)["p"]
        self.assertFalse(rec["ok"])
        self.assertIn("ModuleNotFoundError", rec["error"])

    def test_the_curve_add_on(self):
        """with geofunc-extra-objects the add-on routes run (the golden lathe of a Bezier curve); without it
        they refuse, naming the distribution; nothing else needs it"""
        spiral = ("PROFILE = [(.005, -.003), (.005, 0), (.005, .003), (.003, .005), (0, .005), (-.003, .005),\n"
                  "           (-.005, .003), (-.005, 0), (-.005, -.003), (-.003, -.005), (0, -.005), (.003, -.005)]\n"
                  "def geometry():\n"
                  "    return gf.sweep(gf.spiral(.06, .015, 3),\n"
                  "        gf.bezier(PROFILE, handles='F', closed=True, resolution=8))\n")   # a thread: written for this test
        lathe = open(programs()["lathe_bezier"]).read()
        res = self.many([("spiral", spiral), ("lathe_bezier", lathe), ("box", open(programs()["box"]).read())],
                        extra_objects=False, out=os.path.join(self.tmp, "without"))
        self.assertTrue(res["box"]["ok"])
        for k in ("spiral", "lathe_bezier"):
            self.assertFalse(res[k]["ok"])
            self.assertRegex(res[k].get("note") or "", r"^refuse:\w+\(extra_objects\)$")
        for k in ("spiral", "lathe_bezier"):
            self.assertIn("geofunc-extra-objects", res[k]["error"])
        extra = extra_dir()
        if extra is None:
            self.skipTest("no geofunc-extra-objects here: the routes with it are not tested")
        res = self.many([("box", open(programs()["box"]).read()), ("spiral", spiral), ("lathe_bezier", lathe)],
                        extra_objects=extra, out=os.path.join(self.tmp, "with"))
        self.assertTrue(all(r["ok"] for r in res.values()), {k: r.get("error") for k, r in res.items()})
        self.assertEqual(digest(res["lathe_bezier"]["glb"]), golden()["programs"]["lathe_bezier"]["h_geo"])
        self.assertNotIn("addon_calls", res["box"]["gf_rt"])                    # registered on demand only
        self.assertGreater(res["spiral"]["gf_rt"]["addon_calls"], 0)

    def test_status_events_and_fields(self):
        """an edge op's event reaches gf_rt.events, classified in gf_deg; n_faces and export"""
        rec = self.many([("f", "def geometry():\n    return gf.fillet(gf.box((1, 1, .1)), .2)\n")])["f"]
        self.assertTrue(rec["ok"], rec.get("error"))
        self.assertGreaterEqual(rec["gf_rt"]["events"].get("fillet:clamp", 0), 1)
        self.assertGreaterEqual(rec["gf_deg"].get("degraded", 0), 1)
        self.assertEqual(rec["export"], "result")
        self.assertGreater(rec["n_faces"], 0)
        rec = self.many([("s", "import bpy\nbpy.ops.mesh.primitive_cube_add()\n")], strict=False,
                        out=os.path.join(self.tmp, "scene"))["s"]                  # no gf: the whole scene
        self.assertEqual((rec["ok"], rec["export"]), (True, "scene"))

    def test_empty_means_no_face(self):
        """a result without faces (a curve: the core's one-vertex stand-in) is empty-geometry"""
        rec = self.many([("c", "def geometry():\n    return gf.circle(1)\n")])["c"]
        self.assertFalse(rec["ok"])
        self.assertEqual((rec["error"], rec["n_faces"]), ("empty-geometry", 0))

    def test_unknown_keywords_on_primitives(self):
        """an unknown keyword raises; a deprecated one is allowed as before"""
        res = self.many([("att", "def geometry():\n    return gf.box((1, 1, 1), att=(5, 5, 5))\n"),
                         ("fill", "def geometry():\n    return gf.cylinder(.3, 1, fill_type='NONE')\n"),
                         ("dep", "def geometry():\n    return gf.box((1, 1, 1), vertices_x=3)\n")], workers=2)
        self.assertIn("unknown keyword att=", res["att"]["error"])
        self.assertIn("unknown keyword fill_type=", res["fill"]["error"])
        self.assertTrue(res["dep"]["ok"], res["dep"].get("error"))

    def test_modify_tables(self):
        """gf.modify takes the TYPEs and keywords of its table"""
        box = "gf.box((1, .6, .4))"
        res = self.many([("ok", f"def geometry():\n    return gf.modify({box}, 'BEVEL', segments=2)\n"),
                         ("type", f"def geometry():\n    return gf.modify({box}, 'ARRAY', count=2)\n"),
                         ("kw", f"def geometry():\n    return gf.modify({box}, 'BEVEL', angle_limit=.5)\n"),
                         ("val", f"def geometry():\n    return gf.modify({box}, 'SOLIDIFY', solidify_mode='NOPE')\n")],
                        workers=2)
        self.assertTrue(res["ok"]["ok"], res["ok"].get("error"))
        self.assertEqual(res["type"].get("note"), "refuse:modify(type)")
        self.assertIn("not a keyword of BEVEL", res["kw"]["error"])
        self.assertIn("refused solidify_mode", res["val"]["error"])

    def test_the_pinned_defaults_are_blender_5_0_1s(self):
        """registry.MODIFIER_PINNED = the values of a fresh modifier in this Blender, key by key"""
        probe = ("import json\n"
                 "R = __import__('geofunc_rt.registry', fromlist=['x'])\n"
                 "B = __import__('bpy')               # not the name bpy: the text stays a GN program (entry rule)\n"
                 "def geometry():\n"
                 "    me = B.data.meshes.new('probe')\n"
                 "    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])\n"
                 "    ob = B.data.objects.new('probe', me)\n"
                 "    B.context.scene.collection.objects.link(ob)\n"
                 "    bad, n = [], 0\n"
                 "    for t, tab in R.MODIFIER_PINNED.items():\n"
                 "        m = ob.modifiers.new('p', t)\n"
                 "        for k, v in tab.items():\n"
                 "            cur = getattr(m, k)\n"
                 "            cur = tuple(cur) if not isinstance(cur, (str, bool, int, float)) else cur\n"
                 "            n += 1\n"
                 "            if cur != v or type(cur) is not type(v):\n"
                 "                bad.append((t, k, repr(cur), repr(v)))\n"
                 "        ob.modifiers.remove(m)\n"
                 "    B.data.objects.remove(ob)\n"
                 "    if bad or n < 190:\n"
                 "        raise ValueError(json.dumps({'n': n, 'bad': bad[:10]}))\n"
                 "    return gf.box((1, 1, 1))\n")
        rec = self.many([("probe", probe)], strict=False)["probe"]
        self.assertTrue(rec["ok"], rec.get("error"))

    def test_a_program_cannot_spoil_the_next_ones_seed(self):
        """the seeding uses references taken at import: `np.random.seed = 0` does not reach the next program"""
        poison = "def geometry():\n    np.random.seed = 0\n    random.seed = 0\n    return gf.box((1, 1, 1))\n"
        rb = open(programs()["random_boxes"]).read()
        res = self.many([("poison", poison), ("random_boxes", rb)], per_worker=10)
        self.assertTrue(res["poison"]["ok"] and res["random_boxes"]["ok"], res)
        self.assertEqual(digest(res["random_boxes"]["glb"]), golden()["programs"]["random_boxes"]["h_geo"])

    def test_a_failed_reset_reruns_the_program_in_a_fresh_worker(self):
        """a program that breaks the reset: the next program never runs in that process"""
        breaker = ("def geometry():\n"
                   "    __import__('geofunc_rt.exec_reset', fromlist=['x'])._clear_registries = lambda: 1 / 0\n"
                   "    return gf.box((1, 1, 1))\n")
        res = self.many([("breaker", breaker), ("bracket", open(programs()["bracket"]).read())], per_worker=10)
        self.assertTrue(res["breaker"]["ok"], res["breaker"].get("error"))
        self.assertTrue(res["bracket"]["ok"], res["bracket"].get("error"))
        self.assertEqual(res["bracket"]["reset_retries"], 1)
        self.assertEqual(digest(res["bracket"]["glb"]), golden()["programs"]["bracket"]["h_geo"])
        with open(os.path.join(self.tmp, "out", "worker_events.jsonl")) as f:
            ev = [json.loads(ln) for ln in f]
        self.assertEqual([(e["id"], e["step"], e["after"]) for e in ev], [("bracket", "registries", "breaker")])

    def test_a_failure_keeps_its_traceback(self):
        """the status line carries the traceback; run() keeps the worker log's tail"""
        boom = "def geometry():\n    part = gf.box((1, 1, 1))\n    raise ValueError('boom')\n"     # names gf: an entry
        rec = self.many([("t", boom)])["t"]
        self.assertIn("ValueError: boom", rec["traceback"])
        self.assertIn("in geometry", rec["traceback"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            one = geofunc.run(boom, os.path.join(self.tmp, "x.glb"),
                              seed=1, blender=self.blender, sandbox=LANDLOCK, extra_objects=False)
        self.assertIn("ValueError: boom", one["worker_log"])


class Stage1b(TempDirCase):
    """.0a2, program by program: torus at-lists, the process state a program leaves, the sandbox's record and isolate=True on the golden programs"""

    def setUp(self):
        super().setUp()
        self.blender = real_blender()

    def many(self, texts, **kw):
        kw.setdefault("blender", self.blender)
        kw.setdefault("sandbox", LANDLOCK)
        kw.setdefault("timeout", 300)
        kw.setdefault("workers", 1)
        kw.setdefault("extra_objects", False)
        out = kw.pop("out", os.path.join(self.tmp, "out"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return geofunc.run_many([{"id": k, "text": t, "seed_key": "k"} for k, t in texts], out, **kw)

    @staticmethod
    def xs(path):
        V, _T, _o = meshsig.soup(path)
        return min(v[0] for v in V), max(v[0] for v in V)

    def test_torus_at_lists(self):
        """gf.torus(at=[p1, p2]) = one torus per position, the same triangles as the expanded program
        (one gf.torus per position in a gf.assembly), with or without a quarter-turn rotation; a point written as a list
        of numbers stays one point"""
        P = "[(.5, 0, 0), (1.5, 0, .2)]"
        texts = []
        for rot in ("", ", rotation=(math.pi / 2, 0, 0)", ", rotation=(.3, .2, .1)"):
            k = len(texts) // 2
            texts.append((f"list{k}", f"def geometry():\n    return gf.torus(.3, .1, at={P}{rot})\n"))
            texts.append((f"expanded{k}", "def geometry():\n    return gf.assembly([gf.torus(.3, .1, at=p" + rot +
                          f") for p in {P}])\n"))
        texts += [("point_list", "def geometry():\n    return gf.torus(.3, .1, at=[.5, 0, .2])\n"),
                  ("point", "def geometry():\n    return gf.torus(.3, .1, at=(.5, 0, .2))\n"),
                  ("comp", "def geometry():\n    return gf.torus(.3, .1, at=[(x, 0, 0) for x in (.5, 1.5, 2.5)])\n")]
        res = self.many(texts, workers=2)
        self.assertTrue(all(r["ok"] for r in res.values()), {k: r.get("error") for k, r in res.items()})
        for k in range(3):
            with self.subTest(rotation=k):
                self.assertEqual(digest(res[f"list{k}"]["glb"]), digest(res[f"expanded{k}"]["glb"]))
                self.assertEqual(res[f"list{k}"]["gf_rt"]["events"].get("torus:at_list"), 1)
                self.assertGreaterEqual(res[f"list{k}"]["gf_deg"].get("info", 0), 1)      # an info event (registry)
        lo, hi = self.xs(res["list0"]["glb"])
        self.assertAlmostEqual(lo, .1, places=5)                                 # both rings: x in [0.1, 1.9]
        self.assertAlmostEqual(hi, 1.9, places=5)
        self.assertEqual(digest(res["point_list"]["glb"]), digest(res["point"]["glb"]))
        self.assertNotIn("torus:at_list", res["point_list"]["gf_rt"]["events"])
        self.assertAlmostEqual(self.xs(res["comp"]["glb"])[1], 2.9, places=5)
        self.assertEqual(meshsig.signature(res["comp"]["glb"])["n_tris"],
                         3 * meshsig.signature(res["point"]["glb"])["n_tris"])

    # leak sources (process state a program can change), each followed in the same
    # worker by a probe that must give what it gives alone
    LEAKS = {
        "math_attr": "    math.gf_leak = 2.0\n",
        "math_pi": "    math.pi = 3.0\n",
        "np_pi": "    np.pi = 3.0\n",
        "random_fn": "    random.uniform = lambda a, b: a\n",
        "environ": "    __import__('os').environ['GF_LEAK_PROBE'] = '1'\n",
        "recursion": "    __import__('sys').setrecursionlimit(60)\n",
        "seterr": "    np.seterr(all='raise')\n",
        "warnings": "    __import__('warnings').simplefilter('error')\n",
        "sys_modules": ("    import sys, types\n    fake = types.ModuleType('math')\n    fake.pi = 3.0\n"
                        "    fake.cos, fake.sin, fake.sqrt = (lambda x: 1.0), (lambda x: 0.0), (lambda x: 1.0)\n"
                        "    sys.modules['math'] = fake\n"),
        "builtins": "    import builtins\n    builtins.round = lambda x, n=None: x\n    builtins.gf_extra = 1\n",
        "umask": "    __import__('os').umask(0o777)\n",
        "gc": "    __import__('gc').disable()\n",
    }
    PROBE = ("def geometry():\n"
             "    import math as m2\n"
             "    a = getattr(math, 'gf_leak', 1.0) * (m2.pi / 3.141592653589793)\n"
             "    b = random.uniform(.1, .2) + np.sqrt(np.float64(-1.0) * 0 + 4) * (np.pi / 3.141592653589793)\n"
             "    v = np.array([1.0]) / np.array([0.0])\n"
             "    return gf.union([gf.box((a, .5, .5)), gf.cylinder(b, 1, at=(0, 0, .5)),\n"
             "                     gf.lathe([(.2, 0), (.3, 0), (.3, .4), (.2, .4)], angle=math.pi, at=(1, 0, 0))])\n")

    def test_a_program_cannot_change_the_next_one(self):
        """what a program changes in its process (module attributes, sys.modules, numpy's error state, the
        warnings filters, the environment, the recursion limit, umask, gc ...) is back before the next program"""
        alone = self.many([("probe", self.PROBE)], out=os.path.join(self.tmp, "alone"))["probe"]
        self.assertTrue(alone["ok"], alone.get("error"))
        want = digest(alone["glb"])
        texts = []
        for k, body in self.LEAKS.items():
            texts += [(f"{k}_0leak", "def geometry():\n" + body + "    return gf.box((1, 1, 1))\n"), (f"{k}_1probe", self.PROBE)]
        res = self.many(texts, per_worker=200, out=os.path.join(self.tmp, "pooled"))
        for k in self.LEAKS:
            with self.subTest(leak=k):
                p = res[f"{k}_1probe"]
                self.assertTrue(p["ok"], p.get("error"))
                self.assertEqual(digest(p["glb"]), want)
                self.assertGreaterEqual(p["gf_rt"]["events"].get("reset:restored", 0), 1)
                self.assertNotIn("reset_retries", p)
        with open(os.path.join(self.tmp, "pooled", "status.jsonl")) as f:
            pids = {json.loads(ln)["pid"] for ln in f if '"phase"' in ln}
        self.assertEqual(len(pids), 1)                                            # one worker ran them all

    def test_what_cannot_be_restored_stops_the_worker(self):
        """a thread the program left running: the next program runs in a fresh worker"""
        thread = ("def geometry():\n    import threading, time\n"
                  "    threading.Thread(target=time.sleep, args=(30,), daemon=True).start()\n"
                  "    return gf.box((1, 1, 1))\n")
        res = self.many([("a_thread", thread), ("b_probe", self.PROBE)], per_worker=10)
        self.assertTrue(res["a_thread"]["ok"] and res["b_probe"]["ok"], res)
        self.assertEqual(res["b_probe"]["reset_retries"], 1)
        with open(os.path.join(self.tmp, "out", "worker_events.jsonl")) as f:
            ev = [json.loads(ln) for ln in f]
        self.assertEqual([(e["id"], e["step"], e["after"]) for e in ev], [("b_probe", "process_state", "a_thread")])

    @unittest.skipUnless(LANDLOCK, "this kernel has no Landlock")
    def test_the_sandbox_record_and_isolation(self):
        """every result line names the filter (installed by the launcher); isolate=True gives the golden
        triangles, one process per program"""
        progs = programs()
        names = ["bracket", "cut", "random_boxes", "text", "fillet"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = geofunc.run_many([{"id": n, "code": progs[n]} for n in names], os.path.join(self.tmp, "iso"),
                                   workers=min(4, cpus()), blender=self.blender, timeout=300, sandbox=True,
                                   extra_objects=False, isolate=True)
        want = golden()["programs"]
        for n in names:
            with self.subTest(program=n):
                self.assertTrue(res[n]["ok"], res[n].get("error"))
                self.assertEqual(digest(res[n]["glb"]), want[n]["h_geo"])
                self.assertEqual(res[n]["gf_seccomp"], S.seccomp_module().DEFAULT_POLICY + "@launcher")
        with open(os.path.join(self.tmp, "iso", "status.jsonl")) as f:
            pids = [json.loads(ln)["pid"] for ln in f if '"phase"' in ln]
        self.assertEqual(len(set(pids)), len(names))
        with open(os.path.join(self.tmp, "iso", "runtime.json")) as f:
            st = json.load(f)
        self.assertEqual((st["isolate"], st["sandbox"]["reads"], st["sandbox"]["seccomp"]),
                         (True, "allow-list", S.seccomp_module().DEFAULT_POLICY))


class Doctor(unittest.TestCase):
    def test_programs_can_run_here(self):
        blender = real_blender()
        rep = geofunc.doctor(blender=blender)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertTrue(rep["blender"]["version_line"].startswith("Blender 5.0.1"))
        self.assertTrue(rep["smoke"]["ok"], rep["smoke"])
        self.assertEqual(rep["smoke"]["threads"], 1)
        self.assertEqual(rep["smoke"]["gf_profile"], geofunc.PROFILE)
        if rep["blender"]["python"].get("dists") is not None:                   # the bundled Python was found
            self.assertEqual(rep["blender"]["python"]["numpy"], "1.26.4")


if __name__ == "__main__":
    unittest.main()
