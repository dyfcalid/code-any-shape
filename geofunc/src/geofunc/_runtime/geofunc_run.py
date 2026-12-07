"""geofunc runtime -- the runner (the Blender-side entry of the geofunc distribution; first built as the runtime
the reference runtime, the package's own source _runtime/CHANGES.json
lists every change since that package).

    blender -b --factory-startup -t 1 --python <pkg>/geofunc_run.py -- run <program.py> <out.glb>
            [--namespace strict|permissive] [--extra-objects DIR] [--mode exec|audit]
    blender -b --factory-startup -t 1 --python <pkg>/geofunc_run.py -- --list work.json --status status.jsonl [...]
            [--namespace strict|permissive] [--extra-objects DIR] [--mode exec|audit]

`run`: one program file (the gf text, then a trailing `# geofunc-seed: <int>` line = the literal seed, seed_for(<the
sample's key>)) -> one GLB; the status line goes to stdout.  The second form is the worker protocol of geofunc's
launcher (geofunc/exec/launcher.py).

--mode: exec (the default: execute + export) or audit (exec + the boolean audit after the
export: tools/exec_worker.py mode audit, geofunc_rt/bool_audit.py; the status line's gf_audit).  The profile stays
fixed (gf-1).

--namespace: strict (the default) = a program's globals hold the language's names only (registry
PROGRAM_NAMES: gf math np random itertools mathutils Vector Matrix Euler bmesh); permissive = every name the runtime's
prelude binds besides (bpy, numpy, procfunc, functools ...: the evaluation of model predictions).

A program file must carry its `# geofunc-seed: <int>` line; a file without one is refused (status error
`GeofuncSeedMissing`), never run with a default seed.  `run` exits 0 only when the status says ok and the GLB was
written; a refused or failing program exits 1 (no USER: 3; usage: 2).
"""
import hashlib
import json
import os
import re
import sys

PKG = os.path.dirname(os.path.abspath(__file__))
PROFILE = "gf-1"            # the one profile of the package
GN_MENU = "strict"            # the gn binding's menu mode (GF_GN_MENU default of the executor)
THREADS = "1"                 # OMP / OpenBLAS / MKL threads
FONTS = "fonts"               # the gf.text font store, relative to PKG (GF_FONT_STORE)
SEED_LINE = re.compile(r"^# geofunc-seed: (\d+)\s*$", re.M)
# variables the runtime / worker would read: replaced by the fixed values or removed
FIXED_ENV = {"REPO": PKG, "GF_FONT_STORE": os.path.join(PKG, FONTS), "GF_GN_MENU": GN_MENU,
             "OMP_NUM_THREADS": THREADS, "OPENBLAS_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
DROP_PREFIXES = ("GF_", "PROCFUNC_", "EXEC_RESET_", "GNIR_", "PYTHON")
EXIT_NO_USER = 3
EXIT_RUN_FAILED = 1           # `run`: the program was refused or raised, or no GLB was written
# the program namespace.  strict (the default) = a program's
# globals hold the language's names only (registry PROGRAM_NAMES); permissive = every name the runtime's prelude binds
# (bpy, numpy, procfunc, functools ...: the evaluation of model predictions)
NAMESPACES = ("strict", "permissive")
NAMESPACE_DEFAULT = "strict"
# the worker modes this runner admits -- exec (the default) and audit (exec + the boolean
# audit after the export, tools/exec_worker.py AuditExt); every other mode of the worker stays refused
MODES = ("exec", "audit")
MODE_DEFAULT = "exec"
# Blender's former "Extra Objects" curve add-on is not in this package (GPL-2.0-or-later); the optional
# distribution geofunc-extra-objects holds it.  `--extra-objects DIR` (DIR holds add_curve_extra_objects/) puts it on
# sys.path; without it the routes that need its operators refuse (geofunc_rt/mc.py ExtraObjectsMissing)
ADDON = "add_curve_extra_objects"


def blender_root():
    import bpy
    return os.path.dirname(os.path.realpath(bpy.app.binary_path))


def cut_sys_path():
    """Blender's own entries (below the Blender install) + PKG; everything else (user script dirs, a repo, a site
    tree) is dropped"""
    root = blender_root() + os.sep
    keep = [p for p in sys.path if p and os.path.realpath(p).startswith(root)]
    sys.path[:] = [PKG] + keep


def fix_env(env=None):
    env = os.environ if env is None else env
    for k in list(env):
        if k not in FIXED_ENV and k.startswith(DROP_PREFIXES):
            env.pop(k, None)
    env.update(FIXED_ENV)
    return env


def manifest():
    try:
        with open(os.path.join(PKG, "MANIFEST.json")) as f:
            return json.load(f)
    except OSError:
        return {}


STARTUP = set()
_SHA = {}
EXTRA = {"dir": None}          # the --extra-objects directory of this process (module_audit's class)


def _sha256(p):
    if p not in _SHA:
        try:
            with open(p, "rb") as f:
                _SHA[p] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            _SHA[p] = None
    return _SHA[p]


def module_audit(files_sha):
    """the modules present now: counts per class + every module outside the whitelist + the package modules loaded
    (relative path -> sha256, compared with MANIFEST.json)"""
    root = blender_root() + os.sep
    std = set(getattr(sys, "stdlib_module_names", ()))
    allowed_top = {"bpy", "bmesh", "mathutils", "numpy"}
    counts, other, pkg_mods, bad_sha = {}, [], {}, []
    pk = PKG + os.sep
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) if m is not None else None
        top = name.split(".")[0]
        rf = os.path.realpath(f) if f else None
        if rf and EXTRA["dir"] and rf.startswith(EXTRA["dir"] + os.sep):
            cls = "extra_objects"                   # the optional add-on distribution
        elif rf and rf.startswith(pk):
            cls = "package"
            rel = os.path.relpath(rf, PKG)
            sha = _sha256(rf)
            pkg_mods[rel] = sha
            if files_sha.get(rel) != sha:
                bad_sha.append(rel)
        elif top in std:
            cls = "stdlib"
        elif top in allowed_top or top.startswith("_bpy"):
            cls = "bpy_numpy"
        elif rf is None:
            cls = "builtin"                         # compiled into the Blender binary (no file)
        elif rf.startswith(root) and "site-packages" not in rf:
            cls = "blender"                         # Blender's bundled scripts (UI, add-ons such as the glTF exporter)
        elif name in STARTUP:
            cls = "startup"                         # present before the package was imported (Blender's own start)
        else:
            cls = "other"
            other.append(f"{name}={rf}")
        counts[cls] = counts.get(cls, 0) + 1
    h = hashlib.sha256()
    for rel in sorted(pkg_mods):
        h.update(rel.encode() + b"\0" + (pkg_mods[rel] or "-").encode() + b"\n")
    return {"counts": counts, "other": sorted(other)[:50], "n_other": len(other), "pkg_modules": len(pkg_mods),
            "pkg_loaded_sha256": h.hexdigest(), "pkg_bad_sha": sorted(bad_sha)[:20]}


def make_ext(EW, audit, mode=MODE_DEFAULT):
    files_sha = manifest().get("files", {})
    base = EW.AuditExt if mode == "audit" else EW.Ext      # the boolean audit's extension points

    class PkgExt(base):
        """the plain exec behaviour (mode audit: + the boolean audit) + the export's literal seed (+ the E4 audit)"""
        cur = None
        seed = None
        audit = False

        def start(self, item):
            super().start(item)
            self.cur = item
            self.seed = None
            self.audit = audit or bool(item.get("audit"))
            try:
                with open(item["code"]) as f:
                    m = SEED_LINE.findall(f.read())
            except OSError:
                m = []                              # the worker reports the unreadable file itself
            if m:
                self.seed = int(m[-1])

        def after_reset(self, flavour):
            super().after_reset(flavour)
            # the reset seeded with seed_for(<item seed_key>); an export file carries that seed as a literal
            if self.seed is not None:
                from geofunc_rt import rt_base
                rt_base.seed_program(self.seed)

        def run(self, path):
            # no seed line -> refuse (an error status for this item; never run with the seed_key's seed: a
            # random-using row would draw other numbers)
            if self.seed is None:
                raise GeofuncSeedMissing(f"{os.path.basename(str(self.cur.get('code')))}: no '# geofunc-seed: <int>' "
                                         "line (geofunc's launcher writes it)")
            return super().run(path)

        def record(self, rec):
            rec = super().record(rec)
            if "ok" in rec:
                rec["seed_literal"] = self.seed
                if self.audit:
                    try:
                        rec["e4"] = module_audit(files_sha)
                    except Exception as e:  # noqa: BLE001
                        rec["e4"] = {"error": f"{type(e).__name__}: {e}"[:300]}
            return rec

    return PkgExt()


class GeofuncSeedMissing(Exception):
    pass


def main():
    argv = list(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if "USER" not in os.environ:
        print("geofunc_run: launch Blender with $USER set (any value, even empty); it is read at start-up, before "
              "Python, and changes geometry when absent", file=sys.stderr)
        sys.exit(EXIT_NO_USER)
    sys.dont_write_bytecode = True
    STARTUP.update(sys.modules)
    cut_sys_path()
    fix_env()
    audit = False
    if "--audit" in argv:
        i = argv.index("--audit")
        audit = argv[i + 1] == "1"
        del argv[i:i + 2]
    namespace = NAMESPACE_DEFAULT                   # the program namespace (strict unless told otherwise)
    if "--namespace" in argv:
        i = argv.index("--namespace")
        namespace = argv[i + 1] if i + 1 < len(argv) else ""
        del argv[i:i + 2]
        if namespace not in NAMESPACES:
            print(f"geofunc_run: --namespace {namespace!r}: one of {NAMESPACES}", file=sys.stderr)
            sys.exit(2)
    if "--extra-objects" in argv:                   # the optional add-on distribution's directory
        i = argv.index("--extra-objects")
        extra = os.path.abspath(argv[i + 1]) if i + 1 < len(argv) else ""
        del argv[i:i + 2]
        if not os.path.isfile(os.path.join(extra, ADDON, "__init__.py")):
            print(f"geofunc_run: --extra-objects {extra!r}: no {ADDON}/ there (the directory that holds it)",
                  file=sys.stderr)
            sys.exit(2)
        sys.path.insert(1, extra)                   # after PKG, before Blender's own entries
        EXTRA["dir"] = os.path.realpath(extra)
    mode = MODE_DEFAULT                             # exec or audit (the boolean audit)
    if "--mode" in argv:
        i = argv.index("--mode")
        mode = argv[i + 1] if i + 1 < len(argv) else ""
        del argv[i:i + 2]
        if mode not in MODES:
            print(f"geofunc_run: --mode {mode!r}: one of {MODES}", file=sys.stderr)
            sys.exit(2)
    single = None
    if argv[:1] == ["run"]:
        if len(argv) != 3:
            print("usage: blender -b --factory-startup -t 1 --python geofunc_run.py -- run <program.py> <out.glb>",
                  file=sys.stderr)
            sys.exit(2)
        import tempfile
        prog, glb = os.path.abspath(argv[1]), os.path.abspath(argv[2])
        if os.path.lexists(glb):
            os.remove(glb)                          # a stale output never stands in for this run's
        tmp = tempfile.mkdtemp(prefix="geofunc_run_", dir=os.path.dirname(glb))
        lst = os.path.join(tmp, "work.json")
        with open(lst, "w") as f:
            json.dump([{"id": os.path.splitext(os.path.basename(prog))[0], "code": prog, "glb": glb,
                        "seed_key": "geofunc-export"}], f)
        single = os.path.join(tmp, "status.jsonl")
        argv = ["--list", lst, "--status", single]
    if "--profile" in argv or "--mode" in argv:
        print(f"geofunc_run: --profile is fixed by the package ({PROFILE}); --mode is given once (exec | audit)",
              file=sys.stderr)
        sys.exit(2)
    sys.path.insert(0, os.path.join(PKG, "tools"))
    import exec_worker as EW
    EW.main(argv + ["--profile", PROFILE, "--mode", mode, "--namespace", namespace], ext=make_ext(EW, audit, mode))
    if single:
        rc = run_exit_code(single, glb)
        import shutil
        shutil.rmtree(os.path.dirname(single), ignore_errors=True)
        if rc:
            sys.exit(rc)


def run_exit_code(status_path, glb):
    """`run` mode: print the status line; 0 only when a status line says ok AND the GLB exists, else EXIT_RUN_FAILED
    (a refused (GeofuncSeedMissing) or failing program must not look like a success to a caller that trusts the code)"""
    ok = False
    try:
        with open(status_path) as f:
            for line in f:
                if '"ok"' not in line:
                    continue
                print("GEOFUNC_STATUS " + line.strip())
                try:
                    ok = json.loads(line).get("ok") is True
                except ValueError:
                    ok = False
    except OSError:
        ok = False
    if ok and os.path.isfile(glb) and os.path.getsize(glb) > 0:
        return 0
    print("geofunc_run: run failed (" + ("no GLB written" if ok else "status not ok") + ")", file=sys.stderr)
    return EXIT_RUN_FAILED


if __name__ == "__main__":
    main()
