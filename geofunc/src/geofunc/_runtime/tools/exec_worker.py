"""THE program executor: gf texts -> GLB, inside Blender 5.0.

    $BLENDER -b --factory-startup -t 1 --python geofunc_run.py -- --list W.json --status S.jsonl \\
        [--shard i --nshards n | --claims DIR] [--max-per-run k] [--namespace strict|permissive] [--dag-dir DIR]
        (+ --profile gf-1 --mode exec|audit, set by the runner)

Modes (exec_reset.MODES):

  exec          execute + export (the default).
  audit exec + the boolean
                audit: every gf.cut / hole / intersect / union call is recorded during the program (its call site
                and references to its operands and result: runtime.WORD_HOOK, nothing evaluated); after the export
                each recorded body operand and result is realised once and compared (signed volume, area): verdicts
                noop / identity / tiny / changed / empty ... (geofunc_rt/bool_audit.py), the events <word>:<verdict>
                in gf_rt.events / gf_deg and the result line's gf_audit (per call site: its verdict counts and
                `dead` = every execution a noop).  Off by default; the scorer never runs it.

Blender must run single-threaded (`-t 1`: element order depends on the thread count): the worker
exits 2 before touching anything otherwise.

Profile (select_profile): --profile, else registry.DEFAULT_PROFILE (gf-1); a name resolves by
geofunc_rt/exec_reset.resolve_profile (gf-1 and its alias gf; any other name exits 2).
The worker stops before its next program once its launching process is gone (driver_gone: a driver killed by SIGKILL).
"""
import argparse
import contextlib
import glob
import hashlib
import inspect
import io
import json
import os
import runpy
import shutil
import sys
import time
import traceback

VERSION = "exec_worker-2026-11-26a"
MODES = ("exec", "audit")   # = geofunc_rt/exec_reset.MODES (checked
#                                                                          at start)
# a reset that failed stops the worker before the program runs: one line in this file of the
# status directory, then this exit status (the launcher runs the program again in a fresh worker)
WORKER_EVENTS = "worker_events.jsonl"
EXIT_RESET_FAILED = 4
TRACEBACK_MAX = 3000                  # characters of a failed program's traceback kept in its status line

# the program being run: id / text / code / glb / flavour (wrappers and modes read it)
CUR = {"id": None, "text": None, "code": None, "glb": None, "flavour": None,
       "gf_rt": None}        # the runtime module main() imported (refusal notes)


def blender_t(argv=None):
    """the -t / --threads value Blender was launched with (None = Blender's default: every core of the node)"""
    argv = sys.argv if argv is None else argv
    argv = argv[:argv.index("--")] if "--" in argv else argv
    for j, a in enumerate(argv):
        if a in ("-t", "--threads") and j + 1 < len(argv):
            try:
                return int(argv[j + 1])
            except ValueError:
                return None
        if a.startswith("-t=") or a.startswith("--threads="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _blender_threads():
    """Blender's task-scheduler thread count of this process, recorded in every status line"""
    try:
        import bpy
        return int(bpy.context.scene.render.threads)
    except Exception:  # noqa: BLE001
        return None


def _err_chain(exc: BaseException) -> str:
    """Full cause chain, not just the outermost frame (procfunc splices its context into the SAME exception's message,
    so the defect sits at the TAIL of a long string; generous per-part budget)."""
    parts, e, seen = [], exc, set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        parts.append(f"{type(e).__name__}: {e}"[:1500])
        e = e.__cause__ or e.__context__
    return " <- ".join(parts)[:2000]


def _refusal_note(exc):
    """geofunc_rt.runtime.refusal_note(exc) -- the row note
    `refuse:<word>(<reason>)` of a refusal, None for an ordinary error -- when the gf runtime is loaded in this process
    (a gf / edge program built its namespace; a pf program never imports it: None); never raises"""
    rt = CUR["gf_rt"]                            # the worker's own runtime module
    f = getattr(rt, "refusal_note", None) if rt is not None else None
    if f is None:
        return None
    try:
        n = f(exc)
    except Exception:  # noqa: BLE001
        return None
    return n if isinstance(n, str) else None


def _dag_name(rid):
    return hashlib.sha1(rid.encode()).hexdigest()[:20]


def select_profile(arg_profile, edge_profile, X, env=None):
    """(profile, flavour) of this worker: --profile when given, else registry.DEFAULT_PROFILE
    (gf-1); the name resolves through geofunc_rt/exec_reset.resolve_profile (gf-1 or its alias gf; ValueError for
    anything else) and the flavour is 'gf'.  $GF_RT_PROFILE is not read (`env` is unused) and
    `edge_profile` names no flavour."""
    env = os.environ if env is None else env
    profile = X.resolve_profile(arg_profile)
    return profile, X.flavour_of(profile, edge_profile)


def driver_gone(ppid0):
    """True once the process that launched this worker has exited (the worker was re-parented): a driver killed with
    SIGKILL cannot stop its workers, so the worker stops itself before its
    next program instead of claiming / appending behind a resume"""
    return ppid0 > 1 and os.getppid() != ppid0


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="exec_worker.py")
    ap.add_argument("--list", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-per-run", type=int, default=150)
    ap.add_argument("--claims", default=None,
                    help="dynamic mode: claim each id via an O_EXCL file in this dir instead of a fixed shard")
    ap.add_argument("--profile", default=None,
                    help="executor profile: a registry.PROFILES name (gf-1, the only one) or its alias gf; "
                         "default registry.DEFAULT_PROFILE (the package runner passes gf-1)")
    ap.add_argument("--mode", default="exec", help=f"one of {MODES} (module doc)")
    ap.add_argument("--dag-dir", default=None, help="gf flavour: one DAG JSON per program here")
    ap.add_argument("--namespace", default="strict", choices=("strict", "permissive"),
                    help="the program's globals -- strict (registry.PROGRAM_NAMES, the default) or "
                         "permissive (every name the prelude binds: the evaluation of model predictions)")
    return ap.parse_args(argv)


def run_file(path, run_name="__main__"):
    """run one program file and bind its implicit entry (G1; the gf flavour): the base every run hook
    wraps"""
    ns = runpy.run_path(path, run_name=run_name)
    from geofunc_rt import exec_reset as X
    X.finish_program(ns, CUR["text"], CUR["flavour"], path)
    return ns


def gltf_export(meshes, glb):
    """the export of every executor: the selection = the program's result meshes, one GLB with glTF defaults"""
    import bpy
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True)


# ================================================================================================ extension points
class Ext:
    """The extension points of one worker process: a mode (AuditExt) or the package runner's PkgExt (geofunc_run.py;
    the old worker names' compatibility layers are gone ).  Every method has the plain exec
    behaviour."""
    any_threads = False      # an alias of a worker that accepted any -t (it says so on stderr)
    extra_pass = None        # det: 'kc' | 'all' (exec_reset.reset_program)

    def early(self, args):
        """after the core is selected (runtime.select_core), before the prelude is imported"""

    def setup(self, args, work):
        """the work list is read (absolute paths); before the sandbox confines the process"""

    def start(self, item):
        """the item's start line is written; before its reset"""

    def worker_reset(self):
        """steps 1-6 of the reset: geofunc_rt/exec_reset.worker_reset (the old worker alias
        whose importers could replace it is gone )"""
        from geofunc_rt import exec_reset as X
        return X.worker_reset()

    def after_reset(self, flavour):
        """after the whole reset (first program: the runtime / edge names are installed now)"""

    def run(self, path):
        """run the program file -> its namespace (run_file: the module + its implicit entry)"""
        return run_file(path)

    def export(self, meshes, item):
        gltf_export(meshes, item["glb"])

    def record(self, rec):
        """a status record before it is written (start lines included)"""
        return rec

    def dumps(self, rec):
        return json.dumps(rec)


# --------------------------------------------------------------------------- audit
class AuditExt(Ext):
    """audit (gf flavour): exec + the boolean audit of geofunc_rt/bool_audit.py.  The runtime's word front hands every
    gf.cut / hole / intersect / union call to bool_audit.note_call (runtime.WORD_HOOK: references, nothing evaluated
    while the program runs); after the export -- the GLB is written -- bool_audit.measure realises and compares; the
    result line gets gf_audit and the verdict events (gf_rt.events, gf_deg recounted by the registry's classes)."""

    def setup(self, args, work):
        from geofunc_rt import bool_audit
        from geofunc_rt import runtime
        self.BA = bool_audit
        runtime.WORD_HOOK = bool_audit.note_call

    def start(self, item):
        self.BA.begin()

    def run(self, path):
        self.BA.program_file(path, CUR["text"])
        return run_file(path)

    def export(self, meshes, item):
        gltf_export(meshes, item["glb"])
        self.BA.measure(meshes)           # after the export: what the GLB holds was decided before any realisation

    def record(self, rec):
        if isinstance(rec, dict) and "ok" in rec and rec.get("id") is not None and rec.get("id") == CUR["id"]:
            ga, events = self.BA.summary(bool(rec.get("ok")))
            rec["gf_audit"] = ga
            rt = rec.get("gf_rt")
            if isinstance(rt, dict) and events:
                ev = rt.setdefault("events", {})
                for k, n in events.items():
                    ev[k] = ev.get(k, 0) + n
                from geofunc_rt import registry as R
                rec["gf_deg"] = R.event_classes(ev)
        return rec


# ======================================================================================================== the worker
def main(argv=None, ext=None, any_threads=False):
    """run the worker (argv: the options after `--`; ext: the extension points -- geofunc_run.py passes its PkgExt,
    built on the --mode's class (Ext for exec, AuditExt for audit); there is no default (the
    direct launch is refused); any_threads: accept a Blender started without -t 1 -- the rule of the old worker
    aliases, which the runner never sets)"""
    ppid0 = os.getppid()                  # the launching driver (the sandbox launcher execs Blender in place)
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    if args.mode not in MODES:
        print(f"exec_worker: unknown --mode {args.mode!r} (modes: {MODES})", file=sys.stderr)
        sys.exit(2)
    ext = ext
    t = blender_t()
    if t != 1:
        if not (any_threads or ext.any_threads):
            print(f"exec_worker: Blender must run with -t 1 (got {t}): launch through geofunc.run_many",
                  file=sys.stderr)
            sys.exit(2)
        print(f"exec_worker: an old worker name launched without -t 1 (got {t}): element order and float-level "
              "results depend on the thread count; launch through geofunc.run_many", file=sys.stderr)

    repo = os.environ.get("REPO", os.getcwd())
    sys.path.insert(0, os.path.join(repo, "tools"))
    # the payload root ($REPO, else the cwd): the runtime's own modules (geofunc_rt.*) resolve from it
    sys.path.insert(0, repo)
    from geofunc_rt import registry as R  # noqa: F401  (imported here as before: the start-up import set is unchanged)
    from geofunc_rt import exec_reset as X
    try:
        profile, flavour = select_profile(args.profile, None, X)
    except ValueError as e:
        print(f"exec_worker: {e}", file=sys.stderr)
        sys.exit(2)
    why = X.check_mode(args.mode, flavour)
    if why:
        print(f"exec_worker: {why}", file=sys.stderr)
        sys.exit(2)
    why = X.check_mode_args(args.mode, flavour, {})
    if why:
        print(f"exec_worker: {why}", file=sys.stderr)
        sys.exit(2)
    bind_gf = True
    lift_words = X.lift_words_for(args.mode, None, False)
    CUR["flavour"] = flavour

    import bpy
    from geofunc_rt import runtime as _gf_rt
    _gf_rt.select_core(profile)
    CUR["gf_rt"] = _gf_rt
    # the runtime package's two name literals agree and the start-up modules come from
    # the payload root -- sys.modules reads only, after select_core (no new import, the import order unchanged)
    _pkg = _gf_rt.__name__.rpartition(".")[0]
    _nm = sys.modules.get(_pkg + "._names")
    _bad = [m for m in ("registry", "exec_reset", "runtime")
            if not os.path.realpath(getattr(sys.modules.get(_pkg + "." + m), "__file__", "") or "").startswith(
                os.path.realpath(repo) + os.sep)]
    if _nm is None or _nm.PKG != _pkg or getattr(R, "RUNTIME_PKG", None) != _pkg or _bad:
        print(f"exec_worker: a broken payload: runtime package {_pkg!r}, _names "
              f"{getattr(_nm, 'PKG', None)!r}, registry RUNTIME_PKG {getattr(R, 'RUNTIME_PKG', None)!r}, "
              f"modules outside {repo!r}: {_bad}", file=sys.stderr)
        sys.exit(2)
    ext.early(args)
    # the gf-1 profile imports no pf module -- its prelude is geofunc_rt/gf_ns.PRELUDE
    # (the pf prelude without the pf_* bindings), added by gf_ns.ensure_prelude (imported at the first program, as
    # before)
    namespace = args.namespace                   # the program namespace of this worker (strict / permissive)

    class prelude:  # noqa: N801  (the one name the loop below uses)
        @staticmethod
        def ensure_prelude(text):
            from geofunc_rt import gf_ns
            return gf_ns.ensure_prelude(text, namespace)
    work = json.loads(open(args.list).read())
    if any(w.get("record") for w in work):
        print("exec_worker: a work item asks for `record` (the random-draw recorder), which this runtime does not have",
              file=sys.stderr)
        sys.exit(2)
    if not args.claims:
        work = [w for i, w in enumerate(work) if i % args.nshards == args.shard]
    else:
        args.claims = os.path.abspath(args.claims)
    # paths are the caller's (relative to ITS cwd); the programs run elsewhere
    args.status = os.path.abspath(args.status)
    for w in work:
        for k in ("code", "glb", "record"):
            if w.get(k):
                w[k] = os.path.abspath(w[k])
    done, started = set(), set()
    if os.path.exists(args.status):
        for line in open(args.status):
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            (started if rec.get("phase") == "start" else done).add(rec["id"])
    out = open(args.status, "a")

    status_dir = os.path.dirname(os.path.abspath(args.status))
    dag_dir = args.dag_dir
    if flavour == "gf" and not dag_dir and os.environ.get("GF_RT_DAG", "0") == "1":
        dag_dir = os.path.join(status_dir, "dag")
    if dag_dir:
        dag_dir = os.path.abspath(dag_dir)
        os.makedirs(dag_dir, exist_ok=True)
    ext.setup(args, work)

    # confine before the first program: writes only where this worker's outputs go
    from geofunc_rt import sandbox
    outs = {status_dir}
    for w in work:
        for k in ("glb", "code", "record"):
            if w.get(k):
                outs.add(os.path.dirname(os.path.abspath(w[k])))
    if args.claims:
        outs.add(args.claims)
    if dag_dir and flavour == "gf":
        outs.add(dag_dir)
    for d in outs:
        os.makedirs(d, exist_ok=True)
    base = os.path.join(status_dir, ".exec_cwd", str(os.getpid()))
    os.makedirs(base, exist_ok=True)
    sandbox.confine(base, sorted(outs))
    # the system-call filter (geofunc_rt/seccomp.py) before the first program -- the
    # launcher's (geofunc/exec/sandbox.py installs it before Blender starts), else this process installs it itself on
    # every thread; "off" only when the caller ran without the sandbox.  Recorded in every result line (gf_seccomp).
    from geofunc_rt import seccomp as _seccomp
    seccomp_state = _seccomp.ensure()

    threads = _blender_threads()
    audit = os.environ.get("EXEC_RESET_AUDIT", "0") == "1"

    def emit(rec):
        if "ok" in rec:
            rec["threads"] = threads
            if rec.get("id") is not None and rec.get("id") == CUR["id"]:
                rec.update(X.status_fields(flavour))
                rec["gf_namespace"] = namespace
                rec["gf_seccomp"] = seccomp_state
                if audit:
                    rec["reset_audit"] = X.audit()
                if dag_dir and flavour == "gf":
                    try:
                        from geofunc_rt import runtime
                        with open(os.path.join(dag_dir, _dag_name(rec["id"]) + ".json"), "w") as f:
                            json.dump({"id": rec["id"], "dag": runtime.STATE.recorder.to_json(),
                                       "events": [list(e[:2]) + [repr(e[2])[:200]]
                                                  for e in runtime.STATE.recorder.events]}, f)
                    except Exception as e:  # noqa: BLE001
                        rec["gf_dag_error"] = f"{type(e).__name__}: {e}"[:200]
        rec = ext.record(rec)
        out.write(ext.dumps(rec) + "\n")
        out.flush()
        os.fsync(out.fileno())

    def claim(sid):
        """dynamic mode: True if this worker now owns `sid` (first to create DIR/<sid>)"""
        try:
            fd = os.open(os.path.join(args.claims, sid), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        except OSError:
            return False
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        return True

    for w in ([] if args.claims else work):   # crashed-mid-item casualties (static mode; the driver does it otherwise)
        if w["id"] in started and w["id"] not in done:
            emit({"id": w["id"], "ok": False, "error": "blender-crash"})
            done.add(w["id"])

    def reset_failed(w, exc, n_run, after):
        """the reset before program w failed -- record it apart from status.jsonl, stop this worker"""
        rec = {"event": "reset_failed", "id": w["id"], "pid": os.getpid(),
               "step": getattr(exc, "step", None) or type(exc).__name__, "error": _err_chain(exc),
               "after": after, "n_run": n_run, "time": round(time.time(), 3)}
        try:
            with open(os.path.join(status_dir, WORKER_EVENTS), "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass
        traceback.print_exc()
        print(f"exec_worker: the reset before {w['id']!r} failed (step {rec['step']}, after {after!r}): this process "
              "is not clean -- stopping; the program runs in a fresh worker", file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        shutil.rmtree(base, ignore_errors=True)
        os._exit(EXIT_RESET_FAILED)

    n_run = 0
    last_id = None                        # the program this worker ran last (worker_events: what made it dirty)
    for w in work:
        if w["id"] in done:
            continue
        if driver_gone(ppid0):
            print(f"exec_worker: the launching process {ppid0} is gone -- stopping before the next program",
                  file=sys.stderr)
            break
        if args.claims and not claim(w["id"]):
            continue
        # the process-level Python state an earlier program of this
        # worker changed (module attributes, sys.modules, numpy's error state, warnings filters, the environment, the
        # recursion limit, umask ...) back to its snapshot -- first, before any of this worker's own steps for the next
        # program (they use that state too: a umask of 0o777 left by a program made the program's directory below
        # unusable), and so before the reset and before GNIR_DEPS is written.  A failure is a failed reset.
        try:
            X.restore_process_state()
        except Exception as exc:  # noqa: BLE001
            reset_failed(w, exc, n_run, last_id)              # never returns
        CUR.update(id=w["id"], text=None, code=w.get("code"), glb=w.get("glb"))
        ext.start(w)
        t0 = time.time()
        # a fresh working dir per program: one program's files never meet the next
        item_dir = os.path.join(base, "item")
        shutil.rmtree(item_dir, ignore_errors=True)
        sandbox.enter(item_dir)
        # the WHOLE reset -- the scene, the
        # registries, the seeding (and the runner's literal seed: ext.after_reset) and the runtime's per-program state
        # (X.reset_state, the first half of begin_program) -- runs BEFORE the program's start line, and a failure is never
        # swallowed: the program does not run in this process.  The worker records it in <status dir>/worker_events.jsonl
        # (no new line kind in status.jsonl: its readers take any non-start line as a result) and exits with
        # EXIT_RESET_FAILED; the claim it holds goes back to the pool and a fresh worker runs the program.
        try:
            X.reset_program(w.get("seed_key") or w["id"], flavour, profile=profile, edge_profile=None,
                            bind_gf=bind_gf, lift_words=lift_words, extra_pass=ext.extra_pass,
                            worker_clear=ext.worker_reset)
            ext.after_reset(flavour)
            X.reset_state(flavour)
            if n_run == 0:
                # the snapshot: once the first reset is complete (`gf` is a builtin only from gf_exec.install on)
                X.snapshot_process_state()
        except Exception as exc:  # noqa: BLE001
            reset_failed(w, exc, n_run, last_id)              # never returns
        if args.claims:
            emit({"id": w["id"], "phase": "start", "pid": os.getpid()})
        else:
            emit({"id": w["id"], "phase": "start"})
        buf = io.StringIO()
        try:
            src = open(w["code"]).read()
            CUR["text"] = src
            X.begin_program(src, flavour, reset_done=True)
            # the runtime prelude (targets are trained without the import header): gf_ns.ensure_prelude
            run_text = prelude.ensure_prelude(src)
            # run a copy two levels below the program's fresh dir: scraped scripts also write relative to their own
            # file (`dirname(__file__)/../../public/...`), which must stay inside the sandbox as well
            run_dir = os.path.join(item_dir, "src", "code")
            os.makedirs(run_dir, exist_ok=True)
            run_path = os.path.join(run_dir, os.path.basename(w["code"]))
            with open(run_path, "w") as f:
                f.write(run_text)
            recorder = None
            try:
                with contextlib.redirect_stdout(buf):
                    os.environ["GNIR_DEPS"] = json.dumps(w.get("deps") or {})
                    ns = ext.run(run_path)
            finally:
                if recorder is not None:
                    recorder.uninstall()
                    recorder.dump(w["record"])
            # Export the PROGRAM'S RESULT, not every mesh in the scene (a transpiled object's base mesh survives
            # beside the result); the whole scene only when no result object is found
            results = []
            for k, v in (ns or {}).items():
                if not k.endswith("_result"):
                    continue
                for cand in (v if isinstance(v, (list, tuple)) else [v]):
                    item = getattr(cand, "item", None)
                    try:
                        obj = item() if callable(item) else None
                    except Exception:  # noqa: BLE001
                        obj = None
                    if obj is not None and getattr(obj, "type", "") == "MESH":
                        results.append(obj)
            if results:
                meshes = []
                for ro in results:
                    for o in [ro] + list(ro.children_recursive):
                        if o.type == "MESH" and o not in meshes:
                            meshes.append(o)
            else:
                meshes = [o for o in bpy.data.objects if o.type == "MESH"]
            # a program that builds its own collection and never links it under the scene leaves its meshes outside
            # the view layer (select_set raises): link the strays before exporting
            scene_coll = bpy.context.scene.collection
            for o in meshes:
                if o.name not in bpy.context.scene.objects:
                    try:
                        scene_coll.objects.link(o)
                    except Exception:  # noqa: BLE001
                        pass
            nv = sum(len(o.data.vertices) for o in meshes)
            # what was exported -- the program's result ("result") or, without one, every mesh of the scene
            # ("scene"); and its face count (read before the export, like n_verts)
            nf = sum(len(o.data.polygons) for o in meshes)
            export = "result" if results else "scene"
            # empty = NO FACE (was: no vertex) -- the core's one-vertex stand-in
            # for an empty result, a curve or an edges-only mesh export no triangle: not a result
            if not meshes or nf == 0:
                emit({"id": w["id"], "ok": False, "error": "empty-geometry",
                      "dt": round(time.time() - t0, 2), "n_verts": nv, "n_faces": nf, "export": export})
            else:
                ext.export(meshes, w)
                emit({"id": w["id"], "ok": os.path.exists(w["glb"]),
                      "n_verts": nv, "n_faces": nf, "n_objects": len(meshes), "export": export,
                      "dt": round(time.time() - t0, 2)})
        except BaseException as exc:  # noqa: BLE001
            rec = {"id": w["id"], "ok": False, "dt": round(time.time() - t0, 2), "error": _err_chain(exc)}
            note = _refusal_note(exc)
            if note is not None:
                rec["note"] = note
            # the traceback travels with the result (its tail: the frames nearest the failure), so it
            # survives wherever the status record goes -- a geofunc.run removes its directory and worker log
            rec["traceback"] = traceback.format_exc()[-TRACEBACK_MAX:]
            emit(rec)
            traceback.print_exc()
        try:
            os.chdir(base)
        except OSError:
            pass
        shutil.rmtree(item_dir, ignore_errors=True)
        n_run += 1
        last_id = w["id"]
        if args.max_per_run and n_run >= args.max_per_run:
            break
    shutil.rmtree(base, ignore_errors=True)
    print(f"PFEXEC_DONE ran {n_run}")


if __name__ == "__main__":
    # the payload's worker is started by the package runner only
    # (geofunc_run.py calls main(argv, ext=PkgExt())); a direct launch has no extension: refused, exit 2
    print("exec_worker: start programs through geofunc_run (the package runner); a direct launch is refused",
          file=sys.stderr)
    sys.exit(2)
