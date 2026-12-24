# SPDX-License-Identifier: Apache-2.0
"""Run GeoFunc programs in sandboxed Blender workers.

    run(program, out, ...)           one program -> one GLB (a Blender process and a directory of its own)
    run_many(items, out_dir, ...)    many programs: a pool of workers, or (isolate=True) one process each; resumable

A worker is one Blender process:

    <launcher (exec/sandbox.py): resource limits, Landlock writes and reads, the seccomp filter>
    <blender> -b --factory-startup -t 1 --python <runtime>/geofunc_run.py --
        --list .../work.json --status .../status.jsonl --claims .../claims --max-per-run 150

started with a cleared environment (HOME, PATH, USER, TMPDIR, one OpenMP / BLAS thread).  <blender> is the runtime
(exec/runtimes.py): the Blender 5.0.1 binary by default (profile gf-1), or -- ``runtime="bpy"`` -- the bpy runtime's
Python started through the payload's bpy_blender.py (``<python> -s -B <runtime>/bpy_blender.py``, profile gf-1-bpy52),
whose workers also get ``$GEOFUNC_CPU``: the one CPU a worker binds itself to, a different one for every live bpy
worker of every concurrent call while the caller's CPUs last (_Cpus).  A worker takes the next
unclaimed program of its list (it claims an id by creating the file ``claims/<id>``), appends a start line and then a
result line to its status file and exits after `per_worker` programs (150).

Two schedules:

  hang     a program still running `timeout` seconds after ITS OWN start: its worker is killed, the program is booked
           ``hang: no result within <timeout>s``, a fresh worker starts.
  crash    a worker that dies inside a program books it ``blender-crash``; programs it had claimed but not started go
           back to the pool.
  idle     `idle_limit` workers in a row that end without claiming anything, while programs remain, abort the run
           (WorkerError): the worker cannot run here.  A worker that never writes a start line is killed after
           max(300 s, timeout) and counts the same.
  reset    a worker whose per-program reset failed records it in ``worker_events.jsonl`` and exits before the program's
           start line; the program goes back to the pool and a fresh worker runs it.  RESET_RETRIES failures of one
           program, or RESET_LIMIT in a row without a finished program, abort the run (WorkerError).  A worker that
           holds a claim and writes no start line for max(300 s, timeout) (a reset that hangs) is killed the same way.

The driver kills every worker it started when it leaves -- normally, on an exception, on Ctrl-C and on SIGTERM /
SIGHUP -- so no Blender outlives its driver; a worker whose driver was killed outright stops before its next program.
It never follows a link a program planted in the output directory (exec/safeio.py), and a result counts only when its
GLB is a regular file with one link below the output directory.

Output directory of ``run_many``: ``code/`` (the program files), ``status.jsonl`` (append-only), ``work.json``,
``items.json`` (what every id was run from), ``runtime.json`` (the stamp: runtime hash, runtime and profile, Blender,
geofunc version, sandbox, schedule), ``worker.log``, ``worker_events.jsonl``, and the workers' scratch (``cwd/``,
``.exec_cwd/``; isolate: ``items/`` while programs run).  A second call with the same directory runs only the programs
that have no result yet; it refuses a directory written by another runtime hash, profile, program namespace or
schedule, or an id whose program text or seed changed since its result was written.

The program namespace: ``strict=True`` (the default) gives a program the language's names only
(``gf math np random itertools mathutils Vector Matrix Euler bmesh``); ``strict=False`` (permissive) every name the
runtime's prelude binds (``bpy``, ``numpy``, ``functools`` ...): for evaluating model predictions.  ``extra_objects=``
is accepted and ignored: since geofunc 1.0.2 no route needs Blender's former curve add-on.

Standard library only.  Never imports bpy.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import warnings
from pathlib import Path

from .. import payload
from . import blender as _blender
from . import runtimes as _runtimes
from . import safeio as _io
from . import sandbox as _sandbox
from .program import export_text, read_program, resolve_seed, work_id

THREADS = 1                 # Blender -t 1: element order and float-level results depend on the thread count
CPU_ENV = "GEOFUNC_CPU"     # the CPU a bpy worker binds itself to (the payload's bpy_blender.py)
CPU_LOCKS = "geofunc-cpus"  # below /dev/shm (else the temporary directory): one lock file per CPU (_Cpus)
MAX_PER_RUN = 150           # programs per worker process
FSIZE_GB = 8                # the largest file a program may write
STAMP = "runtime.json"
STARTUP_MIN = 300.0         # a worker without a start line is stuck after max(this, timeout) seconds
POLL = 1.0                  # seconds between two looks at the status file and the workers
WORKER_EVENTS = "worker_events.jsonl"   # the runtime's worker writes a failed reset here (tools/exec_worker.py)
RESET_RETRIES = 3           # reset failures before one program that abort the run
RESET_LIMIT = 4             # reset failures in a row (no program finished in between) that abort the run
NAMESPACES = ("strict", "permissive")
MODES = ("exec", "audit")
READ_PATHS_ENV = "GEOFUNC_READ_PATHS"   # more directories a worker may read (os.pathsep-separated; a wrapper's)
EXIT_GRACE = 30.0           # isolate: seconds a worker may take to exit after its result line
SECCOMP_POLICY = "default"  # the launcher's --seccomp (tests set a policy / SECCOMP_MODE "kill" for a diagnostic)
SECCOMP_MODE = "errno"
SCRATCH = ".exec_cwd"       # the runtime's worker keeps its per-process scratch here, beside its status file


class WorkerError(RuntimeError):
    """The workers cannot run here (they end, or hang, before taking a program)."""


# ============================================================================== command and environment
def worker_cmd(blender, runner, list_path, status_path, claims, max_per_run=MAX_PER_RUN, namespace="strict",
               extra_objects=None, mode="exec") -> list:
    """The Blender command of one worker (before the sandbox launcher).  `blender`: the Blender binary (a path, as in
    geofunc 1.0.2) or a runtime (exec/runtimes.Runtime: the bpy runtime starts through the payload's bpy_blender.py).
    ``extra_objects`` is accepted and ignored (geofunc 1.0.1: the curve add-on's directory)."""
    if namespace not in NAMESPACES:
        raise ValueError(f"program namespace {namespace!r}: one of {NAMESPACES}")
    if mode not in MODES:
        raise ValueError(f"worker mode {mode!r}: one of {MODES}")
    head = blender.command() if isinstance(blender, _runtimes.Runtime) else [str(blender)]
    cmd = head + ["-b", "--factory-startup", "-t", str(THREADS), "--python", str(runner), "--",
           "--list", str(list_path), "--status", str(status_path), "--claims", str(claims),
           "--max-per-run", str(max_per_run), "--namespace", namespace]
    if mode != "exec":
        cmd += ["--mode", mode]
    return cmd


def worker_env(out_dir, env=None) -> dict:
    """The environment of a worker: cleared except HOME (an empty directory below out_dir), PATH,
    USER and the caller's TMPDIR, then the runtime's location and one OpenMP / OpenBLAS / MKL
    thread.  USER must be set when Blender starts: Blender reads it before any Python runs and
    geometry depends on it being there; the runner refuses to start without it.  (The launcher then points HOME and
    TMPDIR into the worker's own directory.)"""
    home = Path(out_dir) / "home"
    home.mkdir(parents=True, exist_ok=True)
    out = _blender.clear_env(home, env)
    out["REPO"] = payload.root()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        out[k] = str(THREADS)
    return out


def launch(cmd, out_dir, *, mem_gb=16, fsize_gb=FSIZE_GB, sandbox=True, workdir=None, writable=None, readable=(),
           reads="restrict") -> list:
    """`cmd` behind the sandbox launcher: confined to `writable` (default: out_dir) with the scratch `workdir` (default
    out_dir/cwd), reads restricted to `readable` + the system (reads="all": not restricted), the seccomp filter, core
    dumps off, memory / file caps.  sandbox=False: the redirects and limits only."""
    out_dir = Path(out_dir)
    return _sandbox.launch_cmd(cmd, workdir=workdir or out_dir / "cwd",
                               writable=[out_dir] if writable is None else writable, mem_gb=mem_gb, fsize_gb=fsize_gb,
                               landlock="require" if sandbox else "off", readable=readable,
                               reads=reads if sandbox else "all",
                               seccomp=SECCOMP_POLICY if sandbox else "off",
                               seccomp_mode=SECCOMP_MODE if sandbox else "errno")


def _policy():
    """the seccomp policy the launcher installs (the payload's DEFAULT_POLICY unless a test set one)"""
    if SECCOMP_POLICY != "default":
        return SECCOMP_POLICY
    try:
        return _sandbox.seccomp_module().DEFAULT_POLICY
    except _sandbox.SandboxUnavailable:
        return None


def stamp(blender, *, sandbox=True, per_worker=MAX_PER_RUN, namespace="strict", extra=None, isolate=False,
          reads="restrict", mode="exec") -> dict:
    """What runs: written to out_dir/runtime.json by every run_many call.  `blender`: the Blender binary (a path:
    the default runtime) or a runtime (exec/runtimes.Runtime) -- its ``runtime`` and ``profile`` (gf-1 for the binary,
    gf-1-bpy52 for the bpy runtime, with its Python, numpy, allocator, directory and lock).  ``extra`` is accepted and
    ignored (geofunc 1.0.1: the curve add-on found by geofunc.extra.find)."""
    from .. import __version__, LANGUAGE
    man = payload.manifest()
    rt = blender if isinstance(blender, _runtimes.Runtime) else \
        _runtimes.Runtime("binary", os.fspath(blender), "argument", _blender.probe(blender))
    sb = {"launcher": bool(sandbox), "landlock_abi": _sandbox.landlock_abi()}
    if sandbox:
        sb.update(reads="allow-list" if reads == "restrict" else "all",
                  seccomp=(f"{_policy()}:{SECCOMP_MODE}" if SECCOMP_MODE != "errno" else _policy()),
                  dev="device files")
    out = {"geofunc": __version__, "language": LANGUAGE, "profile": rt.profile,
           "runtime_sha256": man["runtime_sha256"], "package_sha256": man["package_sha256"],
           "runtime_tag": payload.tag(man, profile=rt.profile), "registry_version": man.get("registry_version"),
           "worker": payload.RUNNER, "threads": THREADS, "per_worker": 1 if isolate else per_worker,
           "isolate": bool(isolate), "namespace": namespace, "mode": mode}
    out.update(rt.stamp())
    out["sandbox"] = sb
    return out


class _Cpus:
    """One CPU for every live worker of the bpy runtime, spread over the caller's CPUs across every concurrent call:
    run() / run_many() calls in threads of this process and in other processes of this user on this machine.  A worker
    takes the first of the caller's CPUs that no live bpy worker of this process holds and whose lock
    file no other process holds (an flock taken without waiting and kept by this process while the worker lives:
    released by the kernel if this process dies); when every CPU is taken, the one this process uses least.  The worker
    binds itself to its CPU before Blender starts (bpy_blender.py, $GEOFUNC_CPU): one CPU keeps Blender's task scheduler
    at one thread.  Workers of the binary runtime are not bound (Blender's -t 1, as in geofunc 1.0.2)."""

    def __init__(self):
        self._mu = threading.Lock()
        self._use = collections.Counter()
        self._dir = None

    def _lock_dir(self):
        """the per-user directory of the lock files (None: no cross-process spreading here)"""
        if self._dir is None:
            self._dir = ""
            for base in ("/dev/shm", tempfile.gettempdir()):
                d = os.path.join(base, f"{CPU_LOCKS}-{os.getuid()}")
                try:
                    os.makedirs(d, mode=0o700, exist_ok=True)
                    st = os.lstat(d)
                    import stat as _st
                    if _st.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077:
                        self._dir = d
                        break
                except OSError:
                    continue
        return self._dir or None

    def _flock(self, cpu):
        d = self._lock_dir()
        if d is None:
            return None
        try:
            import fcntl
            fd = os.open(os.path.join(d, f"cpu{cpu}.lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except (ImportError, OSError):
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            os.close(fd)
            return None

    def take(self, cpus):
        """-> (cpu, lock fd or None) for a new worker; release() gives it back"""
        with self._mu:
            for c in cpus:
                if not self._use[c]:
                    fd = self._flock(c)
                    if fd is not None:
                        self._use[c] += 1
                        return c, fd
            c = min(cpus, key=lambda x: (self._use[x], x))
            self._use[c] += 1
            return c, None

    def release(self, cpu, fd):
        with self._mu:
            self._use[cpu] -= 1
            if self._use[cpu] <= 0:
                del self._use[cpu]
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass


_CPUS = _Cpus()


# ======================================================================================== status file
def _parse_lines(chunk):
    for line in chunk.splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(rec, dict):
            yield rec


def read_status(path):
    """(started ids, id -> terminal record) of a status file (torn last lines skipped; a status file that is not a
    regular file -- a program replaced it -- is refused: UnsafePath)"""
    started, final = set(), {}
    try:
        data = _io.read_from(path, 0, limit=1 << 40)
    except FileNotFoundError:
        return started, final
    for rec in _parse_lines(data):
        if rec.get("phase") == "start":
            started.add(rec.get("id"))
        elif "ok" in rec:
            final[rec.get("id")] = rec
    return started, final


def _kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    try:
        p.wait(timeout=30)
    except Exception:  # noqa: BLE001
        pass


class DriverSignal(SystemExit):
    """Raised in the driver's thread by the SIGTERM / SIGHUP handler it installs (exit status 128 + signal)."""


def _on_signal(signum, frame):  # noqa: ARG001
    raise DriverSignal(128 + signum)


def _trap_signals():
    """SIGTERM / SIGHUP -> DriverSignal while a run is on, so its finally kills the workers.  Only
    signals whose handler is the default action and only in the main thread."""
    saved = {}
    if threading.current_thread() is not threading.main_thread():
        return saved
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            if signal.getsignal(sig) == signal.SIG_DFL:
                saved[sig] = signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass
    return saved


def _restore_signals(saved):
    for sig, h in saved.items():
        try:
            signal.signal(sig, h)
        except (ValueError, OSError):
            pass


def _tail(path, n=12, size=6000) -> str:
    try:
        return "\n".join(_io.read_text(path, limit=size).splitlines()[-n:])
    except OSError:
        return ""


def _read_claim(c):
    """the pid text of a claim file (a regular file of a few bytes), else None"""
    try:
        return _io.read_text(c, limit=64).strip()
    except OSError:
        return None


def _new_lines(path, pos):
    """(records appended to a status / events file since offset pos, the new offset); complete lines only"""
    try:
        chunk = _io.read_from(path, pos)
    except FileNotFoundError:
        return [], pos
    cut = chunk.rfind(b"\n") + 1
    return list(_parse_lines(chunk[:cut])), pos + cut


# ================================================================================ the pooled scheduler
def _tagged(rec, profile):
    """a status line the launcher writes, with the run's profile when it is the bpy runtime's (``gf_profile``)"""
    if profile and "ok" in rec:
        rec.setdefault("gf_profile", profile)
    return rec


def _run_dynamic(ids, out_dir, status, popen, nworkers, timeout, idle_limit, log, profile=None):
    claims = out_dir / "claims"
    started0, final0 = read_status(status)
    finished = set(final0) & ids
    for sid in sorted((started0 & ids) - finished):      # a previous run's started-but-unfinished ids: worker gone
        _io.append_line(status, json.dumps(_tagged({"id": sid, "ok": False, "error": "blender-crash"}, profile)))
        finished.add(sid)
    _io.fresh_dir(claims)
    workers, dying, running = {}, [], {}  # pid -> Popen; killed Popens to reap; id -> (worker pid, start time)
    born = {}                             # pid -> start time of a worker that has not started a program yet
    pos = os.lstat(status).st_size if os.path.lexists(status) else 0
    n_spawned = n_hung = 0
    # idle guard: a worker that cannot run ends without claiming anything and would be restarted forever.
    # Legitimate idle exits (a new worker outraced to the last unclaimed programs) number at most nworkers
    # between two claims, so after idle_limit consecutive workers that ended without a claim -- with no
    # program started meanwhile -- the run is aborted.
    idle_limit = idle_limit or max(8, 2 * nworkers)
    startup = max(STARTUP_MIN, float(timeout))
    n_idle, worked = 0, set()
    # reset failures (the worker's worker_events.jsonl; only lines this call adds): per program, and in a row
    wev = out_dir / WORKER_EVENTS
    wpos = os.lstat(wev).st_size if os.path.lexists(wev) else 0
    resets = collections.Counter()
    in_a_row = 0
    last_reset = {}

    def reset_failure(sid, what):
        """one more failed (or hung) reset before program `sid`; abort when it is systematic"""
        nonlocal in_a_row
        resets[sid] += 1
        in_a_row += 1
        last_reset["what"] = what
        log(f"exec: the reset before {sid} failed ({what}): it runs again in a fresh worker")
        if resets[sid] >= RESET_RETRIES or in_a_row >= RESET_LIMIT:
            stop_all()
            raise WorkerError(f"the runtime's per-program reset failed {resets[sid]} time(s) before {sid!r} and "
                              f"{in_a_row} time(s) in a row ({what}): the failure is systematic, not left behind by "
                              f"one program.  {WORKER_EVENTS} and the last lines of {out_dir / 'worker.log'}:\n"
                              + _tail(out_dir / "worker.log"))

    def spawn():
        nonlocal n_spawned
        p = popen(claims)
        workers[p.pid] = p
        born[p.pid] = time.time()
        n_spawned += 1

    def owner(pid):
        """the worker (its launcher's pid = the process group) a status line's pid belongs to"""
        if pid in workers or pid is None:
            return pid
        try:
            sid = os.getsid(pid)          # a Blender behind a wrapper that did not exec: same session
        except (OSError, TypeError):
            return pid
        return sid if sid in workers else pid

    def record(sid, error):
        _io.append_line(status, json.dumps(_tagged({"id": sid, "ok": False, "error": error}, profile)))
        finished.add(sid)
        running.pop(sid, None)

    def stop_all():
        for p in list(workers.values()) + dying:
            _kill(p)
        _io.remove_tree(claims)

    def claim_files():
        try:
            return list(claims.iterdir())
        except OSError:
            return []

    log(f"exec: {len(ids - finished)} programs, {nworkers} workers, {timeout:.0f}s per program")
    t_start = last_note = time.time()
    while ids - finished:
        # exits first, status second: a worker fsyncs every line before it exits, so its last result is in
        # the file by the time its exit is seen -- the other order could book a finished program as a crash
        ended = [pid for pid, p in workers.items() if p.poll() is not None]
        recs, pos = _new_lines(status, pos)
        for rec in recs:
            sid = rec.get("id")
            if rec.get("phase") == "start" and rec.get("pid") is not None:
                pid = owner(rec["pid"])
                worked.add(pid)
                born.pop(pid, None)
                n_idle = 0
            if sid not in ids or sid in finished:
                continue
            if rec.get("phase") == "start":
                running[sid] = (owner(rec.get("pid")), time.time())
            elif "ok" in rec:
                finished.add(sid)
                running.pop(sid, None)
                in_a_row = 0
        evs, wpos = _new_lines(wev, wpos)       # a worker stopped before a program: its reset failed
        for ev in evs:
            if ev.get("event") == "reset_failed" and ev.get("id") in ids:
                reset_failure(ev["id"], f"step {ev.get('step')}: {str(ev.get('error'))[:300]}; after "
                                        f"{ev.get('after')!r} in worker {ev.get('pid')}")
        now = time.time()
        for sid, (pid, t0) in list(running.items()):      # past its own timeout: a hang
            if now - t0 > timeout:
                p = workers.pop(pid, None)
                if p is not None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        p.kill()
                    dying.append(p)
                record(sid, f"hang: no result within {timeout:.0f}s")
                n_hung += 1
        for pid, t0 in list(born.items()):                # alive, but no program started: stuck at start-up
            if pid in workers and pid not in ended and now - t0 > startup:
                p = workers.pop(pid)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    p.kill()
                dying.append(p)
                born.pop(pid, None)
                n_idle += 1
                log(f"exec: a worker started no program within {startup:.0f}s: killed")
        dying = [p for p in dying if p.poll() is None]
        for pid in ended:                                 # workers that ended
            if workers.pop(pid, None) is None:
                continue
            born.pop(pid, None)
            had = pid in worked                   # it started a program (status), or claimed one (below)
            for sid, (q, _) in list(running.items()):
                if q == pid:
                    record(sid, "blender-crash")
                    had = True
            for c in claim_files():
                if c.name not in finished and c.name not in running:
                    if _read_claim(c) == str(pid):
                        try:
                            c.unlink()
                        except OSError:
                            pass
                        had = True
            n_idle = 0 if had else n_idle + 1
        for c in claim_files():                           # a claim no live worker holds goes back to the pool
            if c.name in finished or c.name in running:
                continue
            try:
                txt, age = _read_claim(c), now - c.lstat().st_mtime
                if txt is None:                           # not a claim file the workers write: removed
                    c.unlink()
                    continue
                pid = owner(int(txt)) if txt.isdigit() else None
                if (pid not in workers) if txt.isdigit() else age > 60:
                    c.unlink()
                elif pid in workers and pid not in born and age > startup:
                    # a worker that claimed a program and wrote no start line for this long: its reset hangs
                    p = workers.pop(pid)
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        p.kill()
                    dying.append(p)
                    c.unlink()
                    reset_failure(c.name, f"no start line {age:.0f}s after the claim: the reset hangs; worker killed")
            except (OSError, ValueError):
                pass
        claimed = {c.name for c in claim_files()}
        todo = len(ids - finished - claimed)
        if n_idle >= idle_limit and todo:
            stop_all()
            raise WorkerError(f"{n_idle} workers in a row ended without taking a program while {todo} remain: "
                              "the worker cannot run here (`geofunc doctor` checks the Blender binary and the "
                              "runtime).  Last lines of " + str(out_dir / "worker.log") + ":\n"
                              + _tail(out_dir / "worker.log"))
        while todo > 0 and len(workers) < nworkers:     # keep the pool full while unclaimed work remains
            spawn()
            todo -= 1
        if now - last_note > 60:
            log(f"exec: {len(finished)}/{len(ids)} done, {len(running)} running, "
                f"{len(workers)} workers, {n_hung} hung, {now - t_start:.0f}s")
            last_note = now
        time.sleep(POLL)
    for p in list(workers.values()):     # all programs done: the rest find nothing left and exit
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        _kill(p)                         # its process group too: nothing of a worker outlives the call
    _io.remove_tree(claims)
    log(f"exec: done in {time.time() - t_start:.0f}s, {n_spawned} workers started, {n_hung} hung"
        + (f", {sum(resets.values())} failed reset(s) rerun in fresh workers" if resets else ""))
    return resets


# ================================================================================ the isolated scheduler
ITEMS = "items"
ITEM_GLB = "out.glb"


class _Item:
    """one program of an isolated run: its directory, its process, what its status file said"""

    def __init__(self, w, out_dir):
        self.w = w
        self.dir = out_dir / ITEMS / w["wid"]
        self.p = None
        self.pos = 0
        self.wpos = 0
        self.t_spawn = None
        self.t_start = None
        self.start_rec = None
        self.result = None
        self.t_result = None

    @property
    def status(self):
        return self.dir / "status.jsonl"

    @property
    def glb(self):
        return self.dir / "glb" / ITEM_GLB

    def prepare(self, out_dir):
        """a fresh directory for one attempt (its scratch cwd/ is kept across attempts of the same call)"""
        _io.real_dirs(out_dir, self.dir)
        for sub in ("claims", "glb", "code", SCRATCH):
            _io.fresh_dir(self.dir / sub)
        _io.real_dirs(out_dir, self.dir / "cwd")
        for f in ("status.jsonl", WORKER_EVENTS, "work.json"):
            _io.remove_tree(self.dir / f)
            _io.touch(self.dir / f)
        code = self.dir / "code" / f"{self.w['wid']}.py"
        _io.write_text(code, self.w["text"])
        _io.write_text(self.dir / "work.json", json.dumps([{"id": self.w["wid"], "code": str(code),
                                                              "glb": str(self.glb)}]))
        self.pos = self.wpos = 0
        self.t_start = self.start_rec = self.result = self.t_result = None


def _run_isolated(work, out_dir, status, popen_item, nworkers, timeout, idle_limit, log, profile=None):
    """isolate=True: every program in a Blender process and a directory of its own (module doc).  -> resets"""
    ids = {w["wid"] for w in work}
    started0, final0 = read_status(status)
    finished = set(final0) & ids
    for sid in sorted((started0 & ids) - finished):      # a previous run's started-but-unfinished ids: worker gone
        _io.append_line(status, json.dumps(_tagged({"id": sid, "ok": False, "error": "blender-crash"}, profile)))
        finished.add(sid)
    _io.real_dirs(out_dir, out_dir / ITEMS)
    queue = collections.deque(w for w in work if w["wid"] not in finished)
    running = {}                                          # wid -> _Item
    idle_limit = idle_limit or max(8, 2 * nworkers)
    startup = max(STARTUP_MIN, float(timeout))
    n_idle = n_spawned = n_hung = 0
    resets = collections.Counter()
    in_a_row = 0

    def stop_all():
        for it in running.values():
            if it.p is not None:
                _kill(it.p)

    def reset_failure(sid, what):
        nonlocal in_a_row
        resets[sid] += 1
        in_a_row += 1
        log(f"exec: the reset before {sid} failed ({what}): it runs again in a fresh worker")
        if resets[sid] >= RESET_RETRIES or in_a_row >= RESET_LIMIT:
            stop_all()
            raise WorkerError(f"the runtime's per-program reset failed {resets[sid]} time(s) before {sid!r} and "
                              f"{in_a_row} time(s) in a row ({what}): the failure is systematic, not left behind by "
                              f"one program.  The last lines of {out_dir / 'worker.log'}:\n"
                              + _tail(out_dir / "worker.log"))

    def finish(it, rec):
        """the program's record (the worker's own line, or the driver's verdict): its GLB moved to the caller's path,
        the lines appended to the call's status file, the directory removed"""
        nonlocal in_a_row
        rec = _tagged(dict(rec, id=it.w["wid"]), profile)
        if rec.get("ok"):
            why = _io.regular_file(it.glb, it.dir)
            if why is None:
                dst = it.w["glb"]
                _io.real_dirs(out_dir, os.path.dirname(dst))
                _io.remove_tree(dst)
                os.replace(it.glb, dst)
            else:
                rec.update(ok=False, error=f"glb: {why}")
        if it.start_rec is not None:
            _io.append_line(status, json.dumps(dict(it.start_rec, id=it.w["wid"])))
        _io.append_line(status, json.dumps(rec))
        finished.add(it.w["wid"])
        in_a_row = 0
        _io.remove_tree(it.dir)

    def end_process(it):
        if it.p is not None:
            _kill(it.p)                    # the process group: nothing of the program outlives its result
            it.p = None

    log(f"exec: {len(queue)} programs, one process each, {nworkers} at a time, {timeout:.0f}s per program")
    t_start = last_note = time.time()
    while queue or running:
        while queue and len(running) < nworkers:
            w = queue.popleft()
            it = _Item(w, out_dir)
            it.prepare(out_dir)
            it.p = popen_item(it)
            it.t_spawn = time.time()
            running[w["wid"]] = it
            n_spawned += 1
        now = time.time()
        for wid, it in list(running.items()):
            exited = it.p.poll() is not None
            try:
                recs, it.pos = _new_lines(it.status, it.pos)
            except OSError as e:            # the program replaced its own status file: its result is void
                recs = []
                it.result = {"ok": False, "error": f"status file: {e}"}
            for rec in recs:
                if rec.get("id") != wid:
                    continue                # only this program's own lines count
                if rec.get("phase") == "start" and it.start_rec is None:
                    it.start_rec, it.t_start = rec, now
                    n_idle = 0
                elif "ok" in rec and it.result is None and it.start_rec is not None:
                    it.result, it.t_result = rec, now
            if it.result is not None:
                if exited or now - it.t_result > EXIT_GRACE:
                    end_process(it)
                    del running[wid]
                    finish(it, it.result)
                continue
            if it.t_start is not None and now - it.t_start > timeout:          # a hang
                end_process(it)
                del running[wid]
                n_hung += 1
                finish(it, {"ok": False, "error": f"hang: no result within {timeout:.0f}s"})
                continue
            if exited:
                end_process(it)
                del running[wid]
                if it.start_rec is not None:                                    # died inside the program
                    finish(it, {"ok": False, "error": "blender-crash"})
                    continue
                evs, _ = _new_lines(it.dir / WORKER_EVENTS, 0)
                ev = next((e for e in evs if e.get("event") == "reset_failed" and e.get("id") == wid), None)
                if ev is not None:
                    reset_failure(wid, f"step {ev.get('step')}: {str(ev.get('error'))[:300]}")
                    queue.appendleft(it.w)
                    continue
                n_idle += 1                                                     # ended without starting it
                queue.appendleft(it.w)
                if n_idle >= idle_limit:
                    stop_all()
                    raise WorkerError(f"{n_idle} workers in a row ended without taking a program while "
                                      f"{len(queue)} remain: the worker cannot run here (`geofunc doctor` checks the "
                                      "Blender binary and the runtime).  Last lines of " + str(out_dir / "worker.log")
                                      + ":\n" + _tail(out_dir / "worker.log"))
                continue
            if it.t_start is None and now - it.t_spawn > startup:               # no start line: stuck
                end_process(it)
                del running[wid]
                if (it.dir / "claims" / wid).exists():
                    reset_failure(wid, f"no start line {now - it.t_spawn:.0f}s after the start: the reset hangs; "
                                       "worker killed")
                else:
                    n_idle += 1
                    log(f"exec: a worker started no program within {startup:.0f}s: killed")
                queue.appendleft(it.w)
                if n_idle >= idle_limit:
                    stop_all()
                    raise WorkerError(f"{n_idle} workers in a row started no program: the worker cannot run here")
        if now - last_note > 60:
            log(f"exec: {len(finished)}/{len(ids)} done, {len(running)} running, {n_hung} hung, "
                f"{now - t_start:.0f}s")
            last_note = now
        if queue or running:
            time.sleep(POLL)
    _io.remove_tree(out_dir / ITEMS)
    log(f"exec: done in {time.time() - t_start:.0f}s, {n_spawned} processes started, {n_hung} hung"
        + (f", {sum(resets.values())} failed reset(s) rerun" if resets else ""))
    return resets


# ============================================================================================= items
def _real(p):
    return os.path.realpath(os.path.abspath(str(p)))


def _below(path, root):
    path, root = _real(path), _real(root)
    return path == root or path.startswith(root + os.sep)


def _prepare(items, out_dir):
    """-> the work records of a call: [{uid, wid, text (export form), sha256, seed, code, glb}].
    Validates everything a call can get wrong before anything is written."""
    seen, wids, out = set(), {}, []
    for it in items:
        if not isinstance(it, dict) or "id" not in it:
            raise ValueError(f"run_many: every item is a dict with an 'id', got {it!r:.80}")
        uid = str(it["id"])
        if uid in seen:
            raise ValueError(f"run_many: duplicate id {uid!r}")
        seen.add(uid)
        if (it.get("code") is None) == (it.get("text") is None):
            raise ValueError(f"run_many: item {uid!r} needs exactly one of 'code' (a program file) and 'text'")
        if it.get("code") is not None:
            with open(os.fspath(it["code"]), encoding="utf-8") as f:
                text = f.read()
        else:
            text = it["text"]
            if not isinstance(text, str):
                raise TypeError(f"run_many: item {uid!r}: 'text' is the program text (a str)")
        try:
            seed = resolve_seed(it.get("seed_key"), it.get("seed"), default_key=uid)
        except ValueError as e:
            raise ValueError(f"run_many: item {uid!r}: {e}") from None
        wid = work_id(uid)
        if wid in wids:
            raise ValueError(f"run_many: ids {wids[wid]!r} and {uid!r} map to one worker id {wid!r}")
        wids[wid] = uid
        glb = os.path.abspath(os.fspath(it["glb"])) if it.get("glb") else str(out_dir / "glb" / f"{wid}.glb")
        if not _below(glb, out_dir) or _real(glb) == _real(out_dir):
            raise ValueError(f"run_many: item {uid!r}: glb {glb} is not below {out_dir} (programs may write "
                             "below the output directory only)")
        rel = os.path.relpath(_real(glb), _real(out_dir)).split(os.sep)
        if rel[0] in ("code", "claims", "cwd", "home", SCRATCH, ITEMS) or len(rel) == 1 and rel[0] in (
                "status.jsonl", "work.json", "items.json", STAMP, "worker.log", WORKER_EVENTS):
            raise ValueError(f"run_many: item {uid!r}: glb {glb} is in a place of the call's own files")
        body = export_text(text, seed)
        out.append({"uid": uid, "wid": wid, "text": body, "seed": seed, "glb": glb,
                    "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                    "code": str(out_dir / "code" / f"{wid}.py")})
    return out


def _check_resume(out_dir, st, work):
    """refuse (ValueError) what a second call into `out_dir` must not do; -> the known items"""
    status, old_stamp, known = out_dir / "status.jsonl", out_dir / STAMP, {}
    has_rows = os.path.lexists(status) and os.lstat(status).st_size > 0
    if has_rows:
        try:
            old = json.loads(_io.read_text(old_stamp))
            old_rt = old.get("runtime_sha256") if isinstance(old, dict) else None
        except (OSError, ValueError):
            old, old_rt = None, None
        if old_rt != st["runtime_sha256"]:
            raise ValueError(f"run_many: {out_dir} holds results of runtime {str(old_rt)[:16]} ({STAMP}); this "
                             f"is runtime {st['runtime_sha256'][:16]} -- use another output directory")
        # the profile: results of the Blender 5.0.1 binary (gf-1) and of the bpy runtime (gf-1-bpy52) are not mixed
        old_prof = old.get("profile", "gf-1") if isinstance(old, dict) else None
        if old_prof != st["profile"]:
            raise ValueError(f"run_many: {out_dir} holds results of profile {old_prof!r}; this call runs profile "
                             f"{st['profile']!r} -- use another output directory")
        # the program namespace decides results too
        old_ns = old.get("namespace", "permissive") if isinstance(old, dict) else None
        if old_ns != st["namespace"]:
            raise ValueError(f"run_many: {out_dir} holds results run with namespace {old_ns!r}; this call has "
                             f"{st['namespace']!r} -- use another output directory")
        # the schedule: pooled and isolated results are not mixed in one directory
        old_iso = bool(old.get("isolate", False)) if isinstance(old, dict) else None
        if old_iso != st["isolate"]:
            raise ValueError(f"run_many: {out_dir} holds results run with isolate={old_iso}; this call has "
                             f"isolate={st['isolate']} -- use another output directory")
        # the worker mode: exec and audit results (gf_audit) are not mixed in one directory
        old_mode = old.get("mode", "exec") if isinstance(old, dict) else None
        if old_mode != st.get("mode", "exec"):
            raise ValueError(f"run_many: {out_dir} holds results run in mode {old_mode!r}; this call runs mode "
                             f"{st.get('mode', 'exec')!r} -- use another output directory")
    try:
        known = json.loads(_io.read_text(out_dir / "items.json"))
    except (OSError, ValueError):
        known = {}
    if not isinstance(known, dict):
        known = {}
    if has_rows:
        final = read_status(status)[1]
        for w in work:
            if w["wid"] in final and (known.get(w["wid"]) or {}).get("sha256") != w["sha256"]:
                raise ValueError(f"run_many: {out_dir} already holds a result for id {w['uid']!r}, written from "
                                 "another program text or seed -- use another output directory or another id")
    return known


def _write_json(path, obj):
    _io.write_text(path, json.dumps(obj, indent=1) + "\n")


def _read_paths(exe, read_paths):
    """the directories a worker reads beyond its own (sandbox.read_allowlist adds the system's): Blender's install (the
    binary's directory; for the bpy runtime -- `exe` a runtimes.Runtime -- the runtime's directory and its Python's
    prefixes: bpyrt.read_dirs), the runtime payload, the caller's read_paths and $GEOFUNC_READ_PATHS"""
    dirs = exe.read_dirs() if isinstance(exe, _runtimes.Runtime) else [os.path.dirname(os.path.realpath(exe))]
    out = dirs + [os.path.realpath(payload.root())]
    extra = list(read_paths or ()) + [p for p in os.environ.get(READ_PATHS_ENV, "").split(os.pathsep) if p]
    out += [os.path.realpath(os.fspath(p)) for p in extra]
    seen, keep = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            keep.append(p)
    return keep


# ============================================================================================= the API
def run_many(items, out_dir, *, workers=8, timeout=600, mem_gb=16, blender=None, sandbox=True, log=None,
             per_worker=None, idle_limit=None, strict=True, extra_objects=None, isolate=False, allow_reads=False,
             read_paths=None, mode="exec", runtime=None, bpy_home=None) -> dict:
    """Run every item's program -> its GLB in sandboxed Blender workers; -> ``{id: status record}``.

    items     ``[{"id", "code" or "text", "glb", "seed_key" or "seed"}]``: ``code`` is a program file,
              ``text`` the program itself (exactly one of them); ``glb`` the output file, absolute or
              relative to the current directory, below `out_dir` (default ``out_dir/glb/<id>.glb``);
              ``seed_key`` the sample's key (the seed is ``seed_for(seed_key)``) or ``seed`` the literal
              integer; with neither, the item's id is its seed key.
    out_dir   the only tree the programs may write (module doc: what a call leaves there, resuming).
    workers   Blender processes at a time.
    timeout   seconds one program may run.
    mem_gb    memory cap of a worker (RLIMIT_DATA).
    blender   the Blender 5.0.1 binary (default: ``$GEOFUNC_BLENDER``, then ``blender`` on PATH): the default runtime.
    runtime   ``"binary"`` (the Blender 5.0.1 binary, profile gf-1: the default) or ``"bpy"`` (Blender 5.2.6 as the
              bpy module, profile gf-1-bpy52, installed by ``geofunc setup`` or ``pip install "geofunc[bpy]"``);
              default ``$GEOFUNC_RUNTIME``, else ``"binary"`` (exec/runtimes.py).
    bpy_home  the bpy runtime's directory (default ``$GEOFUNC_BPY_HOME``, then where ``geofunc setup`` installs when it
              exists, then the environment geofunc runs in when it holds bpy: exec/bpyrt.py); with runtime="bpy"
              only, as blender= goes with the binary only.
    sandbox   True: the launcher's Landlock confinement (writes and reads) and seccomp filter (an error where the
              platform has neither).  False: no confinement -- a warning; only for programs you trust on a platform
              without Landlock.
    log       a callable taking one line; default silent.
    per_worker  programs one Blender process runs before it is replaced (default 150).  1 runs every
              program in a fresh process (still in the call's shared directory: isolate=True is the separation).
    strict    True (default): a program's globals hold the language's names only (gf, math, np, random,
              itertools, mathutils, Vector, Matrix, Euler, bmesh).  False: the permissive namespace (every name
              the runtime's prelude binds: bpy, numpy, functools ...) -- for evaluating model predictions.
    extra_objects  accepted and ignored (geofunc 1.0.1: the optional curve add-on; since 1.0.2 no route needs it).
    isolate   True: every program in a Blender process and a directory of its own (module doc) -- for programs
              nobody reviewed (model predictions, evaluation, RL rewards).  False (default): pooled workers.
    allow_reads  True: reads are not restricted (the explicit opt-out of the read allow-list).
    read_paths  more directories a worker may read (a Blender started through a wrapper script needs the directories
              the wrapper reads); ``$GEOFUNC_READ_PATHS`` adds more (os.pathsep-separated).
    mode      ``"exec"`` (default) or ``"audit"``: exec + the boolean audit: after a program's export
              every gf.cut / hole / intersect / union call it made is measured against its body operand (did it
              change the geometry?) -- the record's ``gf_audit`` and the events ``<word>:<verdict>``
              (docs/execution.md 5).  The GLB is written before the audit; an audit takes extra time, so evaluation
              and scoring never use it.

    A status record: ``id``, ``ok``; for a program that ran ``dt`` (seconds), ``threads``,
    ``gf_profile`` (gf-1, or gf-1-bpy52 on the bpy runtime, whose records also carry ``gf_bpy``: the worker's CPU, its
    allocator, the UV-sphere order shim and transform_apply's orientation pin), ``gf_rt`` (runtime statistics and
    events), ``gf_deg`` (the events by class), ``n_faces``,
    ``export``, ``gf_namespace``, ``gf_seccomp``, ``seed_literal``; when ok ``n_verts``, ``n_objects`` and ``glb``; when
    not ``error`` (and ``note`` for a refusal of the language, ``traceback`` for an exception); ``reset_retries`` when
    the program ran again in a fresh worker because a reset before it failed; ``gf_audit`` in mode audit.
    """
    log = log or (lambda _m: None)
    items = list(items)
    workers = max(1, int(workers))
    per_worker = MAX_PER_RUN if per_worker is None else int(per_worker)
    if per_worker < 1:
        raise ValueError(f"run_many: per_worker must be at least 1, got {per_worker}")
    payload.require()
    namespace = "strict" if strict else "permissive"
    if mode not in MODES:
        raise ValueError(f"run_many: mode {mode!r}: one of {MODES}")
    exe = _runtimes.select(runtime, blender, bpy_home)
    out_dir = Path(out_dir).resolve()
    abi = _sandbox.landlock_abi()
    if sandbox and abi <= 0:
        raise _sandbox.SandboxUnavailable(
            "this kernel has no Landlock, so programs cannot be confined; sandbox=False (--no-sandbox) runs "
            "them unconfined -- only programs you trust")
    if sandbox and SECCOMP_POLICY != "off":
        why = _sandbox.seccomp_supported()
        if why:
            raise _sandbox.SandboxUnavailable(
                f"the seccomp filter cannot be installed here ({why}); sandbox=False (--no-sandbox) runs programs "
                "unconfined -- only programs you trust")
    if not sandbox:
        msg = "geofunc: running WITHOUT the sandbox launcher: programs are not confined to " + str(out_dir)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        log(msg)
    reads = "all" if allow_reads else "restrict"
    # refusals first: nothing is created for a call that cannot run
    work = _prepare(items, out_dir)
    st = stamp(exe, sandbox=sandbox, per_worker=per_worker, namespace=namespace, isolate=isolate,
               reads=reads, mode=mode)
    known = _check_resume(out_dir, st, work)
    out_dir.mkdir(parents=True, exist_ok=True)
    status = out_dir / "status.jsonl"
    done = read_status(status)[1]
    _io.real_dirs(out_dir, out_dir / "code")
    for w in work:
        _io.real_dirs(out_dir, os.path.dirname(w["glb"]))
        if w["wid"] not in done:
            _io.write_text(w["code"], w["text"])
        known[w["wid"]] = {"id": w["uid"], "sha256": w["sha256"], "seed": w["seed"], "glb": w["glb"]}
    _write_json(out_dir / "items.json", known)
    _write_json(out_dir / STAMP, st)
    work_json = out_dir / "work.json"
    _io.write_text(work_json, json.dumps([{"id": w["wid"], "code": w["code"], "glb": w["glb"]} for w in work]))
    for d in ("cwd", SCRATCH):
        _io.real_dirs(out_dir, out_dir / d)
    for f in (status, out_dir / WORKER_EVENTS):
        _io.touch(f)
    wenv = worker_env(out_dir)
    ids = {w["wid"] for w in work}
    runner = payload.runner()
    rd = _read_paths(exe, read_paths)
    live = []                             # every worker started by this call (reaped in the finally below)
    logf = _io.open_regular(out_dir / "worker.log", os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    # pooled: the workers may write their scratch, the claims, the status / event files and the GLB directories, and
    # read the program files, the list, the status file and their scratch (module doc)
    glb_dirs = sorted({os.path.dirname(w["glb"]) for w in work})
    p_write = [out_dir / "claims", out_dir / SCRATCH, status, out_dir / WORKER_EVENTS] + glb_dirs
    p_read = [out_dir / "code", work_json, status, out_dir / SCRATCH] + rd

    # the bpy runtime: every live worker gets one of the caller's CPUs, spread over every concurrent call (_Cpus)
    cpus = sorted(os.sched_getaffinity(0)) if exe.kind == "bpy" and hasattr(os, "sched_getaffinity") else []
    held = {}                             # live bpy worker (pid) -> (its CPU, the lock that holds it)

    def spawn(cmd, cwd):
        live[:] = [q for q in live if q.poll() is None]
        for pid in [pid for pid in held if pid not in {q.pid for q in live}]:
            _CPUS.release(*held.pop(pid))
        env, cpu = wenv, None
        if cpus:
            cpu = _CPUS.take(cpus)
            env = dict(wenv, **{CPU_ENV: str(cpu[0])})
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, cwd=str(cwd),
                                 env=env, start_new_session=True)
        except BaseException:
            if cpu is not None:
                _CPUS.release(*cpu)
            raise
        if cpu is not None:
            held[p.pid] = cpu
        live.append(p)
        return p

    def popen(claims):
        cmd = launch(worker_cmd(exe, runner, work_json, status, claims, per_worker, namespace=namespace,
                                mode=mode), out_dir, mem_gb=mem_gb,
                     sandbox=sandbox, writable=p_write, readable=p_read, reads=reads)
        return spawn(cmd, out_dir / "cwd")

    def popen_item(it):
        cmd = launch(worker_cmd(exe, runner, it.dir / "work.json", it.status, it.dir / "claims", 1,
                                namespace=namespace, mode=mode), out_dir,
                     mem_gb=mem_gb, sandbox=sandbox, workdir=it.dir / "cwd", writable=[it.dir],
                     readable=[it.dir] + rd, reads=reads)
        return spawn(cmd, it.dir / "cwd")

    saved = _trap_signals()
    resets = {}
    # the lines the launcher writes itself (a crash, a hang) name the bpy runtime's profile; the binary's stay 1.0.2's
    line_profile = exe.profile if exe.kind == "bpy" else None
    try:
        if work:
            if isolate:
                resets = _run_isolated(work, out_dir, status, popen_item, workers, timeout, idle_limit, log,
                                       profile=line_profile)
            else:
                resets = _run_dynamic(ids, out_dir, status, popen, workers, timeout, idle_limit, log,
                                      profile=line_profile)
    finally:
        # no worker outlives this call: an exception, Ctrl-C or SIGTERM / SIGHUP lands here with workers
        # still running; kill their process groups (the launcher execs Blender: one group each)
        left = [p for p in live if p.poll() is None]
        for p in left:
            _kill(p)
        if left:
            log(f"exec: killed {len(left)} worker(s) still running when the driver stopped")
        for pid in list(held):
            _CPUS.release(*held.pop(pid))
        _restore_signals(saved)
        os.close(logf)
    final = read_status(status)[1]
    out = {}
    for w in work:
        rec = dict(final.get(w["wid"]) or {"ok": False, "error": "no result"})
        rec["id"] = w["uid"]
        if exe.kind == "bpy":                     # a record the launcher wrote (a crash, a hang) names the profile too
            rec.setdefault("gf_profile", exe.profile)
        if rec.get("ok"):
            why = _io.regular_file(w["glb"], out_dir)      # a result counts only as a regular file of its own
            if why is None:
                rec["glb"] = w["glb"]
            else:
                rec.update(ok=False, error=f"glb: {why}")
        if resets.get(w["wid"]):
            rec["reset_retries"] = resets[w["wid"]]
        out[w["uid"]] = rec
    return out


def run(program, out, *, seed_key=None, seed=None, blender=None, timeout=600, mem_gb=16, sandbox=True, strict=True,
        extra_objects=None, allow_reads=False, read_paths=None, mode="exec", runtime=None, bpy_home=None) -> dict:
    """Run one program -> the GLB file `out`; -> its status record (``run_many``: the fields).

    program   a program file (``os.PathLike``, or a ``str`` naming an existing file) or the program text.
    out       the GLB to write; its directory is created; a file already there is removed first, so a
              failed run never leaves an older result in its place.
    seed_key  the sample's key: the program's random generators start from ``seed_for(seed_key)``.
    seed      or the literal seed, an integer in [0, 2**32 - 1].  Exactly one of the two; with neither,
              the seed key is the program file's stem (``chair_012.py`` -> ``chair_012``) -- a program
              given as text needs one of them.

    blender, runtime, bpy_home, strict, extra_objects, allow_reads, read_paths, mode   as for ``run_many``
              (extra_objects: ignored).

    The program runs in a Blender process and a directory of its own (``run_many(isolate=True)``) below the
    temporary directory (``$TMPDIR``); only the GLB leaves it.  ``ok`` is true only when the program ran and the GLB is
    there.  A failed run's record keeps what the worker printed (``worker_log``: the last lines of its log, the
    traceback among them) -- the directory itself is removed.
    """
    text, path = read_program(program)
    stem = Path(path).stem if path else None
    if seed_key is None and seed is None and stem is None:
        raise ValueError("run: a program given as text needs seed_key= (the sample's key) or seed= (an integer)")
    literal = resolve_seed(seed_key, seed, default_key=stem)
    out = os.path.abspath(os.fspath(out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.lexists(out):
        os.remove(out)
    uid = stem or "program"
    work = tempfile.mkdtemp(prefix="geofunc_run_")
    try:
        glb = os.path.join(work, "glb", "out.glb")
        res = run_many([{"id": uid, "text": text, "seed": literal, "glb": glb}], work, workers=1,
                       timeout=timeout, mem_gb=mem_gb, blender=blender, sandbox=sandbox, idle_limit=2, strict=strict,
                       isolate=True, allow_reads=allow_reads, read_paths=read_paths,
                       mode=mode, runtime=runtime, bpy_home=bpy_home)
        rec = res[uid]
        if rec.get("ok") and _io.regular_file(glb, work) is None and os.path.getsize(glb) > 0:
            shutil.move(glb, out)
            rec["glb"] = out
        else:
            if rec.get("ok"):
                rec["error"] = "no GLB written"
            rec["ok"] = False
            rec.pop("glb", None)
            rec["worker_log"] = _tail(os.path.join(work, "worker.log"), n=80, size=16000)   # outlives the temp dir
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rec
