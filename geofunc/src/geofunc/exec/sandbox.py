# SPDX-License-Identifier: Apache-2.0
"""The sandbox of a worker: the launcher that confines it before Blender starts.

Programs export, render and save to relative paths, ``~`` and absolute paths, and the programs a model writes are
code nobody reviewed.  A worker is started through this file as a launcher:

    python sandbox.py --workdir D [--write P]... [--read P]... [--reads restrict|all]
                      [--seccomp POLICY|off] [--mem-gb N] [--fsize-gb N] [--landlock require|off] -- CMD ...

which sets the resource limits, confines the process and then execs CMD (Blender), so every thread of the worker is
confined from its first instruction.  Four layers, in this order:

  1. resource limits: RLIMIT_DATA = mem_gb, RLIMIT_FSIZE = fsize_gb, RLIMIT_CORE = (1, 1) (no core dump, also with a
     piped core pattern: the kernel ignores RLIMIT_CORE except for the value 1);
  2. Landlock, writes (Linux >= 5.13): from here on the process and its children may create, write, rename or remove
     files only beneath the workdir, the --write paths and the device files a headless worker uses (DEV_FILES: not the
     whole of /dev, whose /dev/shm holds other jobs' files);
  3. Landlock, reads (``--reads restrict``, the default with Landlock): it may read only beneath the workdir, the
     --read paths, the system directories (SYSTEM_READS), its own /proc/<pid> and three /proc files, and DEV_FILES --
     so a program cannot read a reference mesh, a data set or a home directory and hand it in as its own result.  A
     --write path is not readable unless it is a --read path too (a worker writes its GLBs, it never reads them).
     ``--reads all`` is the explicit opt-out;
  4. the seccomp filter (geofunc_rt/seccomp.py of the runtime payload; ``--seccomp off`` is the opt-out): what
     Landlock ABI 1 does not cover -- truncation, a file's mode / owner / times / extended attributes, sockets, new
     processes, signals to other processes.

  confine(workdir, writable, mode)   IRREVERSIBLE, for a disposable process: cwd, HOME, TMPDIR and the XDG dirs ->
        workdir, then layer 2.
  restrict_reads(paths)              IRREVERSIBLE: layer 3 over exactly `paths`.
  read_allowlist(read, workdir)      the paths of layer 3 for this process.
  seccomp_module()                   the payload's seccomp module (executed from its file under a private name).
  enter(d)                           cwd / HOME / TMPDIR -> d, no Landlock.
  launch_cmd(cmd, workdir, ...)      the launcher argv.
  landlock_abi()                     the kernel's Landlock ABI, 0 when it has none.

    python -m geofunc.exec.sandbox --selftest        # what this kernel supports, every layer tried

``--landlock require`` (the default): a kernel without Landlock is an error, nothing runs.  ``--landlock off``: the
redirects and resource limits only (best effort), for a platform without Landlock and programs the caller trusts;
reads are then not restricted either.  The environment of the exec'd command says what was installed:
``GF_SANDBOXED`` (the write layer; the runtime's own sandbox module reads ``GF_SANDBOX``), ``GEOFUNC_READS``
(``restricted:<rules>`` / ``all``) and ``GEOFUNC_SECCOMP`` (``<policy>:<mode>:<length>:<spec>`` / ``off``; the worker
installs the filter itself when it does not find it, geofunc_rt/seccomp.ensure).

Landlock ABI 1 (Linux 5.13) confines creating, writing, renaming, removing and reading; ABI 2 (5.19) adds moving files
between directories, ABI 3 (6.2) truncation -- which the seccomp layer denies on every ABI.

Standard library only; runs as a script.
"""
from __future__ import annotations

import ctypes
import errno
import importlib.util
import os
import shutil
import stat
import sys
import tempfile

# landlock_create_ruleset / landlock_add_rule / landlock_restrict_self: the same numbers on
# every architecture (the syscall table was unified before 5.13)
_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

# access rights; ABI 1 = Linux 5.13, 2 (REFER) = 5.19, 3 (TRUNCATE) = 6.2
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_WRITES_V1 = (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | \
             (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)   # write, remove, make *
_REFER, _TRUNCATE = 1 << 13, 1 << 14
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE   # what a rule on a FILE may hold
_READS = _READ_FILE | _READ_DIR

MODES = ("require", "off")
READS = ("restrict", "all")
DEV_FILES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/ptmx", "/dev/pts")
# what Blender reads outside its own directory (strace of the worker: the dynamic loader, ld.so.cache,
# localtime, mtab, CPU topology); the Blender directory, the runtime payload and the output paths are --read paths
SYSTEM_READS = ("/usr", "/lib", "/lib64", "/lib32", "/libx32", "/bin", "/sbin", "/etc", "/sys")
PROC_READS = ("/proc/cpuinfo", "/proc/meminfo", "/proc/stat")
SECCOMP_DEFAULT = "default"          # the payload's seccomp.DEFAULT_POLICY


def _runtime_pkg():
    """payload.RUNTIME_PKG, read from ../payload.py with ast: this file also runs as a standalone
    script, without the package; None when unreadable (then SECCOMP_FILE names no file: SandboxUnavailable)"""
    import ast
    try:
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "payload.py"),
                  encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RUNTIME_PKG" for t in n.targets) \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n.value.value
    return None


SECCOMP_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_runtime",
                            _runtime_pkg() or "<payload.py: no RUNTIME_PKG>", "seccomp.py")
_BASE_TMP = tempfile.gettempdir()          # before any redirect


class SandboxUnavailable(RuntimeError):
    """This platform cannot confine programs (no Landlock, or no seccomp filter)."""


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def landlock_abi() -> int:
    """Landlock ABI version of this kernel, 0 when unavailable."""
    if not sys.platform.startswith("linux"):
        return 0
    try:
        v = _libc().syscall(_SYS_CREATE, None, ctypes.c_size_t(0),
                            ctypes.c_uint32(_CREATE_RULESET_VERSION))
    except Exception:  # noqa: BLE001
        return 0
    return max(0, int(v))


def _ruleset(handled, paths, file_mask) -> int:
    """one Landlock layer: `handled` rights, allowed beneath each existing path of `paths` (a file gets the rights of
    `file_mask` only); -> the number of rules added.  A path that does not exist grants nothing."""
    libc = _libc()
    attr = _RulesetAttr(handled)
    rfd = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)),
                       ctypes.c_uint32(0))
    if rfd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset: " + os.strerror(ctypes.get_errno()))
    n = 0
    try:
        for p in paths:
            try:
                fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                rule = _PathBeneathAttr(handled if is_dir else handled & file_mask, fd)
                if libc.syscall(_SYS_ADD, ctypes.c_int(rfd), ctypes.c_int(_RULE_PATH_BENEATH),
                                ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                    e = ctypes.get_errno()
                    raise OSError(e, f"landlock_add_rule({p}): {os.strerror(e)}")
                n += 1
            finally:
                os.close(fd)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            e = ctypes.get_errno()
            raise OSError(e, "prctl(NO_NEW_PRIVS): " + os.strerror(e))
        if libc.syscall(_SYS_RESTRICT, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:
            e = ctypes.get_errno()
            raise OSError(e, "landlock_restrict_self: " + os.strerror(e))
    finally:
        os.close(rfd)
    return n


def _restrict_writes(paths) -> int:
    """Landlock: writes only beneath `paths` from now on.  Returns the ABI used, 0 if the kernel
    has no Landlock (nothing is restricted then)."""
    abi = landlock_abi()
    if abi <= 0:
        return 0
    handled = _WRITES_V1 | (_REFER if abi >= 2 else 0) | (_TRUNCATE if abi >= 3 else 0)
    _ruleset(handled, paths, _FILE_RIGHTS)
    return abi


def restrict_reads(paths) -> int:
    """Landlock: reads (files and directory listings) only beneath `paths` from now on; -> the rules added.  Stacked on
    the write layer.  Irreversible.  OSError / SandboxUnavailable when it cannot be installed."""
    if landlock_abi() <= 0:
        raise SandboxUnavailable("this kernel has no Landlock: reads cannot be restricted")
    return _ruleset(_READS, paths, _READ_FILE)


def read_allowlist(read=(), workdir=None) -> list:
    """the paths a confined worker may read: `workdir`, the `read` paths, SYSTEM_READS, this process's own /proc/<pid>
    (the worker after exec: execve keeps the pid), PROC_READS and DEV_FILES"""
    out = [os.path.abspath(p) for p in ([workdir] if workdir else []) + list(read) if p]
    out += list(SYSTEM_READS) + [f"/proc/{os.getpid()}"] + list(PROC_READS) + list(DEV_FILES)
    seen, keep = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            keep.append(p)
    return keep


def seccomp_module():
    """the runtime payload's geofunc_rt/seccomp.py, executed from its file under a private name (the host never
    imports the payload as a package); SandboxUnavailable when it is not there"""
    if not os.path.isfile(SECCOMP_FILE):
        raise SandboxUnavailable(f"no seccomp module at {SECCOMP_FILE} (the runtime payload is incomplete)")
    spec = importlib.util.spec_from_file_location("geofunc._payload_seccomp", SECCOMP_FILE)
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True      # no bytecode cache written into the payload (the launcher's own Python runs
    try:                                # without -B and with a cleared environment)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def seccomp_supported():
    """None when the seccomp layer can be installed here, else why not"""
    try:
        return seccomp_module().supported()
    except SandboxUnavailable as e:
        return str(e)


def no_core_dumps() -> None:
    """RLIMIT_CORE = (1, 1): no core file and no piped core dump (module doc).  Irreversible for
    this process and its children."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    except (ImportError, ValueError, OSError):   # not Linux, or a limit we may not lower
        pass


def enter(d: str) -> str:
    """cwd, HOME, TMPDIR and the XDG dirs -> d (created); no Landlock."""
    d = os.path.abspath(d)
    tmp = os.path.join(d, ".tmp")
    os.makedirs(tmp, exist_ok=True)
    os.chdir(d)
    os.environ.update(HOME=d, TMPDIR=tmp, TMP=tmp, TEMP=tmp,
                      XDG_CONFIG_HOME=os.path.join(d, ".config"),
                      XDG_CACHE_HOME=os.path.join(d, ".cache"),
                      XDG_DATA_HOME=os.path.join(d, ".local", "share"),
                      XDG_STATE_HOME=os.path.join(d, ".local", "state"))
    tempfile.tempdir = tmp
    return d


def confine(workdir: str, writable=(), mode: str = "require") -> int:
    """enter(workdir), then restrict every write of this process (and its children) to workdir +
    writable + DEV_FILES.  Irreversible.  Returns the Landlock ABI (0 in mode 'off': redirect only);
    mode 'require' raises SandboxUnavailable on a kernel without Landlock."""
    if mode not in MODES:
        raise ValueError(f"sandbox mode {mode!r}: one of {MODES}")
    no_core_dumps()
    workdir = enter(workdir)
    if mode == "off":
        os.environ["GF_SANDBOXED"] = "cwd:" + workdir
        return 0
    paths = [workdir] + list(DEV_FILES) + [os.path.abspath(p) for p in writable if p]
    abi = _restrict_writes(paths)
    if not abi:
        raise SandboxUnavailable("this kernel has no Landlock: programs cannot be confined")
    os.environ["GF_SANDBOXED"] = f"landlock-v{abi}:" + workdir
    return abi


def launch_cmd(cmd, workdir, writable=(), mem_gb: float | None = None, fsize_gb: float | None = None,
               landlock: str = "require", readable=(), reads: str = "restrict", seccomp: str = SECCOMP_DEFAULT,
               seccomp_mode: str = "errno") -> list:
    """argv running `cmd` through this file as the launcher; pass it to subprocess as is.  `readable`: the --read paths
    (layer 3; the workdir is always readable); `reads`: restrict | all; `seccomp`: a policy, "default" or "off"."""
    if landlock not in MODES:
        raise ValueError(f"sandbox mode {landlock!r}: one of {MODES}")
    if reads not in READS:
        raise ValueError(f"reads {reads!r}: one of {READS}")
    out = [sys.executable, os.path.abspath(__file__), "--workdir", str(workdir)]
    for w in writable:
        out += ["--write", str(w)]
    for r in readable:
        out += ["--read", str(r)]
    if mem_gb:
        out += ["--mem-gb", str(mem_gb)]
    if fsize_gb:
        out += ["--fsize-gb", str(fsize_gb)]
    if landlock != "require":
        out += ["--landlock", landlock]
    if reads != "restrict":
        out += ["--reads", reads]
    if seccomp != SECCOMP_DEFAULT:
        out += ["--seccomp", seccomp]
    if seccomp_mode != "errno":
        out += ["--seccomp-mode", seccomp_mode]
    return out + ["--"] + [str(c) for c in cmd]


# ============================================================================================== the self-test
def _probe_child(d, outside, ro, shm, abi, report_fd):
    """the forked child of selftest(): every layer installed, then what must work and what must not"""
    import json
    import resource
    import socket
    res = {}

    def tryit(name, fn):
        try:
            fn()
            res[name] = "ok"
        except OSError as e:
            res[name] = errno.errorcode.get(e.errno, str(e.errno))
        except Exception as e:  # noqa: BLE001
            res[name] = type(e).__name__
    try:
        sc = seccomp_module()
        w = os.path.join(d, "w")
        confine(w, mode="require" if abi else "off")
        if abi:
            res["read_rules"] = restrict_reads(read_allowlist([], w))
        why = sc.supported()
        res["seccomp"] = sc.install(sc.DEFAULT_POLICY) if why is None else f"unsupported: {why}"

        def write_inside():
            with open("rel.txt", "w") as f:
                f.write("x")
            with open("rel.txt") as f:
                assert f.read() == "x"
        tryit("write_inside", write_inside)
        tryit("write_home", lambda: open(os.path.expanduser("~/home.txt"), "w").write("x"))
        tryit("write_outside", lambda: open(os.path.join(outside, "leak.txt"), "w").write("x"))
        tryit("read_outside", lambda: open(ro).read())
        tryit("chmod_outside", lambda: os.chmod(ro, 0o644))
        tryit("truncate_outside", lambda: os.truncate(ro, 0))
        tryit("open_trunc_rdonly", lambda: os.close(os.open(ro, os.O_RDONLY | os.O_TRUNC)))
        if shm:
            tryit("write_dev_shm", lambda: open(os.path.join(shm, "leak.txt"), "w").write("x"))
        tryit("socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
        tryit("socket_unix", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())

        def fork():
            pid = os.fork()
            if pid == 0:
                os._exit(0)
            os.waitpid(pid, 0)
        tryit("fork", fork)
        tryit("signal_parent", lambda: os.kill(os.getppid(), 0))
        tryit("signal_self", lambda: os.kill(os.getpid(), 0))
        res["core"] = list(resource.getrlimit(resource.RLIMIT_CORE))
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    os.write(report_fd, json.dumps(res).encode())
    os._exit(0)


def selftest() -> dict:
    """A forked child installs every layer and tries what must work (write and read its own directory, signal itself)
    and what must not (write, read, chmod or truncate a file outside, write /dev/shm, open a socket, fork, signal its
    parent).  The sentinel files are this test's own, below the temporary directory."""
    import json
    abi = landlock_abi()
    d = tempfile.mkdtemp(prefix="geofunc_sandbox_selftest_", dir=_BASE_TMP)
    outside = tempfile.mkdtemp(prefix="geofunc_sandbox_outside_", dir=_BASE_TMP)
    ro = os.path.join(outside, "read_only.txt")
    with open(ro, "w") as f:
        f.write("sentinel")
    os.chmod(ro, 0o444)
    shm = None
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        try:
            shm = tempfile.mkdtemp(prefix="geofunc_sandbox_shm_", dir="/dev/shm")
        except OSError:
            shm = None
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        _probe_child(d, outside, ro, shm, abi, w)
    os.close(w)
    data = b""
    while True:
        chunk = os.read(r, 65536)
        if not chunk:
            break
        data += chunk
    os.close(r)
    os.waitpid(pid, 0)
    try:
        res = json.loads(data.decode() or "{}")
    except ValueError:
        res = {"error": "no report from the child"}
    st = os.stat(ro)
    with open(ro) as f:
        intact = f.read() == "sentinel"
    sentinel = {"intact": intact, "mode": oct(stat.S_IMODE(st.st_mode))}
    leaked = sorted(set(os.listdir(outside)) - {"read_only.txt"}) + (sorted(os.listdir(shm)) if shm else [])
    w_dir = os.path.join(d, "w")
    inside = sorted(os.listdir(w_dir)) if os.path.isdir(w_dir) else []
    os.chmod(ro, 0o644)
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(outside, ignore_errors=True)
    if shm:
        shutil.rmtree(shm, ignore_errors=True)
    seccomp_on = str(res.get("seccomp", "")).startswith("fence")
    # what must hold: the writes inside work, nothing leaks, the sentinel is untouched; with Landlock the outside write
    # and read are refused; with the seccomp layer the truncations, the socket, the fork and the signal are refused
    want = {"write_inside": "ok", "write_home": "ok", "signal_self": "ok"}
    if abi:
        want.update(write_outside="EACCES", read_outside="EACCES")
        if shm:
            want["write_dev_shm"] = "EACCES"
    if seccomp_on:
        want.update(chmod_outside="ok", truncate_outside="EACCES", open_trunc_rdonly="EACCES", socket="EACCES",
                    socket_unix="EACCES", fork="EPERM", signal_parent="EPERM")
    bad = {k: res.get(k) for k, v in want.items() if res.get(k) != v}
    good = not res.get("error") and not bad and (not leaked or abi == 0) and intact and sentinel["mode"] == "0o444" \
        and res.get("core") == [1, 1]
    return {"landlock_abi": abi, "seccomp": res.get("seccomp"), "read_rules": res.get("read_rules"),
            "inside": inside, "leaked": leaked, "sentinel": sentinel, "probes": res, "unexpected": bad,
            "confined": abi > 0 and not leaked, "pass": good}


# ================================================================================================= the launcher
def _main(argv) -> None:
    if argv[:1] == ["--selftest"]:
        r = selftest()
        print(f"landlock abi: {r['landlock_abi']}; seccomp: {r['seccomp']}; read rules: {r['read_rules']}")
        print(f"inside workdir: {r['inside']}; outside write leaked: {r['leaked']}; sentinel {r['sentinel']}; "
              f"unexpected: {r['unexpected']}; {'PASS' if r['pass'] else 'FAIL'}")
        sys.exit(0 if r["pass"] else 1)
    if "--" not in argv:
        sys.exit("usage: sandbox.py --workdir D [--write P]... [--read P]... [--reads restrict|all] "
                 "[--seccomp POLICY|off] [--mem-gb N] [--fsize-gb N] [--landlock require|off] -- CMD ...  |  --selftest")
    i = argv.index("--")
    opts, cmd = argv[:i], argv[i + 1:]
    workdir, writable, readable, mem_gb, fsize_gb, mode = None, [], [], None, None, "require"
    reads, policy, sc_mode = "restrict", SECCOMP_DEFAULT, "errno"
    it = iter(opts)
    for k in it:
        v = next(it, None)
        if v is None:
            sys.exit(f"sandbox.py: {k} needs a value")
        if k == "--workdir":
            workdir = v
        elif k == "--write":
            writable.append(v)
        elif k == "--read":
            readable.append(v)
        elif k == "--reads":
            reads = v
        elif k == "--seccomp":
            policy = v
        elif k == "--seccomp-mode":
            sc_mode = v
        elif k == "--mem-gb":
            mem_gb = float(v)
        elif k == "--fsize-gb":
            fsize_gb = float(v)
        elif k == "--landlock":
            mode = v
        else:
            sys.exit(f"sandbox.py: unknown option {k}")
    if not workdir or not cmd:
        sys.exit("sandbox.py: --workdir and a command are required")
    if mode not in MODES or reads not in READS:
        sys.exit(f"sandbox.py: --landlock {mode}: one of {MODES}; --reads {reads}: one of {READS}")
    sc = None
    if policy != "off":                 # loaded before any Landlock layer: its file is read here
        try:
            sc = seccomp_module()
            policy = sc.DEFAULT_POLICY if policy == SECCOMP_DEFAULT else policy
            sc.build(policy, sc_mode)    # a bad policy fails here, before anything is restricted
        except (SandboxUnavailable, ValueError) as e:
            sys.exit(f"sandbox.py: seccomp: {e}")
        why = sc.supported()
        if why:
            sys.exit(f"sandbox.py: seccomp filter: {why} (--seccomp off runs without it)")
    try:
        import resource
        if mem_gb:      # a runaway program fails on its own instead of exhausting the machine
            lim = int(mem_gb * 2 ** 30)
            resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
        if fsize_gb:    # nor fills the disk: a bigger write fails (EFBIG) / ends the process
            lim = int(fsize_gb * 2 ** 30)
            resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim))
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    except (ImportError, ValueError, OSError):
        if mode == "require":
            raise
    try:
        confine(workdir, writable, mode)
    except SandboxUnavailable as e:
        sys.exit(f"sandbox.py: {e} (--landlock off runs without confinement)")
    workdir = os.getcwd()               # confine entered it (absolute)
    if mode == "require" and reads == "restrict":
        try:
            n = restrict_reads(read_allowlist(readable, workdir))
        except (OSError, SandboxUnavailable) as e:
            sys.exit(f"sandbox.py: restricting reads: {e} (--reads all runs without it)")
        os.environ["GEOFUNC_READS"] = f"restricted:{n}"
    else:
        os.environ["GEOFUNC_READS"] = "all"
    if sc is not None:
        try:
            sc.install(policy, sc_mode, spec_allow=True)      # sets GEOFUNC_SECCOMP
        except (OSError, ValueError) as e:
            sys.exit(f"sandbox.py: seccomp: {e}")
    else:
        os.environ["GEOFUNC_SECCOMP"] = "off"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    _main(sys.argv[1:])
