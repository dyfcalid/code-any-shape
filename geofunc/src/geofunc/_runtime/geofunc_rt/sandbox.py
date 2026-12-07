"""Filesystem sandbox for executing programs we did not write.

    python geofunc_rt/sandbox.py --selftest     # what this kernel supports

GF_SANDBOX=off disables Landlock (redirects stay); =require makes a kernel
without Landlock an error instead of a one-line warning.

Core dumps are off for every confined process (= `prlimit --core=1:1`):
RLIMIT_CORE = (1, 1) in launch_cmd's launcher and in confine().  1, not 0: with a piped
core_pattern (e.g. `|/usr/share/apport/apport ...`) the kernel ignores RLIMIT_CORE
except for the value 1, which disables the pipe dump as well -- 0 only stops core FILES,
and a crashing Blender worker otherwise still hands its whole address space to apport.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import stat
import sys
import tempfile

# landlock_create_ruleset / landlock_add_rule / landlock_restrict_self: the same
# numbers on every architecture (the syscall table was unified before 5.13)
_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

# access rights; ABI 1 = Linux 5.13, 2 (REFER) = 5.19, 3 (TRUNCATE) = 6.2
_EXECUTE, _WRITE_FILE, _READ_FILE = 1 << 0, 1 << 1, 1 << 2
_WRITES_V1 = (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | \
             (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)   # write, remove, make *
_REFER, _TRUNCATE = 1 << 13, 1 << 14
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE   # what a rule on a FILE may hold

_ENV_KEYS = ("HOME", "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
             "XDG_DATA_HOME", "XDG_STATE_HOME")
# the device files a headless worker opens
# for writing -- the write layer granted the whole of /dev before, /dev/shm (other jobs' TMPDIR) and /dev/mqueue
# included; /dev/pts: the pty of an interactive run
DEV_FILES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/ptmx",
             "/dev/pts")
_BASE_TMP = tempfile.gettempdir()          # before any redirect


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


def _restrict_writes(paths) -> int:
    """Landlock: writes only beneath `paths` from now on.  Returns the ABI used, 0 if
    the kernel has no Landlock (nothing is restricted then)."""
    abi = landlock_abi()
    if abi <= 0:
        return 0
    libc = _libc()
    handled = _WRITES_V1 | (_REFER if abi >= 2 else 0) | (_TRUNCATE if abi >= 3 else 0)
    attr = _RulesetAttr(handled)
    rfd = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)),
                       ctypes.c_uint32(0))
    if rfd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset: " + os.strerror(ctypes.get_errno()))
    try:
        for p in paths:
            try:
                fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue                       # a path that does not exist grants nothing
            try:
                is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                rule = _PathBeneathAttr(handled if is_dir else handled & _FILE_RIGHTS, fd)
                if libc.syscall(_SYS_ADD, ctypes.c_int(rfd), ctypes.c_int(_RULE_PATH_BENEATH),
                                ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                    e = ctypes.get_errno()
                    raise OSError(e, f"landlock_add_rule({p}): {os.strerror(e)}")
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
    return abi


def no_core_dumps() -> None:
    """RLIMIT_CORE = (1, 1): no core file and no piped core dump (see the module doc).
    Irreversible for this process and its children (a raised hard limit needs root)."""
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


def confine(workdir: str, writable=(), strict: bool | None = None) -> int:
    """enter(workdir), then restrict every write of this process (and its children) to
    workdir + writable + DEV_FILES.  Irreversible.  Returns the Landlock ABI (0: redirect only)."""
    no_core_dumps()
    workdir = enter(workdir)
    mode = os.environ.get("GF_SANDBOX", "")
    if mode == "off":
        os.environ["GF_SANDBOXED"] = "cwd:" + workdir
        return 0
    paths = [workdir] + list(DEV_FILES) + [os.path.abspath(p) for p in writable if p]
    abi = _restrict_writes(paths)
    if not abi:
        if strict or mode == "require":
            raise RuntimeError("sandbox: this kernel has no Landlock (GF_SANDBOX=require)")
        print("[sandbox] Landlock unavailable: cwd/HOME/TMPDIR redirected only", file=sys.stderr)
    os.environ["GF_SANDBOXED"] = (f"landlock-v{abi}:" if abi else "cwd:") + workdir
    return abi


@contextlib.contextmanager
def scratch(prefix: str = "geofunc_exec_"):
    """cwd / HOME / TMPDIR -> a fresh temp dir for the duration; restored and deleted after."""
    d = tempfile.mkdtemp(prefix=prefix)      # the current TMPDIR: inside confine()'s workdir too
    cwd, env, tdir = os.getcwd(), {k: os.environ.get(k) for k in _ENV_KEYS}, tempfile.tempdir
    try:
        yield enter(d)
    finally:
        try:
            os.chdir(cwd)
        except OSError:
            pass
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tempfile.tempdir = tdir
        shutil.rmtree(d, ignore_errors=True)


def launch_cmd(cmd, workdir, writable=(), mem_gb: float | None = None,
               fsize_gb: float | None = None) -> list:
    """argv running `cmd` confined (see the module doc); pass it to subprocess as is."""
    out = [sys.executable, os.path.abspath(__file__), "--workdir", str(workdir)]
    for w in writable:
        out += ["--write", str(w)]
    if mem_gb:
        out += ["--mem-gb", str(mem_gb)]
    if fsize_gb:
        out += ["--fsize-gb", str(fsize_gb)]
    return out + ["--"] + [str(c) for c in cmd]


def _selftest() -> int:
    abi = landlock_abi()
    print(f"landlock abi: {abi}")
    d = tempfile.mkdtemp(prefix="sandbox_selftest_", dir=_BASE_TMP)
    outside = tempfile.mkdtemp(prefix="sandbox_outside_", dir=_BASE_TMP)
    pid = os.fork()
    if pid == 0:
        ok = True
        try:
            confine(os.path.join(d, "w"))
            open("rel.txt", "w").write("x")                                   # cwd: allowed
            os.makedirs("C:\\Users\\x\\Desktop", exist_ok=True)              # relative: allowed
            open(os.path.expanduser("~/home.txt"), "w").write("x")            # HOME: redirected
            try:
                open(os.path.join(outside, "leak.txt"), "w").write("x")
                ok = abi == 0                                                  # must be denied
            except PermissionError:
                pass
            import resource
            if resource.getrlimit(resource.RLIMIT_CORE) != (1, 1):            # no core dumps
                print("selftest child: RLIMIT_CORE", resource.getrlimit(resource.RLIMIT_CORE))
                ok = False
        except Exception as e:  # noqa: BLE001
            print("selftest child:", type(e).__name__, e)
            ok = False
        os._exit(0 if ok else 1)
    _, st = os.waitpid(pid, 0)
    leaked = os.listdir(outside)
    inside = sorted(os.listdir(os.path.join(d, "w")))
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(outside, ignore_errors=True)
    good = os.WEXITSTATUS(st) == 0 and not leaked
    print(f"inside workdir: {inside}; outside write leaked: {leaked}; "
          f"{'PASS' if good else 'FAIL'}")
    return 0 if good else 1


def _main(argv) -> None:
    if argv[:1] == ["--selftest"]:
        sys.exit(_selftest())
    if "--" not in argv:
        sys.exit("usage: sandbox.py --workdir D [--write P]... [--mem-gb N] "
                 "[--fsize-gb N] -- CMD ...  |  --selftest")
    i = argv.index("--")
    opts, cmd = argv[:i], argv[i + 1:]
    workdir, writable, mem_gb, fsize_gb = None, [], None, None
    it = iter(opts)
    for k in it:
        v = next(it)
        if k == "--workdir":
            workdir = v
        elif k == "--write":
            writable.append(v)
        elif k == "--mem-gb":
            mem_gb = float(v)
        elif k == "--fsize-gb":
            fsize_gb = float(v)
        else:
            sys.exit(f"sandbox.py: unknown option {k}")
    if not workdir or not cmd:
        sys.exit("sandbox.py: --workdir and a command are required")
    import resource
    if mem_gb:      # a runaway program fails on its own instead of OOM-killing the job
        lim = int(mem_gb * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
    if fsize_gb:    # nor fills the disk: a bigger write fails (EFBIG) / ends the process
        lim = int(fsize_gb * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim))
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))   # = prlimit --core=1:1 on the exec'd worker
    confine(workdir, writable)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    _main(sys.argv[1:])
