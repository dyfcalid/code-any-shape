"""The system-call filter of the program sandbox: a seccomp-BPF program in pure ctypes.
Standard library only: the host's launcher and
Blender's bundled Python (which has no libseccomp) both run it.

Landlock (geofunc_rt/sandbox.py; the launcher geofunc/exec/sandbox.py) decides which PATHS a program may write and
read.  Below ABI 3 (Linux 6.2) it does not cover truncation, and at no ABI does it cover a file's mode, owner, times or
extended attributes, the network, new processes or signals to other processes: a confined program could `chmod` a
read-only file it may not write and then truncate it, open a socket, fork a process that outlives the run, or signal
any process of its user.  This filter denies those calls.  seccomp cannot read a path, so a path-based call is denied
everywhere, inside the sandbox too; the worker and Blender never make these calls (measured: strace of the worker,
every evaluation program in the filter's errno mode, and the kill mode below without `noproc`).

The policy is a '+'-joined list of components (DEFAULT_POLICY = "fence0+net0+noproc+nosig"):

  fence / fence0   files: truncate(2) and ftruncate(2) (EACCES; the only legitimate truncation, open(O_WRONLY | O_TRUNC),
                   stays: Landlock checks it); open / openat with O_TRUNC but no write access mode (O_RDONLY | O_TRUNC,
                   access mode 3: the kernel truncates without a write right; EACCES); openat2 (its flags sit behind a
                   pointer) and io_uring (its opens never meet a filter): ENOSYS; chmod / fchmod / fchmodat / fchmodat2
                   and the utime family: `fence0` = return 0 without doing anything (shutil.copy* still work), `fence` =
                   EPERM; the chown family: EPERM; setting or removing an extended attribute: ENOTSUP; the user's kernel
                   keyrings (add_key / request_key / keyctl): EPERM; kill(-1, sig): EPERM; ioctl TIOCSTI / TIOCLINUX
                   (terminal input injection): EPERM
  net0             socket(2) of any domain: EACCES (no network and no Unix-domain connection: `net` is a
                   variant that lets AF_UNIX / AF_NETLINK through, kept for comparison only)
  noproc           no new process: fork / vfork and clone without CLONE_THREAD: EPERM; clone3: ENOSYS (its flags sit
                   behind a pointer; glibc then creates threads with clone(2), which stays allowed).  Blender itself
                   vforks `xdg-user-dir` at start-up: under this component that call fails, harmlessly -- which is why
                   the component is verified in the errno mode only (the kill mode kills Blender at start-up)
  nosig            nothing reaches another process: kill / tgkill / rt_sigqueueinfo / rt_tgsigqueueinfo to a pid other
                   than 0 or the worker's own; tkill, pidfd_open, pidfd_send_signal; fcntl F_SETOWN / F_SETOWN_EX /
                   F_SETSIG and ioctl FIOSETOWN / SIOCSPGRP (signal delivery to another process); setpriority /
                   ioprio_set of another process, group or user; prlimit64 that SETS another process's limits: EPERM

A system call through another ABI is refused: int 0x80 (i386 numbers) kills the process, an x32 number is ENOSYS.  The
table is x86_64's (the official Blender 5.0.1 for Linux exists for x86_64 only): supported() names why not elsewhere.

The filter is installed with SECCOMP_FILTER_FLAG_SPEC_ALLOW: without it a kernel whose default is
spec_store_bypass_disable=seccomp forces the speculation mitigations on the filtered task, which made Blender 16 - 21 %
slower.  It is inherited by every thread created later, by children and across execve.

    build(policy, mode="errno", pid=None)   the BPF program, [(code, jt, jf, k)]; mode "kill" = every denial kills the
                                            process (a diagnostic: proves a run never makes the calls)
    install(policy, mode, tsync, spec_allow) on this thread (tsync: on every thread of the process); irreversible
    ensure(policy)                          the worker's check before its first program: the launcher's filter is in
                                            place (GEOFUNC_SECCOMP), else this process installs it itself (tsync)
    status()                                /proc/self/status: Seccomp mode and the number of filters
    describe(policy)                        the rule table
"""
from __future__ import annotations

import ctypes
import errno
import os
import sys

DEFAULT_POLICY = "fence0+net0+noproc+nosig"
ENV = "GEOFUNC_SECCOMP"         # set by the launcher that installed the filter ("<policy>:<mode>:<length>:<spec>"), or
#                                 "off" when the caller ran without the sandbox (the worker then installs nothing)
BASES = ("fence", "fence0")
COMPONENTS = ("net", "net0", "noproc", "nosig")
MODES = ("errno", "kill")

AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000
# struct seccomp_data { int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6]; } (little endian)
OFF_NR, OFF_ARCH = 0, 4


def _lo(i):
    """offset of the low 32 bits of args[i] (an int / pid_t / unsigned int / flags argument: the kernel reads 32 bits)"""
    return 16 + 8 * i


def _hi(i):
    return 16 + 8 * i + 4


# classic BPF
LD_W_ABS, JEQ_K, JSET_K, JGE_K, JA, RET_K, AND_K = 0x20, 0x15, 0x45, 0x35, 0x05, 0x06, 0x54
RET_KILL_PROCESS, RET_ERRNO, RET_ALLOW = 0x80000000, 0x00050000, 0x7FFF0000
PR_SET_NO_NEW_PRIVS = 38
SYS_SECCOMP = 317
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_TSYNC = 1
SECCOMP_FILTER_FLAG_SPEC_ALLOW = 4

# x86_64 system call numbers (arch/x86/entry/syscalls/syscall_64.tbl)
NR = dict(open=2, ioctl=16, clone=56, fork=57, vfork=58, kill=62, fcntl=72, truncate=76, ftruncate=77, chmod=90,
          fchmod=91, chown=92, fchown=93, lchown=94, rt_sigqueueinfo=129, utime=132, setpriority=141, setxattr=188,
          lsetxattr=189, fsetxattr=190, removexattr=197, lremovexattr=198, fremovexattr=199, tkill=200, tgkill=234,
          utimes=235, add_key=248, request_key=249, keyctl=250, ioprio_set=251, openat=257, fchownat=260,
          futimesat=261, fchmodat=268, utimensat=280, rt_tgsigqueueinfo=297, prlimit64=302, pidfd_send_signal=424,
          io_uring_setup=425, io_uring_enter=426, io_uring_register=427, pidfd_open=434, clone3=435, openat2=437,
          fchmodat2=452, setxattrat=463, removexattrat=466, socket=41)
CLONE_THREAD = 0x00010000
O_ACCMODE, O_WRONLY, O_RDWR, O_TRUNC = 3, 1, 2, 0o1000
TIOCSTI, TIOCLINUX, FIOSETOWN, SIOCSPGRP = 0x5412, 0x541C, 0x8901, 0x8902
F_SETOWN, F_SETSIG, F_SETOWN_EX = 8, 10, 15
AF_UNIX, AF_NETLINK = 1, 16
PRIO_PROCESS, IOPRIO_WHO_PROCESS = 0, 1

# component fence / fence0: the calls denied outright, with their errno
_FENCE = (("truncate", errno.EACCES), ("ftruncate", errno.EACCES), ("openat2", errno.ENOSYS),
          ("io_uring_setup", errno.ENOSYS), ("io_uring_enter", errno.ENOSYS), ("io_uring_register", errno.ENOSYS),
          ("chmod", errno.EPERM), ("fchmod", errno.EPERM), ("fchmodat", errno.EPERM), ("fchmodat2", errno.EPERM),
          ("chown", errno.EPERM), ("fchown", errno.EPERM), ("lchown", errno.EPERM), ("fchownat", errno.EPERM),
          ("utime", errno.EPERM), ("utimes", errno.EPERM), ("futimesat", errno.EPERM), ("utimensat", errno.EPERM),
          ("setxattr", errno.ENOTSUP), ("lsetxattr", errno.ENOTSUP), ("fsetxattr", errno.ENOTSUP),
          ("setxattrat", errno.ENOTSUP), ("removexattr", errno.ENOTSUP), ("lremovexattr", errno.ENOTSUP),
          ("fremovexattr", errno.ENOTSUP), ("removexattrat", errno.ENOTSUP),
          ("add_key", errno.EPERM), ("request_key", errno.EPERM), ("keyctl", errno.EPERM))
# fence0: these return 0 without doing anything (mode and times of a file never change)
META_NOOP = ("chmod", "fchmod", "fchmodat", "fchmodat2", "utime", "utimes", "futimesat", "utimensat")


class SeccompUnavailable(OSError):
    """The filter cannot be installed here (not Linux x86-64, or the kernel refused it)."""


def parse(policy):
    """{'base': 'fence' | 'fence0', 'components': set} of a policy string; ValueError for anything else"""
    parts = [p for p in str(policy).split("+") if p]
    if not parts or parts[0] not in BASES:
        raise ValueError(f"seccomp policy {policy!r}: fence or fence0, then + any of {COMPONENTS}")
    comps = parts[1:]
    if len(set(comps)) != len(comps) or any(c not in COMPONENTS for c in comps) or {"net", "net0"} <= set(comps):
        raise ValueError(f"seccomp policy {policy!r}: fence or fence0, then + any of {COMPONENTS} (net or net0)")
    return {"base": parts[0], "components": set(comps)}


class _Asm:
    """a list of BPF instructions with forward labels (jt / jf / a JA target may be a label)"""

    def __init__(self):
        self.ins, self.lab, self._n = [], {}, 0

    def new(self, stem):
        self._n += 1
        return f"{stem}{self._n}"

    def mark(self, name):
        self.lab[name] = len(self.ins)

    def ld(self, off):
        self.ins.append([LD_W_ABS, 0, 0, off])

    def and_(self, k):
        self.ins.append([AND_K, 0, 0, k])

    def ret(self, v):
        self.ins.append([RET_K, 0, 0, v & 0xFFFFFFFF])

    def j(self, code, k, jt=0, jf=0):
        self.ins.append([code, jt, jf, k & 0xFFFFFFFF])

    def resolve(self):
        out = []
        for i, (code, jt, jf, k) in enumerate(self.ins):
            if code == JA and isinstance(k, str):
                k = self.lab[k] - i - 1
            if isinstance(jt, str):
                jt = self.lab[jt] - i - 1
            if isinstance(jf, str):
                jf = self.lab[jf] - i - 1
            if not (0 <= jt < 256 and 0 <= jf < 256 and k >= 0):
                raise ValueError(f"BPF jump out of range at {i}: {code:#x} {jt} {jf} {k}")
            out.append((code, jt, jf, k))
        return out


def build(policy=DEFAULT_POLICY, mode="errno", pid=None):
    """the BPF program of a policy: [(code, jt, jf, k)].  `mode` "errno" (a denial returns its errno) or "kill"
    (SECCOMP_RET_KILL_PROCESS: the diagnostic run).  `pid`: the worker's pid (component nosig; default this process --
    the worker itself when the launcher installs the filter right before it execs Blender: execve keeps the pid)."""
    p = parse(policy)
    if mode not in MODES:
        raise ValueError(f"seccomp mode {mode!r}: one of {MODES}")
    comps = p["components"]
    me = int(os.getpid() if pid is None else pid) & 0xFFFFFFFF

    def deny(e):
        return RET_KILL_PROCESS if mode == "kill" else (RET_ERRNO | (e & 0xFFFF))

    a = _Asm()
    a.ld(OFF_ARCH)
    a.j(JEQ_K, AUDIT_ARCH_X86_64, jt=1, jf=0)
    a.ret(RET_KILL_PROCESS)                       # another ABI (int 0x80): its numbers are not this table's
    a.ld(OFF_NR)
    a.j(JGE_K, X32_SYSCALL_BIT, jt=0, jf=1)
    a.ret(RET_ERRNO | errno.ENOSYS)               # x32 numbers (an errno always: a kernel may probe with nr = -1)

    def arg_rule(name, argi, test):
        """`test(a, bad)`: emit the checks on args[argi] (loaded) that jump to `bad` for a denial; else allow"""
        skip, reload_, bad = a.new("skip"), a.new("reload"), a.new("bad")
        a.j(JEQ_K, NR[name], jt=0, jf=skip)
        a.ld(_lo(argi))
        test(bad, reload_)
        a.mark(bad)
        a.ret(deny(errno.EPERM))
        a.mark(reload_)
        a.ld(OFF_NR)
        a.mark(skip)

    def pid_not_me(bad, ok):                      # args[i] is neither 0 nor the worker's pid -> bad
        a.j(JEQ_K, me, jt=ok, jf=0)
        a.j(JEQ_K, 0, jt=ok, jf=bad)

    # ---- fence / fence0
    for name, e in _FENCE:
        a.j(JEQ_K, NR[name], jt=0, jf=1)
        # fence0: chmod / utime are skipped and return 0 (SECCOMP_RET_ERRNO with errno 0); the kill mode still kills
        a.ret(RET_ERRNO if (p["base"] == "fence0" and name in META_NOOP and mode != "kill") else deny(e))
    for name, argi in (("open", 1), ("openat", 2)):          # O_TRUNC without a write access mode
        skip, reload_ = a.new("skip"), a.new("reload")
        a.j(JEQ_K, NR[name], jt=0, jf=skip)
        a.ld(_lo(argi))
        a.j(JSET_K, O_TRUNC, jt=0, jf=reload_)
        a.and_(O_ACCMODE)
        a.j(JEQ_K, O_WRONLY, jt=reload_, jf=0)
        a.j(JEQ_K, O_RDWR, jt=reload_, jf=0)
        a.ret(deny(errno.EACCES))
        a.mark(reload_)
        a.ld(OFF_NR)
        a.mark(skip)
    arg_rule("kill", 0, lambda bad, ok: a.j(JEQ_K, 0xFFFFFFFF, jt=bad, jf=ok))        # kill(-1, sig)
    arg_rule("ioctl", 1, lambda bad, ok: (a.j(JEQ_K, TIOCSTI, jt=bad, jf=0),
                                          a.j(JEQ_K, TIOCLINUX, jt=bad, jf=ok)))
    # ---- net / net0
    if comps & {"net", "net0"}:
        skip, reload_ = a.new("skip"), a.new("reload")
        a.j(JEQ_K, NR["socket"], jt=0, jf=skip)
        if "net" in comps:
            a.ld(_lo(0))
            a.j(JEQ_K, AF_UNIX, jt=reload_, jf=0)
            a.j(JEQ_K, AF_NETLINK, jt=reload_, jf=0)
        a.ret(deny(errno.EACCES))
        a.mark(reload_)
        a.ld(OFF_NR)
        a.mark(skip)
    # ---- noproc
    if "noproc" in comps:
        for name in ("fork", "vfork"):
            a.j(JEQ_K, NR[name], jt=0, jf=1)
            a.ret(deny(errno.EPERM))
        a.j(JEQ_K, NR["clone3"], jt=0, jf=1)
        a.ret(RET_ERRNO | errno.ENOSYS)           # ENOSYS in both modes: glibc then creates its threads with clone(2)
        arg_rule("clone", 0, lambda bad, ok: a.j(JSET_K, CLONE_THREAD, jt=ok, jf=bad))
    # ---- nosig
    if "nosig" in comps:
        for name in ("tkill", "pidfd_send_signal", "pidfd_open"):
            a.j(JEQ_K, NR[name], jt=0, jf=1)
            a.ret(deny(errno.EPERM))
        for name in ("kill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo"):   # first argument: the target
            arg_rule(name, 0, pid_not_me)
        arg_rule("fcntl", 1, lambda bad, ok: (a.j(JEQ_K, F_SETOWN, jt=bad, jf=0), a.j(JEQ_K, F_SETSIG, jt=bad, jf=0),
                                              a.j(JEQ_K, F_SETOWN_EX, jt=bad, jf=ok)))
        arg_rule("ioctl", 1, lambda bad, ok: (a.j(JEQ_K, FIOSETOWN, jt=bad, jf=0),
                                              a.j(JEQ_K, SIOCSPGRP, jt=bad, jf=ok)))
        for name, which_ok in (("setpriority", PRIO_PROCESS), ("ioprio_set", IOPRIO_WHO_PROCESS)):
            def which_who(bad, ok, which_ok=which_ok):     # (which, who): this process only
                a.j(JEQ_K, which_ok, jt=0, jf=bad)
                a.ld(_lo(1))
                pid_not_me(bad, ok)
            arg_rule(name, 0, which_who)

        def prlimit(bad, ok):                      # prlimit64(pid, res, new, old): another pid AND a new limit
            a.j(JEQ_K, me, jt=ok, jf=0)
            a.j(JEQ_K, 0, jt=ok, jf=0)
            a.ld(_lo(2))                           # `new` is a pointer: NULL in both halves = a read only
            a.j(JEQ_K, 0, jt=0, jf=bad)
            a.ld(_hi(2))
            a.j(JEQ_K, 0, jt=ok, jf=bad)
        arg_rule("prlimit64", 0, prlimit)
    a.ret(RET_ALLOW)
    return a.resolve()


def describe(policy=DEFAULT_POLICY):
    """the rule table of a policy (documentation and `geofunc doctor`)"""
    p = parse(policy)
    c = p["components"]
    rows = [{"syscall": n, "when": "always",
             "returns": "0 (no-op)" if p["base"] == "fence0" and n in META_NOOP else errno.errorcode[e]}
            for n, e in _FENCE]
    rows += [{"syscall": n, "when": "O_TRUNC and an access mode other than O_WRONLY / O_RDWR", "returns": "EACCES"}
             for n in ("open", "openat")]
    rows += [{"syscall": "kill", "when": "pid -1", "returns": "EPERM"},
             {"syscall": "ioctl", "when": "TIOCSTI / TIOCLINUX", "returns": "EPERM"}]
    if "net" in c:
        rows.append({"syscall": "socket", "when": "a domain other than AF_UNIX / AF_NETLINK", "returns": "EACCES"})
    if "net0" in c:
        rows.append({"syscall": "socket", "when": "always", "returns": "EACCES"})
    if "noproc" in c:
        rows += [{"syscall": n, "when": "always", "returns": "EPERM"} for n in ("fork", "vfork")]
        rows += [{"syscall": "clone3", "when": "always (glibc creates threads with clone)", "returns": "ENOSYS"},
                 {"syscall": "clone", "when": "flags without CLONE_THREAD", "returns": "EPERM"}]
    if "nosig" in c:
        rows += [{"syscall": n, "when": "always", "returns": "EPERM"} for n in ("tkill", "pidfd_send_signal", "pidfd_open")]
        rows += [{"syscall": n, "when": "a target other than 0 / the worker's pid", "returns": "EPERM"}
                 for n in ("kill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo")]
        rows += [{"syscall": "fcntl", "when": "F_SETOWN / F_SETSIG / F_SETOWN_EX", "returns": "EPERM"},
                 {"syscall": "ioctl", "when": "FIOSETOWN / SIOCSPGRP", "returns": "EPERM"},
                 {"syscall": "setpriority", "when": "another process, group or user", "returns": "EPERM"},
                 {"syscall": "ioprio_set", "when": "another process, group or user", "returns": "EPERM"},
                 {"syscall": "prlimit64", "when": "a new limit for another process", "returns": "EPERM"}]
    return {"policy": policy, "arch": "x86_64", "instructions": len(build(policy, pid=1)), "rules": rows,
            "other_abi": "int 0x80 (i386): the process is killed; x32 numbers: ENOSYS"}


def supported():
    """None when the filter can be installed here, else why not"""
    if not sys.platform.startswith("linux"):
        return "not Linux"
    m = os.uname().machine
    if m != "x86_64":
        return f"machine {m}: the filter's system-call table is x86_64's"
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return "a 32-bit interpreter"
    return None


def status():
    """{"mode": 0 | 1 | 2 (none / strict / filter), "filters": n or None} of this thread (/proc/self/status)"""
    out = {"mode": None, "filters": None}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Seccomp:"):
                    out["mode"] = int(line.split()[1])
                elif line.startswith("Seccomp_filters:"):
                    out["filters"] = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return out


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def install(policy=DEFAULT_POLICY, mode="errno", tsync=False, spec_allow=True, pid=None):
    """Install the filter on the calling thread (tsync: on every thread of the process).  Irreversible; inherited by
    new threads, children and across execve.  Sets NO_NEW_PRIVS.  -> the record "<policy>:<mode>:<length>:<spec>",
    also put into os.environ[ENV] (what a worker exec'd from here reads).  SeccompUnavailable when it cannot be
    installed.  A kernel that does not know SPEC_ALLOW (before 4.17) gets the filter without it (spec "mitigate")."""
    why = supported()
    if why:
        raise SeccompUnavailable(errno.ENOSYS, f"seccomp filter: {why}")
    prog = build(policy, mode, pid=pid)
    arr = (_SockFilter * len(prog))(*[_SockFilter(c, jt, jf, k) for c, jt, jf, k in prog])
    fprog = _SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        e = ctypes.get_errno()
        raise SeccompUnavailable(e, "prctl(NO_NEW_PRIVS): " + os.strerror(e))
    spec = "allow" if spec_allow else "mitigate"
    while True:
        flags = (SECCOMP_FILTER_FLAG_TSYNC if tsync else 0) | (SECCOMP_FILTER_FLAG_SPEC_ALLOW if spec == "allow" else 0)
        rc = libc.syscall(ctypes.c_long(SYS_SECCOMP), ctypes.c_uint(SECCOMP_SET_MODE_FILTER), ctypes.c_uint(flags),
                          ctypes.byref(fprog))
        if rc == 0:
            break
        e = ctypes.get_errno()
        if rc < 0 and e == errno.EINVAL and spec == "allow":
            spec = "mitigate"                      # a kernel before 4.17: no SPEC_ALLOW flag
            continue
        if rc > 0:                                 # TSYNC: the id of a thread that could not be synchronised
            raise SeccompUnavailable(errno.EBUSY, f"seccomp(TSYNC): thread {rc} could not be synchronised")
        raise SeccompUnavailable(e, f"seccomp(SET_MODE_FILTER): " + (os.strerror(e) if e else f"rc {rc}"))
    rec = f"{policy}:{mode}:{len(prog)}:{spec}"
    os.environ[ENV] = rec
    return rec


def ensure(policy=DEFAULT_POLICY):
    """The worker's check before its first program.  -> "<the launcher's policy>@launcher" when the launcher installed a
    filter (os.environ[ENV] names it and the process is filtered), "off" when the caller ran without the sandbox (ENV
    "off"), else this process installs `policy` itself on every thread (tsync) -> "<policy>@worker"; when that is not
    possible here "unavailable: <why>"."""
    have = os.environ.get(ENV, "")
    if have == "off":
        return "off"
    st = status()
    if st.get("mode") == 2 and have:          # the launcher installed its policy (it decides which: a diagnostic one too)
        return have.split(":")[0] + "@launcher"
    try:
        install(policy, "errno", tsync=True)
    except (SeccompUnavailable, ValueError) as e:
        return f"unavailable: {e}"[:200]
    return policy + "@worker"


if __name__ == "__main__":
    import json
    pol = sys.argv[sys.argv.index("--policy") + 1] if "--policy" in sys.argv else DEFAULT_POLICY
    print(json.dumps(describe(pol), indent=1))
