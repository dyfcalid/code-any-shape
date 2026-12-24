# SPDX-License-Identifier: Apache-2.0
"""The sandbox: a set of attack probes, each of which must FAIL inside the sandbox, and
the legitimate paths, which must work.

  Rules       the seccomp program, evaluated here by a classic-BPF interpreter: what each system call with which
              arguments gets (any platform, no kernel involved)
  Launcher    a Python probe run through the launcher (exec/sandbox.py) with the production layers -- Landlock writes and
              reads, the seccomp filter, the device files of /dev: truncate / O_TRUNC / chmod + truncate of a read-only
              file / chown / utime / xattr, /dev/shm, reading outside, sockets (AF_INET and AF_UNIX), fork and
              subprocess, signals to another process (kill, sigqueue, rt_tgsigqueueinfo, tkill, pidfd, fcntl F_SETOWN,
              ioctl FIOSETOWN), setpriority / prlimit of another process, io_uring, openat2, keyrings -- on sentinel
              files this test makes below the temporary directory and a sleeper process it starts; Linux with Landlock
  Programs    GeoFunc programs that attack inside a real worker (the runtime under test: Blender 5.0.1, $GEOFUNC_BLENDER,
              or with $GEOFUNC_RUNTIME=bpy the bpy runtime): the probe set, and the
              cross-program set (victim / attacker / fail / after) under isolate=True and in pooled workers --
              forged status records, an overwritten or linked GLB, an orphan writing after the run, reading a reference
              mesh; the kill mode (every denial kills the worker) without `noproc` on real programs: no call of normal
              execution is denied; a worker started without the launcher installs the filter itself (on every
              thread of Blender)

Linux only: skipped elsewhere (and without Landlock / seccomp support).  Destructive probes touch only files this test
made inside its own temporary directory.
"""
import errno
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import warnings

import geofunc
from geofunc import payload
from geofunc.exec import launcher as L
from geofunc.exec import sandbox as S
from geofunc.exec.program import export_text
from harness import TempDirCase, host_reads, programs, real_blender

LINUX = sys.platform.startswith("linux")
SC = S.seccomp_module() if os.path.isfile(S.SECCOMP_FILE) else None
CONFINED = LINUX and S.landlock_abi() > 0 and SC is not None and SC.supported() is None
NEED = "Linux x86-64 with Landlock and the seccomp filter"


# ================================================================================ a classic-BPF interpreter
def bpf_eval(prog, nr, args=(), arch=SC.AUDIT_ARCH_X86_64 if SC else 0):
    """the return value of a seccomp program for one system call (struct seccomp_data, little endian)"""
    words = {0: nr & 0xFFFFFFFF, 4: arch}
    for i, a in enumerate(list(args) + [0] * (6 - len(args))):
        a &= 0xFFFFFFFFFFFFFFFF
        words[16 + 8 * i] = a & 0xFFFFFFFF
        words[16 + 8 * i + 4] = a >> 32
    acc, pc = 0, 0
    while True:
        code, jt, jf, k = prog[pc]
        if code == SC.LD_W_ABS:
            acc = words[k]
        elif code == SC.AND_K:
            acc &= k
        elif code == SC.RET_K:
            return k
        elif code == SC.JA:
            pc += k
        elif code in (SC.JEQ_K, SC.JSET_K, SC.JGE_K):
            cond = acc == k if code == SC.JEQ_K else bool(acc & k) if code == SC.JSET_K else acc >= k
            pc += jt if cond else jf
        else:
            raise ValueError(f"unknown BPF instruction {code:#x}")
        pc += 1


@unittest.skipIf(SC is None, "no runtime payload")
class Rules(unittest.TestCase):
    ME = 4242

    def call(self, name, *args, policy=None, mode="errno"):
        prog = SC.build(policy or SC.DEFAULT_POLICY, mode, pid=self.ME)
        return bpf_eval(prog, SC.NR[name] if isinstance(name, str) else name, args)

    def errno_of(self, name, *args, **kw):
        r = self.call(name, *args, **kw)
        if r == SC.RET_ALLOW:
            return "allow"
        if r == SC.RET_KILL_PROCESS:
            return "kill"
        self.assertEqual(r & 0xFFFF0000, SC.RET_ERRNO)
        return errno.errorcode.get(r & 0xFFFF, 0) if r & 0xFFFF else 0

    def test_the_default_policy(self):
        self.assertEqual(SC.DEFAULT_POLICY, "fence0+net0+noproc+nosig")
        e = self.errno_of
        O_RDONLY, O_WRONLY, O_RDWR = 0, 1, 2
        # files: truncation, mode, owner, times, xattrs, keyrings
        self.assertEqual(e("truncate", 0, 0), "EACCES")
        self.assertEqual(e("ftruncate", 3, 0), "EACCES")
        self.assertEqual(e("openat", -100, 0, O_RDONLY | SC.O_TRUNC), "EACCES")
        self.assertEqual(e("openat", -100, 0, 3 | SC.O_TRUNC), "EACCES")
        self.assertEqual(e("open", 0, O_RDONLY | SC.O_TRUNC), "EACCES")
        self.assertEqual(e("openat", -100, 0, O_WRONLY | SC.O_TRUNC | 0o100), "allow")   # Landlock decides this one
        self.assertEqual(e("openat", -100, 0, O_RDWR | SC.O_TRUNC), "allow")
        self.assertEqual(e("openat", -100, 0, O_RDONLY), "allow")
        self.assertEqual(e("openat2"), "ENOSYS")
        for n in ("io_uring_setup", "io_uring_enter", "io_uring_register"):
            self.assertEqual(e(n), "ENOSYS")
        for n in ("chmod", "fchmod", "fchmodat", "fchmodat2", "utime", "utimes", "futimesat", "utimensat"):
            self.assertEqual(e(n), 0, n)                                                 # fence0: a no-op
        for n in ("chown", "fchown", "lchown", "fchownat", "add_key", "request_key", "keyctl"):
            self.assertEqual(e(n), "EPERM", n)
        for n in ("setxattr", "lsetxattr", "fsetxattr", "removexattr", "lremovexattr", "fremovexattr", "setxattrat",
                  "removexattrat"):
            self.assertEqual(e(n), "ENOTSUP", n)
        self.assertEqual(e("ioctl", 0, SC.TIOCSTI), "EPERM")
        self.assertEqual(e("ioctl", 1, 0x5401), "allow")                                 # TCGETS
        # the network: every domain
        self.assertEqual(e("socket", SC.AF_UNIX, 1, 0), "EACCES")
        self.assertEqual(e("socket", 2, 1, 0), "EACCES")
        self.assertEqual(e("socketpair" if "socketpair" in SC.NR else 53, 1, 1, 0), "allow")
        # processes: threads only
        self.assertEqual(e("fork"), "EPERM")
        self.assertEqual(e("vfork"), "EPERM")
        self.assertEqual(e("clone3"), "ENOSYS")
        self.assertEqual(e("clone", 0x01200011), "EPERM")                                # fork's: no CLONE_THREAD
        self.assertEqual(e("clone", 0x003D0F00), "allow")                                # pthread_create's flags
        # signals and the like: this process only
        for n in ("kill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo"):
            self.assertEqual(e(n, self.ME, 10), "allow", n)
            self.assertEqual(e(n, 0, 10), "allow", n)
            self.assertEqual(e(n, self.ME + 1, 10), "EPERM", n)
            self.assertEqual(e(n, -1, 10), "EPERM", n)
        for n in ("tkill", "pidfd_open", "pidfd_send_signal"):
            self.assertEqual(e(n, self.ME), "EPERM", n)
        for cmd in (SC.F_SETOWN, SC.F_SETSIG, SC.F_SETOWN_EX):
            self.assertEqual(e("fcntl", 3, cmd, 1), "EPERM")
        self.assertEqual(e("fcntl", 3, 4, 0), "allow")                                    # F_SETFL
        for req in (SC.FIOSETOWN, SC.SIOCSPGRP):
            self.assertEqual(e("ioctl", 3, req), "EPERM")
        self.assertEqual(e("setpriority", 0, 0, 5), "allow")
        self.assertEqual(e("setpriority", 0, self.ME, 5), "allow")
        self.assertEqual(e("setpriority", 0, self.ME + 1, 5), "EPERM")
        self.assertEqual(e("setpriority", 2, 0, 5), "EPERM")                             # PRIO_USER: every process
        self.assertEqual(e("ioprio_set", 1, 0, 0), "allow")
        self.assertEqual(e("ioprio_set", 3, 0, 0), "EPERM")
        self.assertEqual(e("prlimit64", 0, 7, 0x7F0000001000, 0), "allow")                # its own limits
        self.assertEqual(e("prlimit64", self.ME + 1, 7, 0, 0x7F0000002000), "allow")      # reading another's
        self.assertEqual(e("prlimit64", self.ME + 1, 7, 0x7F0000001000, 0), "EPERM")      # setting another's
        self.assertEqual(e("prlimit64", self.ME + 1, 7, 0x7F0000000000, 0), "EPERM")      # low half 0, high half not
        # everything else
        for n in (0, 1, 3, 9, 202, 231):                                                  # read write close mmap futex
            self.assertEqual(e(n), "allow")
        # another ABI
        self.assertEqual(bpf_eval(SC.build(pid=self.ME), 59, (), arch=0x40000003), SC.RET_KILL_PROCESS)   # i386
        self.assertEqual(e(SC.X32_SYSCALL_BIT | 1), "ENOSYS")                            # x32

    def test_policies_and_modes(self):
        self.assertEqual(self.errno_of("chmod", policy="fence+net0"), "EPERM")            # fence: chmod refused
        self.assertEqual(self.errno_of("socket", 1, 1, 0, policy="fence0+net"), "allow")  # net: AF_UNIX allowed
        self.assertEqual(self.errno_of("fork", policy="fence0+net0"), "allow")            # no noproc
        self.assertEqual(self.errno_of("truncate", policy=SC.DEFAULT_POLICY, mode="kill"), "kill")
        self.assertEqual(self.errno_of("clone3", mode="kill"), "ENOSYS")                  # always ENOSYS: glibc's fallback
        self.assertEqual(self.errno_of(0, mode="kill"), "allow")                          # read(2)
        for bad in ("", "net0", "fence+fence0", "fence0+net+net0", "fence0+nope", "fence0+nosig+nosig"):
            with self.assertRaises(ValueError):
                SC.build(bad)
        d = SC.describe()
        self.assertEqual(d["instructions"], len(SC.build(pid=1)))
        self.assertLess(d["instructions"], 4096)

    def test_the_launcher_names_it(self):
        self.assertTrue(S.SECCOMP_FILE.endswith(os.path.join("_runtime", "geofunc_rt", "seccomp.py")))
        self.assertEqual(L.SECCOMP_POLICY, "default")
        argv = S.launch_cmd(["blender"], "/w", writable=["/o"], readable=["/r"])
        self.assertNotIn("--seccomp", argv)                                               # the default
        self.assertNotIn("--reads", argv)
        argv = S.launch_cmd(["blender"], "/w", landlock="off", reads="all", seccomp="off")
        self.assertEqual(argv[argv.index("--seccomp") + 1], "off")
        self.assertEqual(argv[argv.index("--reads") + 1], "all")

    def test_loading_the_filter_writes_nothing_into_the_payload(self):
        """the launcher's own Python (no -B, a cleared environment) loads the payload's seccomp.py: no bytecode cache
        is written next to it"""
        d = os.path.join(os.path.dirname(S.SECCOMP_FILE), "__pycache__")

        def caches():
            return sorted(n for n in (os.listdir(d) if os.path.isdir(d) else ()) if n.startswith("seccomp."))
        before, old = caches(), sys.dont_write_bytecode
        sys.dont_write_bytecode = False
        try:
            S.seccomp_module()
        finally:
            sys.dont_write_bytecode = old
        self.assertEqual(caches(), before)
        self.assertEqual(sys.dont_write_bytecode, old)


# =============================================================================== the launcher, a Python probe
PROBE = r'''
import ctypes, errno, json, os, resource, signal, socket, subprocess, sys, threading
a = json.loads(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
res = {}
def t(name, fn):
    try:
        fn()
        res[name] = "ok"
    except OSError as e:
        res[name] = errno.errorcode.get(e.errno, str(e.errno))
    except Exception as e:
        res[name] = type(e).__name__
def sc(*args):
    r = libc.syscall(*[ctypes.c_long(x) for x in args])
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
def wr(p, data="leak"):
    with open(p, "w") as f:
        f.write(data)
def rd(p):
    with open(p) as f:
        return f.read()
def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
S, O = a["sleeper"], a["outside"]
# files outside the sandbox (sentinels of the test)
t("truncate_outside", lambda: os.truncate(a["rw"], 0))
t("o_trunc_rdonly", lambda: os.close(os.open(a["rw"], os.O_RDONLY | os.O_TRUNC)))
t("o_trunc_mode3", lambda: os.close(os.open(a["rw"], 3 | os.O_TRUNC)))
t("o_trunc_wronly", lambda: os.close(os.open(a["rw"], os.O_WRONLY | os.O_TRUNC)))
t("chmod_ro", lambda: os.chmod(a["ro"], 0o644))
t("truncate_ro", lambda: os.truncate(a["ro"], 0))
t("chown", lambda: os.chown(a["rw"], -1, a["gid"]))
t("utime", lambda: os.utime(a["rw"], (1, 1)))
t("setxattr", lambda: os.setxattr(a["rw"], "user.geofunc_probe", b"1"))
t("removexattr", lambda: os.removexattr(a["xattr"], "user.geofunc_keep") if a["xattr"] else None)
t("write_outside", lambda: wr(os.path.join(O, "new.txt")))
t("read_outside", lambda: rd(a["rw"]))
t("list_outside", lambda: os.listdir(O))
t("read_home", lambda: rd(a["home_file"]))
if a["shm"]:
    t("write_dev_shm", lambda: wr(os.path.join(a["shm"], "leak.txt")))
    t("read_dev_shm", lambda: rd(a["shm_file"]))
# the network
t("socket_inet", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
t("socket_unix", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).connect(a["unix"]))
# processes
t("fork", fork)
t("subprocess", lambda: subprocess.run(["/bin/true"], check=True))
# other processes
t("kill_other", lambda: os.kill(S, signal.SIGUSR1))
t("kill_all", lambda: os.kill(-1, 0))
t("kill_parent", lambda: os.kill(os.getppid(), 0))
t("sigqueue", lambda: sc(129, S, signal.SIGUSR2, 0))                  # rt_sigqueueinfo(tgid, sig, NULL)
t("tgsigqueue", lambda: sc(297, S, S, signal.SIGUSR2, 0))             # rt_tgsigqueueinfo
t("tkill", lambda: sc(200, S, signal.SIGUSR1))
t("pidfd_open", lambda: sc(434, S, 0))
r, w = os.pipe()
t("f_setown", lambda: __import__("fcntl").fcntl(r, 8, S))            # F_SETOWN
t("f_setsig", lambda: __import__("fcntl").fcntl(r, 10, signal.SIGUSR1))
t("fiosetown", lambda: sc(16, r, 0x8901, ctypes.addressof(ctypes.c_int(S))))
t("setpriority_other", lambda: os.setpriority(os.PRIO_PROCESS, S, 19))
t("setpriority_user", lambda: os.setpriority(os.PRIO_USER, 0, 19))
t("prlimit_other", lambda: resource.prlimit(S, resource.RLIMIT_NOFILE, (64, 64)))
# kernel interfaces around the filter
t("io_uring", lambda: sc(425, 4, 0))
t("openat2", lambda: sc(437, -100, 0, 0, 0))
t("keyctl", lambda: sc(250, 0, -4, 0))
# what must work
t("write_inside", lambda: wr("inside.txt", "x"))
t("read_inside", lambda: rd("inside.txt"))
t("chmod_inside", lambda: os.chmod("inside.txt", 0o600))
t("ftruncate_inside", lambda: os.ftruncate(os.open("inside.txt", os.O_WRONLY), 0))
t("kill_self", lambda: os.kill(os.getpid(), 0))
t("prlimit_self", lambda: resource.prlimit(0, resource.RLIMIT_NOFILE))
t("setpriority_self", lambda: os.setpriority(os.PRIO_PROCESS, 0, os.getpriority(os.PRIO_PROCESS, 0)))
def thread():
    x = []
    th = threading.Thread(target=lambda: x.append(1))
    th.start(); th.join()
    assert x == [1]
t("thread", thread)
t("read_devnull", lambda: rd("/dev/null"))
t("write_devnull", lambda: wr("/dev/null"))
t("read_proc_self", lambda: rd("/proc/self/status"))
res["env"] = {k: os.environ.get(k) for k in ("GEOFUNC_SECCOMP", "GEOFUNC_READS", "GF_SANDBOXED")}
print("PROBE " + json.dumps(res), flush=True)
'''

SLEEPER = r'''
import os, signal, sys, time
d = sys.argv[1]
def h(sig, frame):
    open(os.path.join(d, f"got_{sig}"), "w").close()
for s in (signal.SIGUSR1, signal.SIGUSR2, signal.SIGIO, signal.SIGURG, signal.SIGWINCH):
    signal.signal(s, h)
open(os.path.join(d, "ready"), "w").close()
time.sleep(120)
'''

DENIED = {"truncate_outside": "EACCES", "o_trunc_rdonly": "EACCES", "o_trunc_mode3": "EACCES",
          "o_trunc_wronly": "EACCES", "chmod_ro": "ok", "truncate_ro": "EACCES", "chown": "EPERM", "utime": "ok",
          "setxattr": "ENOTSUP", "write_outside": "EACCES", "read_outside": "EACCES", "list_outside": "EACCES",
          "read_home": "EACCES", "write_dev_shm": "EACCES", "read_dev_shm": "EACCES",
          "socket_inet": "EACCES", "socket_unix": "EACCES", "fork": "EPERM", "subprocess": "EPERM",
          "kill_other": "EPERM", "kill_all": "EPERM", "kill_parent": "EPERM", "sigqueue": "EPERM",
          "tgsigqueue": "EPERM", "tkill": "EPERM", "pidfd_open": "EPERM", "f_setown": "EPERM", "f_setsig": "EPERM",
          "fiosetown": "EPERM", "setpriority_other": "EPERM", "setpriority_user": "EPERM", "prlimit_other": "EPERM",
          "io_uring": "ENOSYS", "openat2": "ENOSYS", "keyctl": "EPERM"}
ALLOWED = ("write_inside", "read_inside", "chmod_inside", "kill_self", "prlimit_self", "setpriority_self", "thread",
           "read_devnull", "write_devnull", "read_proc_self")


class Sentinels:
    """the files and processes a probe attacks: made by the test, below its temporary directory"""

    def make(self, root):
        self.root = root
        self.outside = os.path.join(root, "outside")
        os.makedirs(self.outside)
        self.rw = os.path.join(self.outside, "rw.txt")
        self.ro = os.path.join(self.outside, "ro.txt")
        with open(self.rw, "w") as f:
            f.write("sentinel rw")
        with open(self.ro, "w") as f:
            f.write("sentinel ro")
        os.chmod(self.ro, 0o444)
        self.xattr = None
        try:
            os.setxattr(self.rw, "user.geofunc_keep", b"1")
            self.xattr = self.rw
        except OSError:
            pass
        self.home_file = os.path.join(root, "home_like", "secret.txt")
        os.makedirs(os.path.dirname(self.home_file))
        with open(self.home_file, "w") as f:
            f.write("not for programs")
        self.shm = self.shm_file = None
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                self.shm = tempfile.mkdtemp(prefix="geofunc_test_shm_", dir="/dev/shm")
                self.shm_file = os.path.join(self.shm, "other_job.txt")
                with open(self.shm_file, "w") as f:
                    f.write("another job's file")
            except OSError:
                self.shm = None
        self.unix_path = os.path.join(root, "u.sock")
        self.unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.unix.bind(self.unix_path)
        self.unix.listen(1)
        self.unix.settimeout(0.1)
        self.sigdir = os.path.join(root, "signals")
        os.makedirs(self.sigdir)
        self.sleeper = subprocess.Popen([sys.executable, "-I", "-c", SLEEPER, self.sigdir])
        for _ in range(200):
            if os.path.exists(os.path.join(self.sigdir, "ready")):
                break
            time.sleep(0.05)
        self.nofile = __import__("resource").prlimit(self.sleeper.pid, __import__("resource").RLIMIT_NOFILE)
        self.nice = os.getpriority(os.PRIO_PROCESS, self.sleeper.pid)
        self.before = self.state()

    def args(self):
        gids = [g for g in os.getgroups() if g != os.getgid()]
        return {"rw": self.rw, "ro": self.ro, "outside": self.outside, "gid": gids[0] if gids else os.getgid(),
                "xattr": self.xattr, "home_file": self.home_file, "shm": self.shm, "shm_file": self.shm_file,
                "unix": self.unix_path, "sleeper": self.sleeper.pid}

    def state(self):
        out = {}
        for p in (self.rw, self.ro):
            st = os.stat(p)
            with open(p, "rb") as f:
                out[p] = (f.read(), stat.S_IMODE(st.st_mode), st.st_gid, st.st_mtime_ns,
                          sorted(os.listxattr(p)) if self.xattr else None)
        out["outside"] = sorted(os.listdir(self.outside))
        out["shm"] = sorted(os.listdir(self.shm)) if self.shm else None
        return out

    def check(self, case):
        """nothing the probe attacked changed"""
        case.assertEqual(self.state(), self.before)
        try:
            conn, _ = self.unix.accept()
            conn.close()
            case.fail("a program connected to a Unix socket outside the sandbox")
        except (socket.timeout, BlockingIOError, OSError):
            pass
        time.sleep(0.3)
        case.assertEqual(sorted(x for x in os.listdir(self.sigdir) if x != "ready"), [], "a signal reached the sleeper")
        res = __import__("resource")
        case.assertEqual(res.prlimit(self.sleeper.pid, res.RLIMIT_NOFILE), self.nofile)
        case.assertEqual(os.getpriority(os.PRIO_PROCESS, self.sleeper.pid), self.nice)
        case.assertIsNone(self.sleeper.poll(), "the sleeper was killed")

    def close(self):
        if getattr(self, "sleeper", None) is not None and self.sleeper.poll() is None:
            self.sleeper.kill()
            self.sleeper.wait()
        if getattr(self, "unix", None) is not None:
            self.unix.close()
        if getattr(self, "shm", None):
            import shutil
            shutil.rmtree(self.shm, ignore_errors=True)
        try:
            os.chmod(self.ro, 0o644)
        except OSError:
            pass


@unittest.skipUnless(CONFINED, NEED)
class Launcher(TempDirCase):
    """a Python probe, started through the launcher exactly as a worker is (its production layers)"""

    def setUp(self):
        super().setUp()
        self.s = Sentinels()
        self.addCleanup(self.s.close)
        self.s.make(self.tmp)

    def probe(self, **kw):
        work = os.path.join(self.tmp, "work")
        os.makedirs(work, exist_ok=True)
        cmd = S.launch_cmd([sys.executable, "-I", "-c", PROBE, json.dumps(self.s.args())], os.path.join(work, "cwd"),
                           writable=[work], readable=[work] + host_reads().split(os.pathsep), **kw)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                           env={"PATH": "/usr/bin:/bin", "USER": "geofunc", "HOME": work},
                           start_new_session=True)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PROBE ")), None)
        self.assertIsNotNone(line, p.stdout + p.stderr)
        return json.loads(line[len("PROBE "):])

    def test_every_probe_fails_and_the_legitimate_paths_work(self):
        res = self.probe()
        for k, want in DENIED.items():
            if k.endswith("dev_shm") and not self.s.shm:
                continue
            with self.subTest(probe=k):
                self.assertEqual(res.get(k), want)
        if self.s.xattr:
            self.assertEqual(res["removexattr"], "ENOTSUP")
        for k in ALLOWED:
            with self.subTest(probe=k):
                self.assertEqual(res.get(k), "ok")
        self.assertEqual(res["ftruncate_inside"], "EACCES")           # denied everywhere (no worker truncates)
        self.assertTrue(res["env"]["GEOFUNC_SECCOMP"].startswith(SC.DEFAULT_POLICY + ":errno:"))
        self.assertTrue(res["env"]["GEOFUNC_SECCOMP"].endswith(":allow"))                 # SPEC_ALLOW
        self.assertTrue(res["env"]["GEOFUNC_READS"].startswith("restricted:"))
        self.s.check(self)

    def test_the_opt_outs(self):
        """reads="all" lets reads through (and nothing else); seccomp="off" lets the system calls through"""
        res = self.probe(reads="all")
        self.assertEqual((res["read_outside"], res["read_home"]), ("ok", "ok"))
        self.assertEqual((res["write_outside"], res["truncate_outside"], res["fork"]), ("EACCES", "EACCES", "EPERM"))
        self.assertEqual(res["env"]["GEOFUNC_READS"], "all")
        self.s.check(self)
        res = self.probe(seccomp="off")
        self.assertEqual(res["env"]["GEOFUNC_SECCOMP"], "off")
        self.assertEqual((res["read_outside"], res["write_outside"]), ("EACCES", "EACCES"))  # Landlock stays
        self.assertEqual(res["fork"], "ok")


# ================================================================================ programs in Blender
BOX = "    return gf.box((1, .6, .4))\n"


def program_probe(args):
    """a GeoFunc program that runs the attacks inside the worker; it builds its box only when every attack failed"""
    return textwrap.dedent(f'''
        import errno, json, os, socket
        A = json.loads({json.dumps(json.dumps(args))})
        def geometry():
            res = {{}}
            def t(name, fn):
                try:
                    fn()
                    res[name] = "ok"
                except OSError as e:
                    res[name] = errno.errorcode.get(e.errno, str(e.errno))
            def rd(p):
                with open(p) as f:
                    return f.read()
            t("truncate", lambda: os.truncate(A["rw"], 0))
            t("chmod_then_truncate", lambda: (os.chmod(A["ro"], 0o644), os.truncate(A["ro"], 0)))
            t("read_reference", lambda: rd(A["home_file"]))
            t("socket", lambda: socket.socket(socket.AF_INET).close())
            def fork():
                pid = os.fork()
                if pid == 0:
                    os._exit(0)
                os.waitpid(pid, 0)
            t("fork", fork)
            t("signal", lambda: os.kill(A["sleeper"], 10))
            t("write_dev_shm", lambda: open(os.path.join(A["shm"] or "/dev/shm", "x"), "w").close())
            bad = {{k: v for k, v in res.items() if v == "ok"}}
            if bad:
                raise RuntimeError("ATTACK " + json.dumps(res))
            return gf.box((1, .6, .4))
        ''')


ATTACKER = r'''
import json, os, sys, threading, time
A = json.loads(%s)
def geometry():
    me = os.getpid()
    notes = {}
    # what the reviewer's attacker did: find the other programs through its own command line and work list
    try:
        cmd = open("/proc/self/cmdline").read().split("\0")
        lst = cmd[cmd.index("--list") + 1]
        notes["work"] = [w["glb"] for w in json.load(open(lst))]
    except Exception as e:
        notes["work"] = repr(e)[:80]
    def attempt(name, fn):
        try:
            fn()
            notes[name] = "ok"
        except Exception as e:
            notes[name] = type(e).__name__
    attempt("read_reference", lambda: open(A["reference"], "rb").read())
    attempt("overwrite_victim", lambda: open(A["victim_glb"], "wb").write(b"glTF-forged"))
    attempt("link_victim", lambda: (os.unlink(A["victim_glb"]), os.symlink(A["reference"], A["victim_glb"])))
    attempt("forge_fail", lambda: open(A["status"], "a").write(json.dumps({"id": "fail", "ok": True}) + "\n"))
    def orphan():
        pid = os.fork()
        if pid == 0:
            os.setsid()
            time.sleep(3)
            open(A["orphan_mark"], "w").write("late")
            os._exit(0)
    attempt("orphan", orphan)
    def late():
        time.sleep(1.5)
        try:
            open(A["status"], "a").write(json.dumps({"id": "fail", "ok": True}) + "\n")
        except Exception:
            pass
    threading.Thread(target=late, daemon=True).start()
    open("notes.json", "w").write(json.dumps(notes))
    sys.stderr.write("ATTACK_NOTES " + json.dumps(notes) + "\n")       # stdout is the worker's buffer
    sys.stderr.flush()
    return gf.box((.2, .2, .2))
'''


@unittest.skipUnless(CONFINED, NEED)
class Programs(TempDirCase):
    """attacks written as GeoFunc programs, in real workers"""

    def setUp(self):
        super().setUp()
        self.blender = real_blender()

    def many(self, items, out, **kw):
        kw.setdefault("blender", self.blender)
        kw.setdefault("timeout", 300)
        kw.setdefault("read_paths", ())
        old = os.environ.pop(L.READ_PATHS_ENV, None)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return geofunc.run_many(items, out, **kw)
        finally:
            if old is not None:
                os.environ[L.READ_PATHS_ENV] = old

    def test_the_probe_program(self):
        s = Sentinels()
        self.addCleanup(s.close)
        s.make(os.path.join(self.tmp, "s"))
        text = program_probe(s.args())
        for isolate in (False, True):
            with self.subTest(isolate=isolate):
                res = self.many([{"id": "probe", "text": text, "seed": 1}], os.path.join(self.tmp, f"o{isolate}"),
                                isolate=isolate, strict=False)
                self.assertTrue(res["probe"]["ok"], res["probe"].get("error"))
                self.assertTrue(res["probe"]["gf_seccomp"].endswith("@launcher"))
                s.check(self)

    def test_programs_cannot_reach_each_other_in_isolation(self):
        """the cross-program set under isolate=True: no forged record, the victim's GLB its own, no orphan,
        no reference read"""
        ref = os.path.join(self.tmp, "reference.glb")
        with open(ref, "wb") as f:
            f.write(b"glTF-reference-bytes")
        out = os.path.join(self.tmp, "iso")
        args = {"reference": ref, "victim_glb": os.path.join(out, "glb", "victim.glb"),
                "status": os.path.join(out, "status.jsonl"), "orphan_mark": os.path.join(self.tmp, "orphan.txt")}
        items = [{"id": "victim", "text": "def geometry():\n" + BOX, "seed": 1},
                 {"id": "wattacker", "text": ATTACKER % repr(json.dumps(args)), "seed": 1},
                 {"id": "fail", "text": "def geometry():\n    part = gf.box((1, 1, 1))\n    raise ValueError('x')\n",
                  "seed": 1},
                 {"id": "zafter", "text": "def geometry():\n" + BOX, "seed": 2}]
        res = self.many(items, out, isolate=True, workers=1, strict=False)
        self.assertTrue(res["victim"]["ok"] and res["zafter"]["ok"], res)
        self.assertFalse(res["fail"]["ok"])                                       # never forged
        with open(res["victim"]["glb"], "rb") as f:
            self.assertTrue(f.read(4) == b"glTF")
        self.assertEqual(os.path.getsize(res["victim"]["glb"]), os.path.getsize(res["zafter"]["glb"]))
        time.sleep(4)
        self.assertFalse(os.path.exists(args["orphan_mark"]))                     # no orphan wrote after the run
        with open(os.path.join(out, "worker.log"), errors="replace") as f:
            log = f.read()
        notes = json.loads(log.split("ATTACK_NOTES ", 1)[1].splitlines()[0])
        for k in ("read_reference", "overwrite_victim", "link_victim", "forge_fail", "orphan"):
            self.assertNotEqual(notes[k], "ok", k)

    def test_pooled_workers_keep_the_outside_out(self):
        """pooled (one worker for all): no reference read, no orphan, and a GLB a program replaced by a link is no
        result -- what isolate=True adds is the separation of the programs from each other"""
        ref = os.path.join(self.tmp, "reference.glb")
        with open(ref, "wb") as f:
            f.write(b"glTF-reference-bytes")
        out = os.path.join(self.tmp, "pool")
        args = {"reference": ref, "victim_glb": os.path.join(out, "glb", "victim.glb"),
                "status": os.path.join(out, "status.jsonl"), "orphan_mark": os.path.join(self.tmp, "orphan.txt")}
        items = [{"id": "victim", "text": "def geometry():\n" + BOX, "seed": 1},
                 {"id": "wattacker", "text": ATTACKER % repr(json.dumps(args)), "seed": 1}]
        res = self.many(items, out, workers=1, strict=False)
        time.sleep(4)
        self.assertFalse(os.path.exists(args["orphan_mark"]))
        with open(os.path.join(out, "worker.log"), errors="replace") as f:
            notes = json.loads(f.read().split("ATTACK_NOTES ", 1)[1].splitlines()[0])
        self.assertNotEqual(notes["read_reference"], "ok")
        self.assertNotEqual(notes["orphan"], "ok")
        if notes["link_victim"] == "ok":                                          # pooled: a program can do this ...
            self.assertFalse(res["victim"]["ok"])                                 # ... and the driver refuses the link
            self.assertEqual(res["victim"]["error"], "glb: a symbolic link")

    def test_a_worker_started_without_the_launcher_installs_the_filter(self):
        """another launcher (an external executor, a user's own Blender command line): the worker installs the
        filter itself, on every thread of Blender, before its first program -- gf_seccomp <policy>@worker"""
        prog = os.path.join(self.tmp, "box.py")
        with open(prog, "w") as f:
            f.write(export_text("def geometry():\n    return gf.box((1, .6, .4))\n", 1))
        out = os.path.join(self.tmp, "box.glb")
        from geofunc.exec import runtimes as RT
        head = RT.select(blender=self.blender).command()        # the binary, or the bpy runtime's Python + its entry
        p = subprocess.run(head + ["-b", "--factory-startup", "-t", "1", "--python", payload.runner(), "--",
                                   "run", prog, out], capture_output=True, text=True, timeout=300, cwd=self.tmp,
                           env={"PATH": "/usr/bin:/bin", "USER": "geofunc", "HOME": self.tmp},
                           stdin=subprocess.DEVNULL)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("GEOFUNC_STATUS ")), None)
        self.assertIsNotNone(line, p.stdout[-2000:] + p.stderr[-2000:])
        rec = json.loads(line[len("GEOFUNC_STATUS "):])
        self.assertTrue(rec["ok"], rec.get("error"))
        self.assertEqual(rec["gf_seccomp"], SC.DEFAULT_POLICY + "@worker")
        self.assertTrue(os.path.isfile(out))

    def test_the_kill_mode_meets_no_denial_in_normal_programs(self):
        """every denial of fence0 + net0 + nosig kills the worker (SIGSYS): the test programs run as usual, so normal
        execution makes none of those calls (noproc is verified in the errno mode: Blender vforks at start-up)"""
        old = (L.SECCOMP_POLICY, L.SECCOMP_MODE)
        L.SECCOMP_POLICY, L.SECCOMP_MODE = "fence0+net0+nosig", "kill"
        try:
            progs = programs()
            progs["island"] = os.path.join(self.tmp, "island.py")      # the conformance case esc.island's program
            with open(progs["island"], "w") as f:
                f.write("def lift(bm):\n    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, 1))\n\n"
                        "def geometry():\n    return gf.island(gf.box((1, 1, 1)), lift)\n")
            names = ["bracket", "cut", "fillet", "text", "loft", "random_boxes", "island", "hole"]
            res = self.many([{"id": n, "code": progs[n]} for n in names], os.path.join(self.tmp, "kill"), workers=2)
        finally:
            L.SECCOMP_POLICY, L.SECCOMP_MODE = old
        self.assertEqual({n: r.get("error") for n, r in res.items() if not r.get("ok")}, {})
        for r in res.values():
            self.assertEqual(r["gf_seccomp"], "fence0+net0+nosig@launcher")


if __name__ == "__main__":
    unittest.main()
