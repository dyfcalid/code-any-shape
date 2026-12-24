"""Blender as the bpy module, started like the Blender binary -- the runtime's entry since geofunc 1.1.0.

    <python> -s -B bpy_blender.py -b --factory-startup -t 1 --python SCRIPT -- ARGS...
    <python> -s -B bpy_blender.py -b --factory-startup --version

<python> is the interpreter of the environment `geofunc setup` makes (Python 3.13 with bpy 5.2.6 from PyPI).  The
module has no command line of its own: this file reads the part of Blender's that geofunc's launcher uses and makes a
run as repeatable as the binary's:

  1. memory comes from TBB's scalable allocator (libtbbmalloc_proxy, which `geofunc setup` installs from the `tbb`
     package beside bpy), and PYTHONHASHSEED is 0: the process execs itself once, with LD_PRELOAD and the seed set,
     when they are not in place.  Blender visits some elements in the order of their memory addresses (the ring
     subdivision behind gf.loft's bridge, docs/execution.md 8); the binary links its own size-class allocator, the
     module uses the C library's, whose addresses shift with everything allocated before -- even with the length of
     the output path.  With the proxy a program builds the same mesh in every fresh process, as with the binary;
  2. -t 1: before bpy is imported the process is bound to one CPU (the one the launcher names in $GEOFUNC_CPU, else
     the one it is running on), so Blender's task scheduler starts with one thread; the render thread count, which
     the worker records, is set to 1 as well.  The module accepts no other thread count;
  3. bpy is imported -- Blender starts in the background with factory settings, as -b --factory-startup asks -- and
     SCRIPT runs as __main__ with sys.argv = [this file] + the arguments, the way --python runs it; its exit status
     is the process's (an exception that escapes it: 1, its traceback on stderr).

--version prints Blender's version lines and the environment's (bpy, python, numpy, malloc, prefix, base prefix).  A
runtime without the proxy runs on the C library's allocator and says so on stderr: gf.loft's bridge class may then
vary with the launch environment.

Standard library and bpy only.
"""
import os
import sys

REEXEC = "GEOFUNC_BPY_REEXEC"        # set for the one exec of step 1: never a second one
CPU = "GEOFUNC_CPU"                  # the CPU the launcher gives this worker (step 2)
MALLOC = ("libtbbmalloc.so.2", "libtbbmalloc_proxy.so.2")      # in <prefix>/lib: the `tbb` package's
USAGE = "usage: python -s -B bpy_blender.py -b --factory-startup [-t 1] (--python SCRIPT [-- ARGS...] | --version)"


def _parse(argv):
    """Blender's options the launcher passes -> (options, the arguments before `--`, `--` and after); exit 2 else"""
    head, tail = (argv[:argv.index("--")], argv[argv.index("--"):]) if "--" in argv else (argv, [])
    opt = {"background": False, "factory": False, "threads": None, "script": None, "version": False}
    it = iter(head)
    for a in it:
        if a in ("-b", "--background"):
            opt["background"] = True
        elif a == "--factory-startup":
            opt["factory"] = True
        elif a in ("-t", "--threads"):
            opt["threads"] = next(it, None)
        elif a.startswith(("-t=", "--threads=")):
            opt["threads"] = a.split("=", 1)[1]
        elif a in ("-P", "--python"):
            opt["script"] = next(it, None)
        elif a in ("-v", "--version"):
            opt["version"] = True
        else:
            print(f"bpy_blender: {a!r} is not an option this entry reads\n{USAGE}", file=sys.stderr)
            sys.exit(2)
    if not (opt["background"] and opt["factory"]) or not (opt["version"] or opt["script"]):
        print(USAGE, file=sys.stderr)
        sys.exit(2)
    if opt["threads"] is not None and opt["threads"] != "1":
        print(f"bpy_blender: -t {opt['threads']}: the module runs with one thread only (-t 1)", file=sys.stderr)
        sys.exit(2)
    return opt, head, tail


def malloc_libs():
    """the TBB allocator and its malloc proxy of this environment ([] when it has none)"""
    libs = [os.path.join(sys.prefix, "lib", n) for n in MALLOC]
    return libs if sys.platform.startswith("linux") and all(os.path.isfile(p) for p in libs) else []


def _fix():
    """step 1: TBB's allocator and PYTHONHASHSEED=0 -- in place already, or this process execs itself once to get them"""
    libs = malloc_libs()
    preload = " ".join(libs)
    if os.environ.get("PYTHONHASHSEED") == "0" and (not libs or os.environ.get("LD_PRELOAD") == preload):
        if not libs:
            print("bpy_blender: this runtime has no TBB malloc proxy (`geofunc setup` installs it): the C library's "
                  "allocator runs, and gf.loft's bridge class may vary with the launch environment", file=sys.stderr)
        return
    if os.environ.get(REEXEC):
        print(f"bpy_blender: after its exec this process has LD_PRELOAD {os.environ.get('LD_PRELOAD')!r} and "
              f"PYTHONHASHSEED {os.environ.get('PYTHONHASHSEED')!r}, not the ones it set", file=sys.stderr)
        return
    if libs:
        os.environ["LD_PRELOAD"] = preload
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ[REEXEC] = "1"
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, sys.orig_argv)


def _malloc_now():
    """the allocator this process runs on: tbbmalloc_proxy when the proxy is mapped, else libc"""
    try:
        with open("/proc/self/maps") as f:
            return "tbbmalloc_proxy" if "libtbbmalloc_proxy" in f.read() else "libc"
    except OSError:
        return "unknown"


def _one_cpu():
    """step 2: bind the process to one CPU before Blender's task scheduler starts; -> that CPU"""
    if not hasattr(os, "sched_setaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    want = os.environ.get(CPU, "")
    cpu = int(want) if want.isdigit() and int(want) in allowed else None
    if cpu is None and len(allowed) == 1:
        cpu = allowed[0]
    if cpu is None:
        try:
            with open("/proc/self/stat") as f:          # field 39: the CPU this process last ran on
                cpu = int(f.read().rsplit(")", 1)[1].split()[36])
        except (OSError, ValueError, IndexError):
            cpu = None
        if cpu not in allowed:
            cpu = allowed[0]
    os.sched_setaffinity(0, {cpu})
    return cpu


def _text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def _version(bpy):
    import numpy
    v = bpy.app.version
    print(f"Blender {v[0]}.{v[1]}.{v[2]} (hash {_text(bpy.app.build_hash)} built {_text(bpy.app.build_date)})")
    for k in ("date", "hash", "branch", "platform", "type"):
        print(f"\tbuild {k}: {_text(getattr(bpy.app, 'build_' + k, ''))}")
    print(f"\tbpy module: {os.path.dirname(os.path.realpath(bpy.__file__))}")
    print(f"\tpython: {sys.version.split()[0]}")
    print(f"\tnumpy: {numpy.__version__}")
    print(f"\tmalloc: {_malloc_now()}")
    print(f"\tprefix: {os.path.realpath(sys.prefix)}")
    print(f"\tbase prefix: {os.path.realpath(sys.base_prefix)}")


def main(argv):
    opt, head, tail = _parse(argv)
    _fix()
    if opt["script"] is not None:
        _one_cpu()
    import socket
    socket.has_ipv6 = False     # bpy 5.2 imports requests -> urllib3 at start-up, whose import probes IPv6 by opening a
    #                             socket: the sandbox's filter refuses sockets (docs/execution.md 6), so do not ask
    import bpy
    if opt["version"]:
        _version(bpy)
        return 0
    try:
        scene = bpy.context.scene
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 1
    except Exception:  # noqa: BLE001
        pass
    import runpy
    script = os.path.abspath(opt["script"])
    sys.argv = [os.path.abspath(__file__)] + head + tail
    sys.path.insert(0, os.path.dirname(script))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
