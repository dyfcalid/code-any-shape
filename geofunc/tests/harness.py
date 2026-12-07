# SPDX-License-Identifier: Apache-2.0
"""What the tests share: where things are, a stand-in for Blender, a GLB writer.

``fake_blender(directory, ...)`` writes an executable that answers ``--version`` like Blender
and, started as a worker, speaks the worker protocol (it claims the programs of the work list,
appends a start line and a result line to the status file) without building anything.  What it
does with a program is said by a comment line of the program text:

    # fake: ok              (default) write a small file at the GLB path, report ok
    # fake: raise           report a failed program
    # fake: hang            never finish
    # fake: crash           die inside the program
    # fake: escape <path>   try to create <path>; report whether the write was allowed
    # fake: env             report the names of the environment variables and the command line
    # fake: symlink <link> <target>   replace <link> by a symbolic link to <target>; report whether it worked
    # fake: claimfifo <id>  make a FIFO in the claims directory under another program's id; report whether it worked
    # fake: reset_fail      the reset before the program fails, every time (worker_events.jsonl, exit 4,
                            no start line -- the runtime's worker )
    # fake: reset_fail_once the reset fails in the first worker that claims the program only
    # fake: reset_hang_once the reset hangs (no start line) in the first worker only

It lets the launcher's own logic be tested -- the command line, the environment, time-outs,
crash booking, resuming, the launcher's confinement -- in seconds and without Blender.

The stand-in is a script of this Python: under the launcher's read allow-list its worker must be
allowed to read this Python's installation, as a wrapper script's would -- ``host_reads()`` sets
``$GEOFUNC_READ_PATHS`` to it for the duration of a test (FakeEnv); the tests that run the real Blender never set it.
"""
import json
import os
import stat
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "programs")
GOLDEN = os.path.join(HERE, "golden", "blender-5.0.1.json")
BLENDER_ENV = "GEOFUNC_BLENDER"
NEED_BLENDER = f"set {BLENDER_ENV} to a Blender 5.0.1 binary to run the tests that execute programs"

_FAKE = r'''#!{python}
import json, os, re, sys, time
VERSION = {version!r}
MODE = {mode!r}          # ok | dead (exits at once as a worker) | stuck (never takes a program) | nouser
argv = sys.argv[1:]
head = argv[:argv.index("--")] if "--" in argv else argv
if "--version" in head:
    print("Blender " + VERSION)
    print("\tbuild date: 2025-01-01")
    print("\tbuild hash: fakefakefake")
    print("\tbuild platform: Test")
    print("\tbuild type: Release")
    sys.exit(0)
if "-t" not in head or head[head.index("-t") + 1] != "1" or "--factory-startup" not in head or "-b" not in head:
    sys.exit(2)
if "USER" not in os.environ:
    sys.exit(3)
if MODE == "dead":
    print("fake blender: cannot run")
    sys.exit(1)
if MODE == "stuck":
    time.sleep(3600)
opts = argv[argv.index("--") + 1:]
opt = dict(zip(opts[0::2], opts[1::2]))
work = json.load(open(opt["--list"]))
done = set()
if os.path.exists(opt["--status"]):
    for line in open(opt["--status"]):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("phase") != "start":
            done.add(rec["id"])
out = open(opt["--status"], "a")
def emit(rec):
    out.write(json.dumps(rec) + "\n"); out.flush(); os.fsync(out.fileno())
n = 0
for w in work:
    if w["id"] in done:
        continue
    try:
        fd = os.open(os.path.join(opt["--claims"], w["id"]), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except OSError:
        continue
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    text = open(w["code"]).read()
    seeds = re.findall(r"^# geofunc-seed: (\d+)\s*$", text, re.M)
    what = re.search(r"^# fake: (\w+) ?(.*)$", text, re.M)
    kind, arg = (what.group(1), what.group(2).strip()) if what else ("ok", "")
    if kind in ("reset_fail", "reset_fail_once", "reset_hang_once"):      # the reset runs before the start line
        sdir = os.path.dirname(opt["--status"])
        marker = os.path.join(os.getcwd(), "fake_reset_" + w["id"])        # the worker's scratch: kept across tries
        if kind == "reset_fail" or not os.path.exists(marker):
            open(marker, "w").close()
            if kind == "reset_hang_once":
                time.sleep(3600)
            with open(os.path.join(sdir, "worker_events.jsonl"), "a") as f:
                f.write(json.dumps({{"event": "reset_failed", "id": w["id"], "pid": os.getpid(), "step": "fake",
                                    "error": "RuntimeError: fake reset failure", "after": None, "n_run": n}}) + "\n")
            print("fake blender: reset failed before", w["id"], flush=True)
            sys.exit(4)
        kind = "ok"
    emit({{"id": w["id"], "phase": "start", "pid": os.getpid()}})
    rec = {{"id": w["id"], "ok": True, "n_verts": 8, "n_objects": 1, "dt": 0.0, "threads": 1,
           "seed_literal": int(seeds[-1]) if seeds else None, "code_name": os.path.basename(w["code"])}}
    if not seeds:
        rec = {{"id": w["id"], "ok": False, "error": "GeofuncSeedMissing: no seed line"}}
    elif kind == "raise":
        tb = "Traceback (most recent call last):\n  File \"prog.py\", line 1, in <module>\nValueError: boom\n"
        print(tb, end="", flush=True)
        rec = {{"id": w["id"], "ok": False, "dt": 0.0, "error": "ValueError: boom", "traceback": tb}}
    elif kind == "hang":
        time.sleep(3600)
    elif kind == "crash":
        os._exit(11)
    elif kind == "escape":
        try:
            open(arg, "w").write("leak")
            rec["escaped"] = True
        except OSError as e:
            rec["escaped"] = False
            rec["escape_error"] = type(e).__name__
    elif kind == "symlink":
        link, target = arg.split()
        try:
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(target, link)
            rec["planted"] = True
        except OSError as e:
            rec["planted"] = False
            rec["plant_error"] = type(e).__name__
    elif kind == "claimfifo":
        try:
            os.mkfifo(os.path.join(opt["--claims"], arg))
            rec["planted"] = True
        except OSError as e:
            rec["planted"] = False
            rec["plant_error"] = type(e).__name__
    elif kind == "env":
        rec["env"] = sorted(os.environ)
        rec["env_values"] = {{k: os.environ[k] for k in ("USER", "PATH", "OMP_NUM_THREADS", "HOME", "GEOFUNC_SECCOMP",
                                                        "GEOFUNC_READS") if k in os.environ}}
        rec["argv"] = sys.argv[1:]
        rec["cwd"] = os.getcwd()
    if rec.get("ok"):
        os.makedirs(os.path.dirname(w["glb"]), exist_ok=True)
        open(w["glb"], "wb").write(b"glTF-fake " + w["id"].encode())
    emit(rec)
    n += 1
    if n >= int(opt.get("--max-per-run", 150)):
        break
print("FAKE_DONE ran", n)
'''


def fake_blender(directory, version="5.0.1", mode="ok", name="blender"):
    """-> the path of an executable stand-in for Blender (module doc)"""
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write(_FAKE.format(python=sys.executable, version=version, mode=mode))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def host_reads():
    """this Python's installation (prefix, base prefix, exec prefix), os.pathsep-joined: what a stand-in Blender (a
    script of this Python) reads"""
    return os.pathsep.join(sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}))


class FakeEnv:
    """$GEOFUNC_READ_PATHS = host_reads() while a test with the stand-in runs (setUp / tearDown of a test case)"""

    def set_reads(self):
        self._old_reads = os.environ.get("GEOFUNC_READ_PATHS")
        os.environ["GEOFUNC_READ_PATHS"] = host_reads()

    def unset_reads(self):
        if self._old_reads is None:
            os.environ.pop("GEOFUNC_READ_PATHS", None)
        else:
            os.environ["GEOFUNC_READ_PATHS"] = self._old_reads


def real_blender():
    """the Blender named by $GEOFUNC_BLENDER, or skip the test"""
    path = os.environ.get(BLENDER_ENV)
    if not path:
        raise unittest.SkipTest(NEED_BLENDER)
    return path


def programs():
    """{name: path} of the test programs"""
    return {n[:-3]: os.path.join(PROGRAMS, n) for n in sorted(os.listdir(PROGRAMS)) if n.endswith(".py")}


def golden():
    with open(GOLDEN) as f:
        return json.load(f)


def write_glb(path, parts, nodes=None):
    """A minimal GLB: `parts` = [(positions [(x, y, z)], triangles [(i, j, k)])], one mesh node each
    (`nodes`: per part a dict of node fields such as translation / rotation / scale)."""
    blob, views, accessors, meshes, gnodes = b"", [], [], [], []
    for k, (pos, tris) in enumerate(parts):
        vb = struct.pack(f"<{3 * len(pos)}f", *(c for p in pos for c in p))
        ib = struct.pack(f"<{3 * len(tris)}I", *(c for t in tris for c in t))
        views += [{"buffer": 0, "byteOffset": len(blob), "byteLength": len(vb)},
                  {"buffer": 0, "byteOffset": len(blob) + len(vb), "byteLength": len(ib)}]
        blob += vb + ib
        accessors += [{"bufferView": 2 * k, "componentType": 5126, "count": len(pos), "type": "VEC3"},
                      {"bufferView": 2 * k + 1, "componentType": 5125, "count": 3 * len(tris), "type": "SCALAR"}]
        meshes.append({"primitives": [{"attributes": {"POSITION": 2 * k}, "indices": 2 * k + 1}]})
        gnodes.append(dict({"mesh": k}, **((nodes or [{}] * len(parts))[k])))
    js = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(parts)))}],
                     "nodes": gnodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
                     "buffers": [{"byteLength": len(blob)}]}).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


class TempDirCase(unittest.TestCase):
    """a test case with a temporary directory `self.tmp` (removed afterwards).

    The removal is the FIRST cleanup registered, so it runs LAST (cleanups run last-in-first-out, after tearDown): every
    cleanup a test registers later -- closing a socket it bound inside the directory, stopping a process that holds a
    file there -- runs before it.  Removing the directory in tearDown failed on an NFS TMPDIR ("Directory not empty":
    the client keeps a still-bound socket or open file as a `.nfs*` entry until it is closed)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="geofunc_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = os.path.realpath(self._tmp.name)
