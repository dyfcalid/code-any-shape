# SPDX-License-Identifier: Apache-2.0
"""``geofunc doctor``: can programs run here?

Checks, in order: the package and its Python; the runtime payload (every file against its own
manifest, both hashes, CHANGES.json: the base it began as and its changes); the font store of
``gf.text``; the sandbox (the kernel's Landlock ABI, the seccomp filter, a self-test of every layer); the runtime --
the Blender binary of the default runtime (found where, which version, what its bundled Python holds) or, with
``runtime="bpy"``, the bpy runtime of ``geofunc setup`` or of the extra ``geofunc[bpy]`` (found where, accepted or why
not, its Python, numpy and allocator, what setup recorded, its distributions against the hash lock); and, unless told
not to, one small program
run end to end, whose record must name the runtime's profile.  ``problems`` are what stops programs from running;
``warnings`` are what a user should know.

Standard library only.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings as _warnings

from . import payload
from .exec import blender as _blender
from .exec import bpyrt as _bpyrt
from .exec import runtimes as _runtimes
from .exec import sandbox as _sandbox

SMOKE = "def geometry():\n    return gf.cut(gf.box((1, .6, .4)), [gf.cylinder(.15, 1)])\n"


def doctor(blender=None, run=True, extra_objects=None, runtime=None, bpy_home=None) -> dict:
    """The report (module doc).  ``runtime``: ``binary`` (default: $GEOFUNC_RUNTIME, else binary) or ``bpy``
    (exec/runtimes.py).  ``extra_objects`` is accepted and ignored (geofunc 1.0.1: the optional curve add-on)."""
    from . import LANGUAGE, REGISTRY_VERSION, __version__, fingerprint
    problems, warns = [], []
    kind = _runtimes.resolve(runtime, blender, bpy_home)
    rep = {"geofunc": {"version": __version__, "language": LANGUAGE, "profile": _runtimes.PROFILES[kind],
                       "registry_version": REGISTRY_VERSION, "fingerprint": fingerprint(),
                       "location": os.path.dirname(os.path.abspath(__file__))},
           "runtime": kind,
           "python": {"version": platform.python_version(), "executable": sys.executable,
                      "platform": sys.platform}}

    # ---- the runtime payload
    v = payload.verify()
    rep["payload"] = v
    if not v["present"]:
        problems.append(f"no runtime payload at {v['root']} (the payload is part of the distribution's source: "
                        "an incomplete installation or source tree)")
    elif not v["ok"]:
        for k in ("bad", "missing", "extra"):
            if v.get(k):
                problems.append(f"runtime payload: {len(v[k])} file(s) {k}, e.g. {v[k][:3]}")
        if not (v.get("runtime_sha256_ok") and v.get("package_sha256_ok")):
            problems.append("runtime payload: the hashes are not the manifest's")
        if not v.get("changes_ok"):
            problems.append(f"runtime payload: {payload.CHANGES} does not agree with the manifest "
                            f"(base {payload.BASE_VERSION}, result = this runtime hash)")
        if v.get("format") != payload.PKG_FORMAT:
            problems.append(f"runtime payload format {v.get('format')!r}, not {payload.PKG_FORMAT!r}")
    if v["present"]:
        f = payload.fonts()
        rep["fonts"] = {k: f[k] for k in ("store", "present", "faces", "files", "bad")}
        if not f["present"] or f["bad"]:
            problems.append(f"font store: {'missing' if not f['present'] else 'bad files ' + str(f['bad'][:3])}")

    # ---- the sandbox
    abi = _sandbox.landlock_abi()
    sb = {"landlock_abi": abi, "selftest": None}
    why = _sandbox.seccomp_supported()
    sb["seccomp"] = {"supported": why is None, "why_not": why}
    if why is None:
        try:
            sc = _sandbox.seccomp_module()
            sb["seccomp"].update(policy=sc.DEFAULT_POLICY, instructions=sc.describe()["instructions"])
        except Exception as e:  # noqa: BLE001
            sb["seccomp"].update(supported=False, why_not=f"{type(e).__name__}: {e}")
    try:
        p = subprocess.run([sys.executable, os.path.abspath(_sandbox.__file__), "--selftest"],
                           capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        sb["selftest"] = "PASS" if p.returncode == 0 else "FAIL"
        sb["selftest_output"] = (p.stdout + p.stderr).strip().splitlines()[-2:]
    except (OSError, subprocess.SubprocessError) as e:
        sb["selftest"] = f"not run ({type(e).__name__}: {e})"
    rep["sandbox"] = sb
    if abi <= 0:
        warns.append("this kernel has no Landlock: programs run only with sandbox=False / --no-sandbox, "
                     "unconfined -- only programs you trust")
    elif not sb["seccomp"]["supported"]:
        warns.append(f"the seccomp filter cannot be installed here ({sb['seccomp']['why_not']}): programs run only "
                     "with sandbox=False / --no-sandbox, unconfined -- only programs you trust")
    elif sb["selftest"] != "PASS":
        problems.append(f"sandbox self-test: {sb['selftest']} {sb.get('selftest_output')}")

    # ---- Blender: the default runtime's binary (as in 1.0.2), or the bpy runtime
    if kind == "bpy":
        bl, exe, home = _bpy_section(bpy_home, problems, warns)
        rep["blender"] = bl
    else:
        bl, exe, home = _binary_section(blender, problems, warns)
        rep["blender"] = bl

    # ---- one program, end to end
    if run and exe and v.get("ok"):
        from .exec.launcher import run as _run
        smoke = {"sandbox": abi > 0 and sb["seccomp"]["supported"]}
        d = tempfile.mkdtemp(prefix="geofunc_doctor_")
        t0 = time.time()
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", RuntimeWarning)
                # the runtime the report checked: the binary, setup's directory, or (no directory to name) the
                # environment geofunc runs in, which the same lookup finds again
                where = dict(blender=exe) if kind == "binary" else dict(
                    runtime="bpy", bpy_home=None if bl.get("install") == _bpyrt.INSTALL_ENV else home)
                st = _run(SMOKE, os.path.join(d, "smoke.glb"), seed=0, timeout=300, sandbox=smoke["sandbox"], **where)
            smoke.update(ok=bool(st.get("ok")), n_verts=st.get("n_verts"), dt=st.get("dt"),
                         error=st.get("error"), threads=st.get("threads"), gf_profile=st.get("gf_profile"),
                         gf_seccomp=st.get("gf_seccomp"))
            if st.get("gf_bpy"):
                smoke["gf_bpy"] = st["gf_bpy"]
        except Exception as e:  # noqa: BLE001
            smoke.update(ok=False, error=f"{type(e).__name__}: {e}")
        finally:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        smoke["seconds"] = round(time.time() - t0, 1)
        rep["smoke"] = smoke
        if not smoke["ok"]:
            problems.append(f"the test program did not run: {smoke.get('error')}")
        elif smoke.get("gf_profile") != rep["geofunc"]["profile"]:
            problems.append(f"the test program's record names the profile {smoke.get('gf_profile')!r}, not "
                            f"{rep['geofunc']['profile']!r}")
    elif run:
        rep["smoke"] = {"ok": None, "skipped": "needs a verified payload and " + (
            "a Blender " + _blender.REQUIRED_TEXT if kind == "binary" else
            "the bpy runtime (`geofunc setup`, or " + _bpyrt.EXTRA + " on CPython 3.13)")}

    rep["problems"], rep["warnings"], rep["ok"] = problems, warns, not problems
    return rep


def _binary_section(blender, problems, warns):
    """the default runtime's Blender binary (geofunc 1.0.2's report) -> (section, exe or None, None)"""
    bl = {"required": _blender.REQUIRED_TEXT}
    exe = None
    try:
        exe, source = _blender.locate(blender)
        bl.update(path=exe, source=source)
        info = _blender.probe(exe)
        bl.update({k: info[k] for k in ("realpath", "version_line", "build", "error") if k in info})
        _blender.check(exe)
        bl["ok"] = True
        py = _blender.python_dists(exe)
        bl["python"] = py
        if py.get("extra"):
            warns.append("Blender's bundled Python holds packages the official build does not have: "
                         + ", ".join(f"{k} {ver}" for k, ver in sorted(py["extra"].items()))
                         + " (not imported by the runtime; the reference is an unmodified official Blender)")
        if py.get("dists") is not None and py.get("numpy") != _blender.OFFICIAL_NUMPY:
            warns.append(f"Blender's numpy is {py.get('numpy')}, the official build has {_blender.OFFICIAL_NUMPY}")
    except (_blender.BlenderNotFound, _blender.BlenderVersionError) as e:
        bl["ok"] = False
        problems.append(str(e))
        exe = None
    return bl, exe, None


def _bpy_section(bpy_home, problems, warns):
    """the bpy runtime (exec/bpyrt.py) -> (section, its Python or None, its directory or None)"""
    wanted = bpy_home or os.environ.get(_bpyrt.HOME_ENV) or _bpyrt.default_dir()
    bl = {"required": f"{_bpyrt.REQUIRED_TEXT} (the bpy module)", "default_dir": _bpyrt.default_dir(),
          "wanted": os.path.abspath(os.path.expanduser(os.fspath(wanted))), "lock_sha256": _bpyrt.LOCK_SHA256}
    try:
        home, source = _bpyrt.locate(bpy_home)
        bl.update(home=home, source=source, install=_bpyrt.INSTALL_ENV if source == _bpyrt.INSTALL_ENV else "setup")
        made = {} if source == _bpyrt.INSTALL_ENV else _bpyrt.installed(home)
        bl["setup"] = {k: made.get(k) for k in ("made", "made_by", "format", "lock_sha256", "python_from",
                                                "size_bytes", "files")} if made else None
        # check() starts the runtime's Python only once the directory is setup's own (stamp, record, the lock's
        # distributions), check_env() once the environment holds the lock's bpy, numpy and tbb: the doctor never
        # starts a Python it has not checked
        info = _bpyrt.accept(home, source)
        bl["path"] = info["exe"]
        bl.update({k: info[k] for k in ("realpath", "version_line", "build", "python", "numpy", "malloc", "prefix",
                                        "base_prefix", "dists") if k in info})
        bl["ok"] = True
        if source != _bpyrt.INSTALL_ENV:
            diff = _bpyrt.lock_differences(home)
            bl["lock_differences"] = diff
            if diff["missing"] or diff["other"] or diff["extra"]:
                warns.append(f"the bpy runtime's distributions are not exactly the lock's: {diff} (`geofunc setup "
                             "--force` installs them again)")
        if info.get("python") != _bpyrt.PYTHON_REF:
            warns.append(f"the bpy runtime's Python is {info.get('python')}, not {_bpyrt.PYTHON_REF} (the CPython "
                         "`geofunc setup` downloads, which the profile gf-1-bpy52 was verified with)")
        return bl, info["exe"], info["home"]
    except (_blender.BlenderNotFound, _blender.BlenderVersionError) as e:
        bl["ok"] = False
        problems.append(str(e))
        return bl, None, None


def render(rep) -> str:
    """The report as text."""
    g, py, v = rep["geofunc"], rep["python"], rep["payload"]
    L = [f"geofunc {g['version']}   language {g['language']}   profile {g['profile']}   "
         f"registry {g['registry_version']}   runtime {rep.get('runtime', 'binary')}",
         f"  fingerprint      {g['fingerprint']}",
         f"  installed at     {g['location']}",
         f"python             {py['version']} ({py['executable']}, {py['platform']})"]
    if not v["present"]:
        L.append("runtime payload    MISSING")
    else:
        state = "verified" if v["ok"] else "NOT VERIFIED"
        L += [f"runtime payload    {state}: {v['files']} files against MANIFEST.json ({v.get('format')}), "
              f"{len(v['bad'])} bad, {len(v['missing'])} missing, {len(v['extra'])} extra"
              + (f", {v['bytecode']} bytecode caches ignored" if v.get("bytecode") else ""),
              f"  runtime sha256   {v['runtime_sha256']}  ({'= manifest' if v['runtime_sha256_ok'] else 'NOT the manifest value'})",
              f"  package sha256   {v['package_sha256']}  ({'= manifest' if v['package_sha256_ok'] else 'NOT the manifest value'})",
              f"  runtime tag      {v.get('tag')}",
              f"  changes          {v.get('changes')} since {v.get('base')} (CHANGES.json"
              + (", consistent)" if v.get("changes_ok") else ": DOES NOT AGREE)")]
        f = rep.get("fonts") or {}
        L.append(f"fonts              {f.get('faces')} faces, {f.get('files')} files"
                 + (", every face file matches its sha1" if f.get("present") and not f.get("bad") else " -- PROBLEM"))
    sb = rep["sandbox"]
    sc = sb.get("seccomp") or {}
    L.append(f"sandbox            Landlock ABI {sb['landlock_abi']}"
             + (" (writes and reads)" if sb["landlock_abi"] else " (none: --no-sandbox only)")
             + (f"; seccomp {sc.get('policy')} ({sc.get('instructions')} instructions)" if sc.get("supported")
                else f"; seccomp unavailable ({sc.get('why_not')})")
             + f"; self-test {sb['selftest']}")
    bl = rep["blender"]
    if rep.get("runtime") == "bpy":
        L += _render_bpy(bl)
    elif bl.get("path"):
        L.append(f"blender            {bl['path']}  (from {bl['source']})")
        build = bl.get("build") or {}
        L.append(f"  version          {bl.get('version_line') or bl.get('error')}"
                 + (f"  [{build.get('hash', '?')}, {build.get('date', '?')}, {build.get('platform', '?')}]"
                    if build else "")
                 + ("  ok" if bl.get("ok") else f"  -- needs {bl['required']}"))
        py = bl.get("python") or {}
        if py.get("dists") is not None:
            L.append(f"  bundled python   numpy {py.get('numpy')}, {len(py['dists'])} distributions"
                     + (f", {len(py['extra'])} not in the official build" if py.get("extra") else
                        " (the official set)"))
    else:
        L.append(f"blender            NOT FOUND (needs {bl['required']})")
    sm = rep.get("smoke")
    if sm is not None:
        if sm.get("ok"):
            L.append(f"test program       ok: {sm.get('n_verts')} vertices, {sm.get('seconds')} s"
                     f" ({'sandboxed' if sm.get('sandbox') else 'NOT sandboxed'}, Blender threads {sm.get('threads')}"
                     f", seccomp {sm.get('gf_seccomp')})")
        elif sm.get("ok") is None:
            L.append(f"test program       skipped ({sm.get('skipped')})")
        else:
            L.append(f"test program       FAILED: {sm.get('error')}")
    for w in rep["warnings"]:
        L.append(f"warning: {w}")
    for p in rep["problems"]:
        L.append(f"PROBLEM: {p}")
    L.append("OK: programs can run here" if rep["ok"] else "NOT OK: programs cannot run here")
    return "\n".join(L)


def _render_bpy(bl):
    if not bl.get("home"):
        wanted = bl.get("wanted") or bl.get("default_dir")
        named = "" if wanted == bl.get("default_dir") else f" --dir {wanted}"
        return [f"bpy runtime        NOT FOUND (needs Blender {bl['required']}: `geofunc setup{named}` installs it in "
                f"{wanted}; on CPython 3.13, {_bpyrt.EXTRA} beside geofunc)"]
    L = [f"bpy runtime        {bl['home']}  (from {bl['source']})" + ("  ok" if bl.get("ok") else "  -- NOT ACCEPTED")]
    build = bl.get("build") or {}
    if bl.get("version_line") or bl.get("error"):
        L.append(f"  blender          {bl.get('version_line') or bl.get('error')}"
                 + (f"  [{build.get('hash', '?')}, {build.get('branch', '?')}, {build.get('platform', '?')}]"
                    if build else ""))
    if bl.get("python"):
        L.append(f"  python           {bl.get('python')}, numpy {bl.get('numpy')}, malloc {bl.get('malloc')}")
    if bl.get("install") == _bpyrt.INSTALL_ENV and bl.get("dists"):
        L.append("  installed        in the environment geofunc runs in (" + _bpyrt.EXTRA + "): "
                 + ", ".join(f"{n} {v}" for n, v in bl["dists"].items()))
    made = bl.get("setup")
    if made:
        L.append(f"  installed        {made.get('made')} by {made.get('made_by')} (`geofunc setup`), lock "
                 f"{str(made.get('lock_sha256'))[:16]}" + ("" if made.get("lock_sha256") == bl.get("lock_sha256")
                                                          else f" (this geofunc's: {bl['lock_sha256'][:16]})"))
    return L
