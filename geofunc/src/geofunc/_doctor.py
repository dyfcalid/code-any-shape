# SPDX-License-Identifier: Apache-2.0
"""``geofunc doctor``: can programs run here?

Checks, in order: the package and its Python; the runtime payload (every file against its own
manifest, both hashes, CHANGES.json: the base it began as and its changes); the font store of
``gf.text``; the optional curve add-on (geofunc-extra-objects: found? verified?); the sandbox (the
kernel's Landlock ABI, the seccomp filter, a self-test of every layer); the Blender binary (found where, which version, what its
bundled Python holds); and, unless told not to, one small program run end to end.  ``problems``
are what stops programs from running; ``warnings`` are what a user should know.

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

from . import extra as _extra
from . import payload
from .exec import blender as _blender
from .exec import sandbox as _sandbox

SMOKE = "def geometry():\n    return gf.cut(gf.box((1, .6, .4)), [gf.cylinder(.15, 1)])\n"


def doctor(blender=None, run=True, extra_objects=None) -> dict:
    from . import LANGUAGE, PROFILE, REGISTRY_VERSION, __version__, fingerprint
    problems, warns = [], []
    rep = {"geofunc": {"version": __version__, "language": LANGUAGE, "profile": PROFILE,
                       "registry_version": REGISTRY_VERSION, "fingerprint": fingerprint(),
                       "location": os.path.dirname(os.path.abspath(__file__))},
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
        ex = _extra.report(extra_objects)
        rep["extra_objects"] = ex
        if ex.get("error"):
            problems.append(ex["error"])
        elif not ex.get("found"):
            warns.append(f"the optional curve add-on ({_extra.DIST}, GPL-2.0-or-later) is not installed: "
                         "gf.spiral and gf.lathe(<curve object>) refuse without it; every other program runs")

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

    # ---- Blender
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
                st = _run(SMOKE, os.path.join(d, "smoke.glb"), seed=0, blender=exe, timeout=300,
                          sandbox=smoke["sandbox"], extra_objects=extra_objects)
            smoke.update(ok=bool(st.get("ok")), n_verts=st.get("n_verts"), dt=st.get("dt"),
                         error=st.get("error"), threads=st.get("threads"), gf_profile=st.get("gf_profile"),
                         gf_seccomp=st.get("gf_seccomp"))
        except Exception as e:  # noqa: BLE001
            smoke.update(ok=False, error=f"{type(e).__name__}: {e}")
        finally:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        smoke["seconds"] = round(time.time() - t0, 1)
        rep["smoke"] = smoke
        if not smoke["ok"]:
            problems.append(f"the test program did not run: {smoke.get('error')}")
    elif run:
        rep["smoke"] = {"ok": None, "skipped": "needs a verified payload and a Blender " + _blender.REQUIRED_TEXT}

    rep["problems"], rep["warnings"], rep["ok"] = problems, warns, not problems
    return rep


def render(rep) -> str:
    """The report as text."""
    g, py, v = rep["geofunc"], rep["python"], rep["payload"]
    L = [f"geofunc {g['version']}   language {g['language']}   profile {g['profile']}   "
         f"registry {g['registry_version']}",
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
        f, a = rep.get("fonts") or {}, rep.get("extra_objects") or {}
        L.append(f"fonts              {f.get('faces')} faces, {f.get('files')} files"
                 + (", every face file matches its sha1" if f.get("present") and not f.get("bad") else " -- PROBLEM"))
        if a.get("found") and a.get("ok"):
            L.append(f"curve add-on       {a.get('distribution')} {a.get('version') or ''} at {a.get('dir')} "
                     f"({a.get('source')}; {a.get('files')} files, verified; {a.get('licence')}, a separate "
                     "distribution)")
        elif a.get("found"):
            L.append(f"curve add-on       NOT USABLE: {a.get('error')}")
        else:
            L.append(f"curve add-on       not installed ({a.get('distribution')}, optional: gf.spiral and "
                     "gf.lathe(<curve object>) refuse without it)")
    sb = rep["sandbox"]
    sc = sb.get("seccomp") or {}
    L.append(f"sandbox            Landlock ABI {sb['landlock_abi']}"
             + (" (writes and reads)" if sb["landlock_abi"] else " (none: --no-sandbox only)")
             + (f"; seccomp {sc.get('policy')} ({sc.get('instructions')} instructions)" if sc.get("supported")
                else f"; seccomp unavailable ({sc.get('why_not')})")
             + f"; self-test {sb['selftest']}")
    bl = rep["blender"]
    if bl.get("path"):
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
