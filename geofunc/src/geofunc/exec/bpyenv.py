# SPDX-License-Identifier: Apache-2.0
"""``geofunc setup``: the opt-in bpy runtime (exec/bpyrt.py, profile ``gf-1-bpy52``) -- a private Python with
Blender's bpy module.  The default runtime, the Blender 5.0.1 binary, is not installed by geofunc.

    geofunc setup [--dir DIR] [--python PYTHON] [--force]

makes DIR (default ``$GEOFUNC_BPY_HOME``, else ``$XDG_CACHE_HOME/geofunc/bpy-5.2.6``, else
``~/.cache/geofunc/bpy-5.2.6``):

    .geofunc-setup         made first: the directory is one setup makes
    python/                CPython 3.13 from python-build-standalone: a pinned release whose SHA-256 is checked.
                           Not made when --python names a CPython 3.13 to build on instead
    venv/                  a virtual environment of that Python with exactly the wheels of the hash lock
                           (exec/bpylock.py: bpy 5.2.6, numpy 2.5.5, the malloc proxy of tbb 2023.2.0, bpy's
                           requirements), installed by ``pip install --require-hashes --only-binary :all: --no-deps
                           --isolated`` from PyPI with pip's environment variables and configuration files ignored
    requirements.lock.txt  the lock pip installed from
    geofunc-runtime.json   written last: what was installed (the lock's hash, every wheel, the probe), from where, when

About 1.1 GB (10,600 files).  A directory that holds the setup's stamp but no geofunc-runtime.json is an interrupted
setup: it is removed and made again; so is a complete one with --force, and one made by another geofunc version (its
lock differs).  A directory that is neither empty nor one this module made is never touched.  bpy is Blender
(GPL-2.0-or-later; its PyPI metadata says GPL-3.0) and tbb Intel's build of oneTBB (Intel Simplified Software
License): both are downloaded from PyPI into this directory, neither is part of geofunc's distribution.  Linux x86-64
only (the platform of the lock's wheels).

Standard library only (the download, the checksum, the archive); pip runs inside the new Python.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request

from . import bpyrt as _rt
from .bpylock import LOCK, LOCK_SHA256, requirements_text

PBS_RELEASE = "20261211"
PBS_PYTHON = "3.13.18"
PBS_URL = "https://github.com/astral-sh/python-build-standalone/releases/download/{release}/{name}"
# (sys.platform, machine) -> (archive, SHA-256): the platforms bpy 5.2.6 has wheels for that geofunc runs on
PBS = {
    ("linux", "x86_64"): (f"cpython-{PBS_PYTHON}+{PBS_RELEASE}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
                          "611aa9224aa2888f72cb561e68938a16fd6fdfef92a2bbdaee439adf54b61dca"),
}
INDEX = "https://pypi.org/simple"
LOCK_FILE = "requirements.lock.txt"
# pip: exactly the lock's wheels, from PyPI, nothing taken from the caller's pip configuration
PIP_INSTALL = ("install", "--isolated", "--disable-pip-version-check", "--no-input", "--no-cache-dir",
               "--require-hashes", "--only-binary", ":all:", "--no-deps", "--index-url", INDEX)
FOOTPRINT = "about 1.1 GB"
LICENCES = ("bpy 5.2.6 is Blender (GPL-2.0-or-later; its PyPI metadata says GPL-3.0); tbb 2023.2.0 is Intel's build of "
            "oneTBB (Intel Simplified Software License); CPython is under the PSF License (python-build-standalone "
            "also bundles other libraries under their own licences).  They are downloaded into the runtime's "
            "directory; none of them is part of geofunc's distribution.")
DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONNOUSERSITE", "PYTHONUSERBASE", "PYTHONSAFEPATH",
            "PYTHONINSPECT", "PYTHONWARNINGS", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__", "CONDA_PREFIX")


class SetupError(RuntimeError):
    """The runtime could not be installed."""


def _say(log, msg):
    if log:
        log(msg)


def _ours(d) -> bool:
    """an empty directory, or one this module made"""
    try:
        names = os.listdir(d)
    except FileNotFoundError:
        return True
    return not names or _rt.STAMP in names


def _download(url, dest, sha256, log):
    h = hashlib.sha256()
    t0, done, step = time.time(), 0, 0
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total and done * 10 // total > step:
                    step = done * 10 // total
                    _say(log, f"  {done / 2 ** 20:.0f} / {total / 2 ** 20:.0f} MB")
    except OSError as e:
        raise SetupError(f"downloading {url}: {e}") from None
    if h.hexdigest() != sha256:
        raise SetupError(f"{url}: SHA-256 {h.hexdigest()}, expected {sha256}")
    _say(log, f"  {done / 2 ** 20:.0f} MB in {time.time() - t0:.0f} s, SHA-256 checked")


def _extract(archive, dest):
    with tarfile.open(archive) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, filter="data")
        else:                                                   # an archive whose checksum was checked above
            t.extractall(dest)


def _env():
    """the environment of the commands setup runs: the caller's, without what would redirect the new Python or pip
    (PYTHON* variables of DROP_ENV, every PIP_* variable), and with no pip configuration file read
    (PIP_CONFIG_FILE=/dev/null: neither the global, the user's nor the environment's pip.conf)"""
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV and not k.startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run(cmd, what, log, timeout=3600):
    _say(log, f"{what}")
    try:
        p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           timeout=timeout, env=_env(), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        raise SetupError(f"{what}: {type(e).__name__}: {e}") from None
    if p.returncode != 0:
        tail = "\n".join(p.stdout.strip().splitlines()[-20:])
        raise SetupError(f"{what}: exit {p.returncode}\n{tail}")
    return p.stdout


def _python_info(exe):
    """((major, minor), implementation, full version, base prefix) of a Python executable; Nones when it does not
    answer"""
    try:
        out = subprocess.run([str(exe), "-I", "-c", "import platform, sys; print(sys.version_info[0], "
                              "sys.version_info[1], platform.python_implementation(), platform.python_version(), "
                              "sys.base_prefix)"],
                             capture_output=True, text=True, timeout=60, env=_env(), stdin=subprocess.DEVNULL)
        major, minor, impl, full, base = out.stdout.split(None, 4)
        return (int(major), int(minor)), impl, full, base.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None, None, None


def default_target() -> str:
    """where setup installs when told no other place: $GEOFUNC_BPY_HOME, else the cache directory (bpyrt.default_dir)"""
    return os.environ.get(_rt.HOME_ENV) or _rt.default_dir()


def status(target=None) -> dict:
    """what is installed at `target` (default: default_target()): ``complete`` (the runtime is accepted:
    bpyrt.check), the record, the probe, or ``problem``"""
    target = os.path.abspath(os.path.expanduser(os.fspath(target or default_target())))
    out = {"dir": target, "complete": False, "record": _rt.installed(target) or None}
    if not out["record"]:
        return out
    try:
        info = _rt.check(target)
    except RuntimeError as e:
        out["problem"] = str(e)
        return out
    out["probe"] = {k: info.get(k) for k in ("version_line", "python", "numpy", "malloc")}
    out["complete"] = True
    return out


def setup(target=None, python=None, force=False, log=print) -> dict:
    """Install the runtime in `target` (module doc); -> the record of geofunc-runtime.json.  A runtime that is
    complete and accepted is kept unless `force`.  `python`: a CPython 3.13 executable to build the environment on
    instead of the pinned download.  Two setups of one directory at a time wait for each other (a lock file beside
    it)."""
    target = os.path.abspath(os.path.expanduser(os.fspath(target or default_target())))
    if os.path.islink(target):          # --dir naming a link: the runtime goes where it points
        target = os.path.realpath(target)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target + ".lock", "a") as lock:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:                                     # no fcntl: one setup at a time is the caller's care
            pass
        return _setup(target, python, force, log)


def _setup(target, python, force, log):
    st = status(target)
    if st["complete"] and not force:
        _say(log, f"the runtime in {target} is complete: {st['probe']['version_line']}, Python "
                  f"{st['probe']['python']}, numpy {st['probe']['numpy']} (--force installs it again)")
        return st["record"]
    if not _ours(target):
        raise SetupError(f"{target} holds files `geofunc setup` did not make: name an empty or new directory")
    if python is not None:
        exe = shutil.which(os.fspath(python)) or os.fspath(python)
        ver, impl, full, base = _python_info(exe)
        if ver != _rt.PYTHON or impl != "CPython":
            raise SetupError(f"--python {python}: {impl} {full}; bpy {_rt.REQUIRED_TEXT} needs CPython "
                             f"{_rt.PYTHON[0]}.{_rt.PYTHON[1]}")
        if _rt.too_wide(base):
            raise SetupError(f"--python {python}: its installation {base} is the root, the home directory or a "
                             "directory above it, which the sandboxed workers would then read; name a Python "
                             "installed in a directory of its own")
    else:
        key = (sys.platform, platform.machine().lower())
        if key not in PBS:
            raise SetupError(f"no pinned Python for {key[0]} {key[1]}: geofunc's bpy runtime is for Linux x86-64 (the "
                             "platform of the lock's wheels)")
    if os.path.lexists(target):
        shutil.rmtree(target)
    os.makedirs(target)
    with open(os.path.join(target, _rt.STAMP), "w") as f:
        f.write("made by `geofunc setup`; geofunc-runtime.json is written when it is complete\n")
    _say(log, LICENCES)
    rec = {"format": _rt.FORMAT, "profile": _rt.PROFILE, "blender": _rt.REQUIRED_TEXT, "lock_sha256": LOCK_SHA256,
           "wheels": [dict(r) for r in LOCK], "index": INDEX}
    if python is None:
        name, sha = PBS[key]
        url = PBS_URL.format(release=PBS_RELEASE, name=urllib.parse.quote(name))
        _say(log, f"downloading Python {PBS_PYTHON} (python-build-standalone {PBS_RELEASE})")
        archive = os.path.join(target, name)
        _download(url, archive, sha, log)
        _extract(archive, target)
        os.remove(archive)
        base = os.path.join(target, "python", "bin", "python3")
        rec.update(python_from=url, python_sha256=sha)
    else:
        base = os.path.abspath(exe)
        rec["python_from"] = os.path.realpath(base)
    venv = os.path.join(target, _rt.VENV)
    _run([base, "-I", "-m", "venv", venv], f"making the environment {venv}", log, timeout=600)
    vpy = _rt.python_of(target)
    if vpy is None:
        raise SetupError(f"{venv} has no Python after `venv`")
    lock_path = os.path.join(target, LOCK_FILE)
    with open(lock_path, "w") as f:
        f.write(requirements_text())
    _run([vpy, "-I", "-m", "pip", *PIP_INSTALL, "-r", lock_path],
         f"installing the {len(LOCK)} wheels of the lock from PyPI, each checked against its SHA-256 (bpy is about "
         "400 MB)", log)
    diff = _rt.lock_differences(target)
    if diff["missing"] or diff["other"] or diff["extra"]:
        raise SetupError(f"the new environment is not the lock: {diff}")
    _rt._PROBES.clear()
    info = _rt.probe(vpy)
    if info.get("version") != _rt.REQUIRED or info.get("numpy") != _rt.NUMPY or info.get("malloc") != _rt.MALLOC:
        raise SetupError(f"the new runtime says {info.get('version_line') or info.get('error')!r}, numpy "
                         f"{info.get('numpy')!r}, malloc {info.get('malloc')!r}: not Blender {_rt.REQUIRED_TEXT} "
                         f"with numpy {_rt.NUMPY} on {_rt.MALLOC}")
    from .. import __version__
    size, files = 0, 0
    for d, _dirs, names in os.walk(target):
        for n in names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                size += os.path.getsize(p)
                files += 1
    rec.update(version_line=info["version_line"], build=info.get("build"), python=info.get("python"),
               numpy=info.get("numpy"), malloc=info.get("malloc"), packages=_rt.dists(target),
               size_bytes=size, files=files, made_by=f"geofunc {__version__}",
               made=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    tmp = os.path.join(target, _rt.MARKER + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, os.path.join(target, _rt.MARKER))
    _rt.check(target)                                       # what every run checks
    _say(log, f"done: {info['version_line']}, Python {info.get('python')}, numpy {info.get('numpy')} in {target} "
              f"({size / 2 ** 20:.0f} MB, {files} files); runtime=\"bpy\" / --runtime bpy / $GEOFUNC_RUNTIME=bpy "
              "selects it" + ("" if target == _rt.default_dir() else f" (with $GEOFUNC_BPY_HOME={target})"))
    return rec
