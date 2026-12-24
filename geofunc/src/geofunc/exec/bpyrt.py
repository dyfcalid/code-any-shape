# SPDX-License-Identifier: Apache-2.0
"""The opt-in runtime of geofunc 1.1.0: Blender 5.2.6 as the ``bpy`` module, profile ``gf-1-bpy52``.

The default runtime stays the external Blender 5.0.1 binary, profile ``gf-1`` (exec/blender.py).  This one is chosen
explicitly -- ``runtime="bpy"``, ``--runtime bpy`` or ``$GEOFUNC_RUNTIME=bpy`` (exec/runtimes.py) -- and is the
directory ``geofunc setup`` makes (exec/bpyenv.py): a private CPython 3.13 with ``bpy==5.2.6``, ``numpy==2.5.5`` and
the malloc proxy of ``tbb==2023.2.0``, installed from a hash-locked list (exec/bpylock.py) -- or the environment
geofunc itself runs in, when ``pip install "geofunc[bpy]"`` put those three there (the extra's pins, on CPython 3.13 on
Linux x86-64).  It is looked for in this order:

  1. the ``bpy_home=`` argument (``--bpy-home`` on the command line),
  2. the environment variable ``GEOFUNC_BPY_HOME``,
  3. the place ``geofunc setup`` installs to, when it exists: ``$XDG_CACHE_HOME/geofunc/bpy-5.2.6``, else
     ``~/.cache/geofunc/bpy-5.2.6``,
  4. the environment geofunc runs in, when its own site-packages hold a ``bpy`` distribution (never the user site,
     which the workers' ``-s`` hides).

The first one that is named decides: a named runtime that is missing or not accepted is an error, never a reason to try
the next.  ``blender=``, ``--blender`` and ``$GEOFUNC_BLENDER`` never name this runtime: they name the default
runtime's Blender binary.

A runtime is accepted (``check``) only when

  * the directory carries setup's stamp (``.geofunc-setup``) and the record setup writes last
    (``geofunc-runtime.json``), made from this geofunc's lock (the record's ``lock_sha256``): an interrupted setup, a
    setup of another geofunc version and a directory setup did not make are refused;
  * its distributions are the lock's ``bpy``, ``numpy`` and ``tbb``;
  * its Python (``venv/bin/python3``), started through the payload's ``bpy_blender.py`` with the cleared environment
    a worker gets, reports Blender 5.2.6 as the bpy module inside its own environment, CPython 3.13, numpy 2.5.5 and
    TBB's malloc proxy in place, and a base installation that is not the home directory or a directory above it.

The environment geofunc runs in is accepted (``check_env``) only when geofunc runs on CPython 3.13, the environment's
site-packages hold the lock's ``bpy``, ``numpy`` and ``tbb`` (read from their metadata before anything is started), the
environment is not the root, the home directory or a directory above it, and its interpreter, started the same way,
reports the same as a runtime of ``geofunc setup`` (its environment: the running interpreter's prefix).

A Blender binary is never accepted here.  The worker's reads (the launcher's Landlock allow-list) gain the runtime's
directory only when it carries setup's stamp or a ``pyvenv.cfg`` (symlinks resolved), and its Python's prefix and base
prefix (``read_dirs``): for the environment geofunc runs in, all of that environment, read only.

The worker command (for the environment geofunc runs in: its interpreter, ``sys.executable``):

    <runtime>/venv/bin/python3 -s -B <payload>/bpy_blender.py -b --factory-startup -t 1 --python <runner> -- ...

Standard library only.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import site
import subprocess
import sys
import tempfile

from .blender import BlenderNotFound, BlenderVersionError, clear_env
from .bpylock import LOCK, LOCK_SHA256

REQUIRED = (5, 2, 6)
REQUIRED_TEXT = "5.2.6"
PYTHON = (3, 13)                     # bpy 5.2 exists for CPython 3.13 only
PYTHON_REF = "3.13.18"               # the CPython `geofunc setup` downloads (python-build-standalone 20261211)
NUMPY = "2.5.5"                      # the numpy of the lock
TBB = "2023.2.0"                     # the tbb whose malloc proxy the runtime preloads (payload bpy_blender.py)
MALLOC = "tbbmalloc_proxy"           # the allocator a runtime's --version reports when the proxy is in place
PROFILE = "gf-1-bpy52"               # the profile of this runtime: gf-1's words on Blender 5.2.6 as the bpy module
HOME_ENV = "GEOFUNC_BPY_HOME"
DIR_NAME = f"bpy-{REQUIRED_TEXT}"    # the directory below ~/.cache/geofunc that `geofunc setup` makes
ENTRY = "bpy_blender.py"             # in the runtime payload: the module started like the binary
STAMP = ".geofunc-setup"             # written first by `geofunc setup`: this directory is one it makes
MARKER = "geofunc-runtime.json"      # written last by `geofunc setup`: what it installed
FORMAT = "geofunc-bpy-runtime-2"     # the record's format (2: installed from the hash lock)
VENV = "venv"
PINNED = ("bpy", "numpy", "tbb")     # the distributions check() compares with the lock
INSTALL_ENV = "environment"          # locate()'s source for the environment geofunc runs in (step 4)
EXTRA = 'pip install "geofunc[bpy]"'  # what puts the runtime there: the extra of the distribution, the lock's pins
_PROBES = {}


def default_dir() -> str:
    """where ``geofunc setup`` installs the runtime when told no other place: $XDG_CACHE_HOME/geofunc/bpy-5.2.6, else
    ~/.cache/geofunc/bpy-5.2.6"""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(os.path.abspath(base), "geofunc", DIR_NAME)


def locate(bpy_home=None):
    """-> (absolute path of the runtime's directory, where it came from): the argument, $GEOFUNC_BPY_HOME, the default
    place when it exists, the environment geofunc runs in when it holds bpy (module doc; source ``environment``, the
    path its prefix); BlenderNotFound when the one that decides does not exist, or none is there"""
    for value, source in ((bpy_home, "argument"), (os.environ.get(HOME_ENV), "$" + HOME_ENV)):
        if value:
            path = os.path.abspath(os.path.expanduser(os.fspath(value)))
            if not os.path.lexists(path):
                raise BlenderNotFound(f"bpy runtime ({source}): {path} does not exist (`geofunc setup --dir {path}` "
                                      "installs one there)")
            return path, source
    d = default_dir()
    if os.path.lexists(d):
        return d, "default"
    env = environment()
    if env is not None:
        return env, INSTALL_ENV
    _, _, impl, ver, plat, machine = _here()
    here = f"{impl} {ver[0]}.{ver[1]} on {plat} {machine}"
    extra_here = impl == "cpython" and ver == PYTHON and plat == "linux" and machine == "x86_64"
    us = user_site_bpy()
    raise BlenderNotFound(
        f"no bpy runtime found: `geofunc setup` installs it with a Python of its own, on any Python (Python "
        f"{PYTHON[0]}.{PYTHON[1]} with Blender {REQUIRED_TEXT} as the bpy module, in {d}); on CPython "
        f"{PYTHON[0]}.{PYTHON[1]} on Linux x86-64, {EXTRA} installs it beside geofunc"
        + ("" if extra_here else f" (this is {here}, where the extra installs nothing)")
        + (f"; the bpy of the user site {us} is not used (the workers run with -s): install the extra in a virtual "
           "environment" if us else "")
        + f"; bpy_home= / --bpy-home / ${HOME_ENV} name one elsewhere")


def _here():
    """the interpreter geofunc runs on: (prefix, executable, implementation, (major, minor), platform, machine) -- one
    place, so that the tests can stand in for it"""
    return (os.path.abspath(sys.prefix), sys.executable, sys.implementation.name, tuple(sys.version_info[:2]),
            sys.platform, platform.machine())


def env_site_packages() -> list:
    """the site-packages of the environment geofunc runs in that its workers see (``python -s``) and that lie inside
    it: the interpreter's own below its prefix -- never the user site, nor a base installation's below a venv"""
    try:
        dirs = site.getsitepackages()
    except AttributeError:                                    # an interpreter without them
        dirs = []
    prefix = os.path.realpath(_here()[0])
    return [d for d in dirs if os.path.isdir(d) and _below(os.path.realpath(d), prefix)]


def _dists_in(paths) -> dict:
    """``{name: version}`` of the distributions in `paths` (names in the lock's spelling; the first of a name in path
    order: the one an import finds), read from their metadata (nothing is run)"""
    import importlib.metadata as md
    out = {}
    for d in md.distributions(path=list(paths)):
        try:
            meta = d.metadata
            name = re.sub(r"[-_.]+", "-", ((meta["Name"] if meta is not None else None) or "").lower())
            version = meta["Version"] if meta is not None else None
        except Exception:  # noqa: BLE001  (metadata that cannot be read: not a distribution of the lock)
            continue
        if name and name not in out:
            out[name] = version
    return out


def env_dists() -> dict:
    """the lock's pinned distributions in the environment geofunc runs in (env_site_packages): ``{name: version}``"""
    have = _dists_in(env_site_packages())
    return {n: have[n] for n in PINNED if n in have}


def user_site_bpy():
    """the user site when it holds a bpy distribution (which no worker sees: ``-s``), else None"""
    try:
        us = site.getusersitepackages()
    except AttributeError:
        return None
    return us if us and os.path.isdir(us) and "bpy" in _dists_in([us]) else None


def environment():
    """the environment geofunc runs in, as a bpy runtime: its prefix when its site-packages hold a bpy distribution,
    else None (locate, step 4)"""
    return _here()[0] if "bpy" in env_dists() else None


def python_of(home):
    """the Python of the runtime directory `home` (``venv/bin/python3``), None when it has none"""
    p = os.path.join(os.path.abspath(home), VENV, "bin", "python3")
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


def entry() -> str:
    """the payload's bpy_blender.py"""
    from .. import payload
    return os.path.join(payload.root(), ENTRY)


def command(exe) -> list:
    """the command that starts the runtime's Python `exe` like the Blender binary (Blender's options follow it)"""
    return [str(exe), "-s", "-B", entry()]


def probe(exe) -> dict:
    """What the runtime's Python `exe` says it is, started through bpy_blender.py: its version line, version tuple,
    build lines and environment (``bpy``: the module's directory, ``python``, ``numpy``, ``malloc``, ``prefix``,
    ``base_prefix``); ``error`` when it does not start or prints no version.  Cached per executable as named (a venv's
    python3 links to its base interpreter, which several runtimes can share: the venv is what the probe reports),
    its target's size and mtime, its venv's pyvenv.cfg and the payload entry."""
    path = os.path.abspath(os.fspath(exe))
    try:
        st = os.stat(path)
        cfg = os.path.join(os.path.dirname(os.path.dirname(path)), "pyvenv.cfg")
        try:
            cs = os.stat(cfg)
            cfg_key = (cs.st_ino, cs.st_size, cs.st_mtime_ns)
        except OSError:
            cfg_key = None
        key = (path, os.path.realpath(path), st.st_size, st.st_mtime_ns, cfg_key, entry())
    except OSError as e:
        return {"path": path, "error": f"{type(e).__name__}: {e}"}
    if key in _PROBES:
        return dict(_PROBES[key])
    out = {"path": path, "realpath": key[1]}
    home_dir = tempfile.mkdtemp(prefix="geofunc_probe_")
    try:
        p = subprocess.run(command(path) + ["-b", "--factory-startup", "--version"], capture_output=True, text=True,
                           timeout=300, env=clear_env(home_dir), stdin=subprocess.DEVNULL, cwd=home_dir)
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        line = next((ln for ln in lines if ln.startswith("Blender ")), None)
        if line is None:
            tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
            out["error"] = f"no version line (exit {p.returncode}): " + " | ".join(tail)
        else:
            out["version_line"] = line
            m = re.match(r"Blender (\d+)\.(\d+)\.(\d+)", line)
            out["version"] = tuple(int(x) for x in m.groups()) if m else None
            fields = {ln.split(":", 1)[0].strip(): ln.split(":", 1)[1].strip() for ln in lines if ":" in ln}
            out["build"] = {k[len("build "):]: v for k, v in fields.items()
                            if k in ("build date", "build hash", "build branch", "build platform", "build type")}
            for k, name in (("bpy module", "bpy"), ("python", "python"), ("numpy", "numpy"), ("malloc", "malloc"),
                            ("prefix", "prefix"), ("base prefix", "base_prefix")):
                if fields.get(k):
                    out[name] = fields[k]
    except (OSError, subprocess.SubprocessError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(home_dir, ignore_errors=True)
    _PROBES[key] = dict(out)
    return out


def installed(home) -> dict:
    """the record `geofunc setup` wrote in the runtime's directory ({} when there is none)"""
    try:
        with open(os.path.join(os.fspath(home), MARKER)) as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def site_packages(home):
    """the runtime's site-packages (venv/lib/python3.13/site-packages), None when there is none"""
    p = os.path.join(os.fspath(home), VENV, "lib", f"python{PYTHON[0]}.{PYTHON[1]}", "site-packages")
    return p if os.path.isdir(p) else None


def dists(home) -> dict:
    """the distributions installed in the runtime: ``{name: version}`` (names in the lock's spelling: lower case,
    ``-``), read from the dist-info directories (nothing is run)"""
    sp = site_packages(home)
    out = {}
    if sp is None:
        return out
    for name in sorted(os.listdir(sp)):
        m = re.match(r"(.+?)-(\d[^-]*)\.dist-info$", name)
        if m:
            out[m.group(1).lower().replace("_", "-").replace(".", "-")] = m.group(2)
    return out


def lock_differences(home) -> dict:
    """the runtime's distributions against the lock: ``missing`` / ``other`` (name: (installed, locked)) / ``extra``
    (installed, not in the lock; pip, which the environment brings, is not counted)"""
    have = dists(home)
    want = {r["name"]: r["version"] for r in LOCK}
    return {"missing": sorted(n for n in want if n not in have),
            "other": {n: (have[n], v) for n, v in sorted(want.items()) if n in have and have[n] != v},
            "extra": sorted(n for n in have if n not in want and n != "pip")}


def _below(path, root) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def too_wide(path) -> bool:
    """a directory the read allow-list must not gain: the root, the home directory, or a directory above it"""
    p = os.path.realpath(path)
    home = os.path.realpath(os.path.expanduser("~"))
    return p == os.sep or _below(home, p)


def marked(path) -> bool:
    """a directory that is a runtime: it carries setup's stamp or a pyvenv.cfg"""
    return os.path.isfile(os.path.join(path, STAMP)) or os.path.isfile(os.path.join(path, "pyvenv.cfg"))


def check(home) -> dict:
    """The accepted runtime at `home` (module doc): its probe, with ``home``, ``exe`` and ``record``; BlenderNotFound
    when it is not there, BlenderVersionError when it is not accepted."""
    home = os.path.abspath(os.path.expanduser(os.fspath(home)))
    again = "`geofunc setup --force" + ("" if os.path.realpath(home) == os.path.realpath(default_dir())
                                        else f" --dir {home}") + "` installs it again"
    if not os.path.isdir(home):
        if os.path.lexists(home):
            raise BlenderVersionError(
                f"bpy runtime {home}: not a directory -- the bpy runtime is the directory `geofunc setup` makes; a "
                "Blender binary is the default runtime's (blender= / --blender / $GEOFUNC_BLENDER)")
        raise BlenderNotFound(f"bpy runtime {home}: not there (`geofunc setup` installs it)")
    rec = installed(home)
    if not os.path.isfile(os.path.join(home, STAMP)):
        raise BlenderVersionError(
            f"bpy runtime {home}: a directory `geofunc setup` did not make (no {STAMP}), which setup leaves alone; "
            "`geofunc setup --dir DIR` installs the runtime in a new or empty directory")
    if not rec:
        raise BlenderVersionError(
            f"bpy runtime {home}: not a complete runtime of `geofunc setup` (no {MARKER}: an interrupted setup); "
            f"`geofunc setup{'' if os.path.realpath(home) == os.path.realpath(default_dir()) else f' --dir {home}'}` "
            "completes it")
    if rec.get("format") != FORMAT or rec.get("lock_sha256") != LOCK_SHA256:
        raise BlenderVersionError(
            f"bpy runtime {home}: made by {rec.get('made_by') or 'another geofunc'} ({rec.get('format')}), not from "
            f"this geofunc's lock (lock {str(rec.get('lock_sha256'))[:12]}, this geofunc {LOCK_SHA256[:12]}); {again}")
    exe = python_of(home)
    if exe is None:
        raise BlenderVersionError(f"bpy runtime {home}: no {VENV}/bin/python3; {again}")
    diff = lock_differences(home)
    bad = [f"{n} missing" for n in diff["missing"] if n in PINNED] + \
          [f"{n} {have} (the lock: {want})" for n, (have, want) in diff["other"].items() if n in PINNED]
    if bad:
        raise BlenderVersionError(f"bpy runtime {home}: " + "; ".join(bad) + f"; {again}")
    info = probe(exe)
    if info.get("error"):
        raise BlenderVersionError(
            f"bpy runtime {home} does not start ({info['error']}): it must start with only HOME / PATH / USER / TMPDIR "
            f"in its environment; {again}")
    problems = _probe_problems(info, os.path.join(home, VENV))
    if problems:
        raise BlenderVersionError(f"bpy runtime {home}: " + "; ".join(problems) + f"; {again}")
    return dict(info, home=home, exe=exe, record=rec)


def _probe_problems(info, env_dir) -> list:
    """what a runtime's probe says against what it must be (module doc): Blender 5.2.6 as the bpy module inside its own
    environment, which is `env_dir`; CPython 3.13, numpy 2.5.5, TBB's malloc proxy, a base Python not too wide"""
    problems = []
    if info.get("version") != REQUIRED:
        problems.append(f"it is {info.get('version_line')!r}, not Blender {REQUIRED_TEXT}")
    prefix = os.path.realpath(info["prefix"]) if info.get("prefix") else None
    if not info.get("bpy") or not prefix or not _below(os.path.realpath(info["bpy"]), prefix):
        problems.append("no bpy module inside its own environment")
    if prefix != os.path.realpath(env_dir):
        problems.append(f"its Python's environment is {prefix}, not {env_dir}")
    if not str(info.get("python") or "").startswith(f"{PYTHON[0]}.{PYTHON[1]}."):
        problems.append(f"Python {info.get('python')}, not {PYTHON[0]}.{PYTHON[1]}")
    if info.get("numpy") != NUMPY:
        problems.append(f"numpy {info.get('numpy')}, not {NUMPY}")
    if info.get("malloc") != MALLOC:
        problems.append(f"the allocator {info.get('malloc')!r}, not TBB's malloc proxy (tbb {TBB})")
    if not info.get("base_prefix") or too_wide(info["base_prefix"]):
        problems.append(f"its base Python {info.get('base_prefix')!r} is the root, the home directory or a directory "
                        "above it (the workers would read all of it)")
    return problems


def check_env(prefix=None) -> dict:
    """The accepted runtime of the environment geofunc runs in (``pip install "geofunc[bpy]"``; module doc): its probe,
    with ``home`` (the environment's prefix), ``exe`` (its interpreter), ``record`` ({}: no setup made it),
    ``install`` (``environment``) and ``dists`` (bpy, numpy, tbb); BlenderVersionError when it is not accepted."""
    here, exe, impl, ver, _, _ = _here()
    prefix = os.path.abspath(prefix or here)
    where = f"bpy runtime (the environment geofunc runs in, {prefix})"
    fix = (f"{EXTRA} installs the versions the runtime was verified with; beside packages that need other versions, "
           "`geofunc setup` installs the runtime with a Python of its own, which geofunc then uses")
    if prefix != here:
        raise BlenderVersionError(f"{where}: not the environment geofunc runs in ({here})")
    problems = []
    if impl != "cpython" or ver != PYTHON:
        problems.append(f"{impl} {ver[0]}.{ver[1]}, not CPython {PYTHON[0]}.{PYTHON[1]}")
    have = env_dists()
    for r in LOCK:
        n = r["name"]
        if n in PINNED and n not in have:
            problems.append(f"no {n} (the runtime needs {n} {r['version']})")
        elif n in PINNED and have[n] != r["version"]:
            problems.append(f"{n} {have[n]}, not {r['version']}")
    if problems:
        raise BlenderVersionError(f"{where}: " + "; ".join(problems) + f"; {fix}")
    if too_wide(prefix):
        raise BlenderVersionError(f"{where}: the environment is the root, the home directory or a directory above it "
                                  f"(the workers would read all of it); install the extra in a virtual environment, or "
                                  "`geofunc setup`")
    if not exe or not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        raise BlenderVersionError(f"{where}: no interpreter to start (sys.executable {exe!r}); {fix}")
    info = probe(exe)
    if info.get("error"):
        raise BlenderVersionError(f"{where} does not start ({info['error']}): it must start with only HOME / PATH / "
                                  f"USER / TMPDIR in its environment; {fix}")
    problems = _probe_problems(info, prefix)
    if problems:
        raise BlenderVersionError(f"{where}: " + "; ".join(problems) + f"; {fix}")
    return dict(info, home=prefix, exe=exe, record={}, install=INSTALL_ENV, dists=have)


def accept(home, source) -> dict:
    """the accepted runtime that locate() found: check_env() for the environment geofunc runs in, else check()"""
    return check_env(home) if source == INSTALL_ENV else check(home)


def read_dirs(home, info) -> list:
    """the directories a worker of the runtime `home` reads (the read allow-list): the runtime's directory when it
    carries setup's stamp or a pyvenv.cfg (symlinks resolved first), then its Python's prefix and base prefix (bpy,
    numpy, the standard library) -- never the root, the home directory or a directory above it"""
    out = []
    d = os.path.realpath(home)
    if marked(d) and not too_wide(d):
        out.append(d)
    for k in ("prefix", "base_prefix"):
        p = info.get(k)
        if p and not too_wide(p) and os.path.realpath(p) not in out:
            out.append(os.path.realpath(p))
    return out
