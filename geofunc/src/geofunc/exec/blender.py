# SPDX-License-Identifier: Apache-2.0
"""Finding the Blender that runs the programs: the default runtime (profile ``gf-1``).

GeoFunc's geometry under the profile ``gf-1`` is defined by one Blender: the official 5.0.1 build.  The binary is
external to this package and is looked for in this order:

  1. the ``blender=`` argument (``--blender`` on the command line),
  2. the environment variable ``GEOFUNC_BLENDER``,
  3. ``blender`` on ``PATH``.

The first one that is named decides: a named binary that is missing, cannot start or is not
5.0.1 is an error, never a reason to try the next.  Any other version is refused: another
Blender builds other meshes.

The probe starts ``<blender> -b --factory-startup --version`` with the cleared environment a
worker gets (HOME, PATH, USER, TMPDIR): a binary that needs more than that to start (for
example a library path) is reported here, not at the first program.

Since geofunc 1.1.0 a second runtime can be chosen instead (``runtime="bpy"``): Blender 5.2.6 as the bpy module, profile
``gf-1-bpy52`` (exec/bpyrt.py, installed by ``geofunc setup`` or ``geofunc[bpy]``).  ``blender=``, ``--blender`` and
``$GEOFUNC_BLENDER`` never name it: they name this module's Blender binary, as in geofunc 1.0.1 and 1.0.2.

Standard library only.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

REQUIRED = (5, 0, 1)
REQUIRED_TEXT = "5.0.1"
ENV_VAR = "GEOFUNC_BLENDER"
# the Python distributions inside the official 5.0.1 build's bundled site-packages
OFFICIAL_DISTS = frozenset((
    "attrs", "autopep8", "cattrs", "certifi", "charset_normalizer", "cython", "fastjsonschema", "idna",
    "numpy", "pip", "pycodestyle", "requests", "setuptools", "typing_extensions", "urllib3", "zstandard"))
OFFICIAL_NUMPY = "1.26.4"
_PROBES = {}


class BlenderNotFound(RuntimeError):
    """No Blender binary was named or found."""


class BlenderVersionError(RuntimeError):
    """The Blender binary cannot be started or is not the required version."""


def locate(blender=None):
    """-> (absolute path, where it came from) of the binary to use; BlenderNotFound otherwise."""
    for value, source in ((blender, "argument"), (os.environ.get(ENV_VAR), "$" + ENV_VAR)):
        if value:
            path = os.fspath(value)
            found = path if os.path.isfile(path) else shutil.which(path)
            if not found or not os.access(found, os.X_OK):
                raise BlenderNotFound(f"Blender ({source}): {path!r} is not an executable file")
            return os.path.abspath(found), source
    found = shutil.which("blender")
    if not found:
        raise BlenderNotFound(
            f"no Blender found: pass blender= / --blender, set ${ENV_VAR}, or put `blender` on PATH "
            f"(the official Blender {REQUIRED_TEXT} from download.blender.org)")
    return os.path.abspath(found), "PATH"


def clear_env(home, env=None) -> dict:
    """The cleared environment of a Blender process: HOME (the given directory), PATH, USER
    (the caller's, else a constant: Blender must find it set) and the caller's TMPDIR."""
    src = os.environ if env is None else env
    out = {"HOME": str(home), "PATH": "/usr/bin:/bin", "USER": src.get("USER", "geofunc")}
    if src.get("TMPDIR"):
        out["TMPDIR"] = src["TMPDIR"]
    return out


def probe(path) -> dict:
    """What `path` says it is: its version line, version tuple and build lines; ``error`` when
    it does not start or prints no version.  Cached per binary (path, size, mtime)."""
    path = os.path.abspath(os.fspath(path))
    try:
        st = os.stat(path)
        key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    except OSError as e:
        return {"path": path, "error": f"{type(e).__name__}: {e}"}
    if key in _PROBES:
        return dict(_PROBES[key])
    out = {"path": path, "realpath": key[0]}
    home = tempfile.mkdtemp(prefix="geofunc_probe_")
    try:
        p = subprocess.run([path, "-b", "--factory-startup", "--version"], capture_output=True, text=True,
                           timeout=180, env=clear_env(home), stdin=subprocess.DEVNULL, cwd=home)
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        line = next((ln for ln in lines if ln.startswith("Blender ")), None)
        if line is None:
            tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
            out["error"] = f"no version line (exit {p.returncode}): " + " | ".join(tail)
        else:
            out["version_line"] = line
            m = re.match(r"Blender (\d+)\.(\d+)\.(\d+)", line)
            out["version"] = tuple(int(x) for x in m.groups()) if m else None
            out["build"] = {ln.split(":", 1)[0][len("build "):]: ln.split(":", 1)[1].strip()
                            for ln in lines if ln.startswith("build ") and ":" in ln
                            and ln.split(":", 1)[0] in ("build date", "build hash", "build branch",
                                                        "build platform", "build type")}
    except (OSError, subprocess.SubprocessError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(home, ignore_errors=True)
    _PROBES[key] = dict(out)
    return out


def check(path) -> dict:
    """probe(path), or BlenderVersionError when it is not a startable Blender 5.0.1."""
    info = probe(path)
    if info.get("error"):
        raise BlenderVersionError(
            f"{path} does not start as Blender ({info['error']}); geofunc needs the official Blender "
            f"{REQUIRED_TEXT}, startable with only HOME / PATH / USER / TMPDIR in its environment")
    if info.get("version") != REQUIRED:
        raise BlenderVersionError(
            f"{path} is {info.get('version_line')!r}; geofunc runs on Blender {REQUIRED_TEXT} only "
            f"(another version builds other meshes).  Name the official {REQUIRED_TEXT} binary with "
            f"--blender or ${ENV_VAR}; `geofunc doctor` shows what is found")
    return info


def find_blender(blender=None) -> str:
    """The absolute path of the Blender 5.0.1 binary to use (module doc); BlenderNotFound /
    BlenderVersionError otherwise."""
    path, _source = locate(blender)
    check(path)
    return path


def site_packages(path):
    """The bundled Python's site-packages of a Blender binary, None when the layout is unknown."""
    import glob
    base = os.path.dirname(os.path.realpath(path))
    for pattern in ("[0-9]*.[0-9]*/python/lib/python3*/site-packages",          # Linux
                    "../Resources/[0-9]*.[0-9]*/python/lib/python3*/site-packages",   # macOS bundle
                    "[0-9]*.[0-9]*/python/lib/site-packages"):                  # Windows
        hits = sorted(glob.glob(os.path.join(base, pattern)))
        if hits:
            return os.path.normpath(hits[-1])
    return None


def python_dists(path) -> dict:
    """The Python distributions in Blender's bundled site-packages: ``{name: version}``, and
    those the official build does not have (``extra``).  The runtime imports numpy and nothing
    else from there; an unmodified official Blender is the reference."""
    sp = site_packages(path)
    if sp is None:
        return {"site_packages": None}
    dists = {}
    for name in sorted(os.listdir(sp)):
        m = re.match(r"(.+?)-(\d[^-]*)(?:-py[\d.]+)?\.(?:dist-info|egg-info)$", name)
        if m:
            dists[m.group(1).lower().replace("-", "_")] = m.group(2)
    return {"site_packages": sp, "dists": dists, "numpy": dists.get("numpy"),
            "extra": {k: v for k, v in dists.items() if k not in OFFICIAL_DISTS}}
