# SPDX-License-Identifier: Apache-2.0
"""The optional curve add-on: Blender's former "Extra Objects" add-on, in the distribution geofunc-extra-objects.

GeoFunc carries no GPL file.  Two routes of the language run operators of that add-on (``curve.simple``,
``curve.spirals``): ``gf.spiral(...)`` and ``gf.lathe(<a curve object>)``.  The add-on (GPL-2.0-or-later) ships as the
separate, optional distribution ``geofunc-extra-objects``; when it is found, the launcher hands its directory to every
Blender worker (``--extra-objects``), which registers the add-on the first time a program needs it.  Without it those
two routes refuse (``refuse:<word>(extra_objects)``) and every other program runs exactly as with it.

Where it is looked for (the first that is named decides; a named one that does not verify is an error, never a reason
to try the next):

  1. the ``extra_objects=`` argument (``--extra-objects DIR`` on the command line): a directory that holds
     ``add_curve_extra_objects/`` (or that directory itself); ``False`` = run without it;
  2. the environment variable ``GEOFUNC_EXTRA_OBJECTS`` (the same; an empty value counts as unset);
  3. the installed distribution ``geofunc-extra-objects`` (import name ``geofunc_extra_objects``).

The add-on found must be the one GeoFunc's reference meshes were built with: its tree hash (every file below
``add_curve_extra_objects/``, ``__pycache__`` skipped: ``<relative path>\\0<sha256>\\n`` in sorted order) must be
``ADDON_TREE_SHA256``.  Standard library only; nothing here imports the add-on or bpy.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os

ENV_VAR = "GEOFUNC_EXTRA_OBJECTS"
DIST = "geofunc-extra-objects"
MODULE = "geofunc_extra_objects"
ADDON = "add_curve_extra_objects"
ADDON_TREE_SHA256 = "274e3a3ced398d31b3f4fce4f8d61670af8af1609520adb60fa35a174fdbfab7"
ADDON_FILES = 11
LICENCE = "GPL-2.0-or-later"


class ExtraObjectsError(RuntimeError):
    """The curve add-on that was named (argument, environment) or installed is not the verified one."""


def tree_sha256(addon_dir) -> dict:
    """{"sha256", "files"} of an add-on directory (module doc: the rule)."""
    h, n = hashlib.sha256(), 0
    rows = []
    for d, dirs, names in os.walk(addon_dir):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in names:
            if name.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(d, name)
            with open(p, "rb") as f:
                rows.append((os.path.relpath(p, addon_dir), hashlib.sha256(f.read()).hexdigest()))
    for rel, sha in sorted(rows):
        h.update(rel.encode() + b"\0" + sha.encode() + b"\n")
        n += 1
    return {"sha256": h.hexdigest(), "files": n}


def _root_of(path):
    """the directory that holds add_curve_extra_objects/: `path` itself, or its parent when `path` is the add-on"""
    path = os.path.abspath(os.fspath(path))
    if os.path.basename(path.rstrip(os.sep)) == ADDON and os.path.isfile(os.path.join(path, "__init__.py")):
        return os.path.dirname(path.rstrip(os.sep))
    return path


def _describe(root, source, version=None) -> dict:
    addon = os.path.join(root, ADDON)
    out = {"dir": root, "addon": addon, "source": source, "version": version, "licence": LICENCE,
           "distribution": DIST}
    if not os.path.isfile(os.path.join(addon, "__init__.py")):
        out.update(ok=False, reason=f"no {ADDON}/ in {root}")
        return out
    th = tree_sha256(addon)
    out.update(tree_sha256=th["sha256"], files=th["files"], ok=th["sha256"] == ADDON_TREE_SHA256)
    if not out["ok"]:
        out["reason"] = (f"its tree hash {th['sha256'][:16]} ({th['files']} files) is not the verified add-on's "
                         f"{ADDON_TREE_SHA256[:16]} ({ADDON_FILES} files)")
    return out


def find(extra_objects=None) -> dict | None:
    """The curve add-on to use (module doc: the order) as ``{"dir", "addon", "source", "version", "tree_sha256",
    "files", "ok", ...}``, or None when none is named or installed (or ``extra_objects=False``).  A named or installed
    one that does not verify raises ExtraObjectsError."""
    if extra_objects is False:
        return None
    named = [(extra_objects, "argument"), (os.environ.get(ENV_VAR) or None, "$" + ENV_VAR)]
    for value, source in named:
        if value is not None and value is not True:
            info = _describe(_root_of(value), source)
            if not info["ok"]:
                raise ExtraObjectsError(f"the curve add-on ({source}: {value}) cannot be used: {info['reason']}")
            return info
    try:
        spec = importlib.util.find_spec(MODULE)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return None
    mod = importlib.import_module(MODULE)
    info = _describe(mod.root(), f"installed distribution {DIST}", getattr(mod, "__version__", None))
    if not info["ok"]:
        raise ExtraObjectsError(f"the installed {DIST} at {mod.root()} cannot be used: {info['reason']}")
    return info


def report(extra_objects=None) -> dict:
    """find() for `geofunc doctor`: never raises; ``{"found": bool, "ok": bool, ...}``"""
    try:
        info = find(extra_objects)
    except ExtraObjectsError as e:
        return {"found": True, "ok": False, "error": str(e), "licence": LICENCE, "distribution": DIST}
    if info is None:
        return {"found": False, "ok": False, "licence": LICENCE, "distribution": DIST,
                "routes": "gf.spiral, gf.lathe(<curve object>) refuse without it"}
    return dict(info, found=True)
