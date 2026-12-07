# SPDX-License-Identifier: GPL-2.0-or-later
"""geofunc-extra-objects: Blender's former "Extra Objects" curve add-on, for the GeoFunc runtime.

This distribution carries one thing: the add-on ``add_curve_extra_objects`` (11 files, unmodified; bl_info version
0.1.5; GPL-2.0-or-later, ``add_curve_celtic_links.py`` MIT), which Blender stopped bundling in 4.2.  The GeoFunc
runtime runs two of its operators -- ``curve.simple`` and ``curve.spirals`` -- for two routes of the language only:
``gf.spiral(...)`` and ``gf.lathe(<a curve object>)``.  geofunc itself carries no GPL file; with this distribution
installed, ``geofunc`` finds it and hands its directory to the Blender workers, which register the add-on on demand.

    import geofunc_extra_objects as X
    X.root()        # the directory that holds add_curve_extra_objects/ (what a Blender worker puts on sys.path)
    X.verify()      # every file against MANIFEST.json; ok, tree_sha256

The add-on itself imports ``bpy`` and runs inside Blender only: nothing here imports it.  Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os

__version__ = "1.0.1"            # the distribution's version; the add-on inside: ADDON_VERSION (bl_info)
ADDON = "add_curve_extra_objects"
ADDON_VERSION = (0, 1, 5)
LICENSE = "GPL-2.0-or-later"
MANIFEST = "MANIFEST.json"


def root() -> str:
    """The directory that holds the add-on package ``add_curve_extra_objects/`` (put it on Blender's sys.path)."""
    return os.path.dirname(os.path.abspath(__file__))


def addon_dir() -> str:
    """The add-on package directory itself."""
    return os.path.join(root(), ADDON)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(base=None) -> dict:
    """{relative path: sha256} of the add-on's files (bytecode caches skipped)."""
    base = base or addon_dir()
    out = {}
    for d, dirs, names in os.walk(base):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(names):
            if name.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(d, name)
            out[os.path.relpath(p, base)] = _sha256(p)
    return out


def tree_sha256(base=None) -> dict:
    """The add-on's tree hash: sha256 over ``<relative path>\\0<sha256 of the file>\\n`` in sorted path order (every
    file below the add-on directory, ``__pycache__`` skipped) -- the rule the GeoFunc runtime package records."""
    fl = files(base)
    h = hashlib.sha256()
    for rel in sorted(fl):
        h.update(rel.encode() + b"\0" + fl[rel].encode() + b"\n")
    return {"sha256": h.hexdigest(), "files": len(fl)}


def manifest() -> dict:
    with open(os.path.join(root(), MANIFEST), encoding="utf-8") as f:
        return json.load(f)


def verify(base=None) -> dict:
    """Every file of the add-on against MANIFEST.json: ``ok`` when none is missing, changed or extra and the tree hash
    is the manifest's."""
    man = manifest()
    want = man["files"]
    got = files(base)
    bad = sorted(k for k in want if k in got and got[k] != want[k])
    missing = sorted(k for k in want if k not in got)
    extra = sorted(k for k in got if k not in want)
    th = tree_sha256(base)
    return {"dir": base or addon_dir(), "root": root(), "version": __version__, "licence": LICENSE,
            "files": len(got), "bad": bad, "missing": missing, "extra": extra, "tree_sha256": th["sha256"],
            "ok": not (bad or missing or extra) and th["sha256"] == man["tree_sha256"]}
