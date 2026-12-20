# SPDX-License-Identifier: Apache-2.0
"""Deprecated: geofunc 1.0.1's locator of the optional curve add-on (the distribution geofunc-extra-objects).

geofunc 1.0.1 ran two routes of the language -- ``gf.spiral(...)`` and ``gf.lathe(<a curve object>)`` -- through
operators of Blender's former "Extra Objects" curve add-on, and this module found and verified that add-on.  Since
1.0.2 those two routes are geofunc's own code (written with reference to the add-on's source, NOTICE 2f): no route
uses the add-on, so there is nothing to find.  The module stays so that code written for 1.0.1 keeps importing and
running (``import geofunc`` makes it available as ``geofunc.extra``, imported on first access); it will be removed in
a later release.  Importing it issues a DeprecationWarning.

  find(extra_objects=None)    None: no add-on is used.  Nothing is looked up or verified, whatever is named.
  report(extra_objects=None)  ``{"found": False, "ok": False, "used": False, ...}``: never raises.
  tree_sha256(addon_dir)      the tree hash of an add-on directory, computed as in 1.0.1.
  ExtraObjectsError           the same class as ``geofunc.ExtraObjectsError``; nothing raises it.
  ENV_VAR, DIST, MODULE, ADDON, ADDON_TREE_SHA256, ADDON_FILES, LICENCE
                              the 1.0.1 constants (``$GEOFUNC_EXTRA_OBJECTS`` is ignored).

Standard library only; nothing here imports the add-on or bpy.
"""
from __future__ import annotations

import hashlib
import os
import warnings

from . import ExtraObjectsError

warnings.warn("geofunc.extra is deprecated: since geofunc 1.0.2 no route uses the curve add-on "
              "(geofunc-extra-objects); find() returns None", DeprecationWarning, stacklevel=2)

__all__ = ["ENV_VAR", "DIST", "MODULE", "ADDON", "ADDON_TREE_SHA256", "ADDON_FILES", "LICENCE", "ExtraObjectsError",
           "tree_sha256", "find", "report"]

ENV_VAR = "GEOFUNC_EXTRA_OBJECTS"
DIST = "geofunc-extra-objects"
MODULE = "geofunc_extra_objects"
ADDON = "add_curve_extra_objects"
ADDON_TREE_SHA256 = "274e3a3ced398d31b3f4fce4f8d61670af8af1609520adb60fa35a174fdbfab7"
ADDON_FILES = 11
LICENCE = "GPL-2.0-or-later"


def tree_sha256(addon_dir) -> dict:
    """{"sha256", "files"} of an add-on directory: sha256 over ``<relative path>\\0<sha256 of the file>\\n`` in sorted
    order, every file below it but ``__pycache__`` and bytecode (the 1.0.1 rule)."""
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


def find(extra_objects=None) -> None:
    """None: since geofunc 1.0.2 no route uses the curve add-on (``extra_objects`` and ``$GEOFUNC_EXTRA_OBJECTS`` are
    ignored; 1.0.1 returned the add-on found, or raised ExtraObjectsError for one that did not verify)."""
    return None


def report(extra_objects=None) -> dict:
    """What `geofunc doctor` reported in 1.0.1, for the add-on that is no longer used: never raises."""
    return {"found": False, "ok": False, "used": False, "licence": LICENCE, "distribution": DIST,
            "routes": "gf.spiral, gf.lathe(<curve object>) need no add-on since geofunc 1.0.2"}
