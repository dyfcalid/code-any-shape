# SPDX-License-Identifier: Apache-2.0
"""GeoFunc -- a functional geometry language: short Python programs over the namespace ``gf``
that build a mesh, executed in Blender.

    import geofunc

    status = geofunc.run("bracket.py", "bracket.glb")            # one program -> one GLB
    results = geofunc.run_many(items, "out/", workers=8)         # many programs, resumable

A program defines ``geometry()`` and returns a value built from ``gf`` words (``gf.box``,
``gf.cut``, ``gf.solid`` ...); ``geofunc.words()`` lists the vocabulary.  Programs run in an
external Blender 5.0.1 (``find_blender``), single-threaded, in a sandbox, on the runtime payload
this package carries, from a seed that belongs to the sample and after a reset of Blender's
state (docs/execution.md says what a result depends on).  A program sees the language's names
only (``strict=True``, the default); ``strict=False`` gives it the runtime's whole prelude, for
evaluating model predictions.  Nothing else needs installing: since 1.0.2 the routes that used Blender's former
"Extra Objects" curve add-on (``gf.spiral``, ``gf.lathe`` of a curve object) are geofunc's own code, written with
reference to the add-on's source (NOTICE 2f).  ``geofunc.extra``, 1.0.1's locator of that add-on, is a deprecated
shim, imported on first access.

A run records ``geofunc.__version__``, ``geofunc.runtime_sha256()`` (the code Blender loads, its data files
included) and ``geofunc.fingerprint()`` (this package's Python source).

The host side -- everything importable here -- needs only the standard library.
"""
from __future__ import annotations

import hashlib
import pathlib

from . import payload
from .exec.blender import BlenderNotFound, BlenderVersionError, find_blender
from .exec.launcher import WorkerError, run, run_many
from .exec.program import seed_for
from .exec.sandbox import SandboxUnavailable
from .payload import PayloadError, runtime_sha256

__version__ = "1.0.2"


class ExtraObjectsError(RuntimeError):
    """geofunc 1.0.1: the optional curve add-on named or installed was not the verified one.  Kept so that code
    written for 1.0.1 still imports; nothing raises it since 1.0.2, which needs no add-on."""


LANGUAGE = "gf4"                                   # the spelling of the language a program is written in
PROFILE = "gf-1"                                 # the table of operation versions the runtime executes
REGISTRY_VERSION = payload.registry_version()     # of the vendored vocabulary registry (None: no payload)

__all__ = [
    "run", "run_many", "find_blender", "doctor", "words", "seed_for", "session",
    "runtime_sha256", "fingerprint",
    "LANGUAGE", "PROFILE", "REGISTRY_VERSION",
    "BlenderNotFound", "BlenderVersionError", "ExtraObjectsError", "PayloadError", "SandboxUnavailable",
    "WorkerError",
]


def words() -> list:
    """The vocabulary of the language: one record per ``gf`` word, texture kind and selector --
    ``name``, ``call`` (its signature as a call), ``returns``, ``kind``, ``section``, ``layer``,
    ``version`` and one line of ``semantics``."""
    return payload.words(LANGUAGE, PROFILE)


def doctor(blender=None, run=True, extra_objects=None) -> dict:
    """Check that programs can run here: the runtime payload, the fonts, the sandbox, the
    Blender binary and (``run=True``) one small program end to end.  ``report["ok"]``.
    ``extra_objects`` is accepted and ignored (geofunc 1.0.1: the optional curve add-on)."""
    from ._doctor import doctor as check
    return check(blender=blender, run=run, extra_objects=extra_objects)


def __getattr__(name: str):
    # PEP 562: geofunc 1.0.1's `import geofunc` imported ``geofunc.extra``; 1.0.2 imports the deprecated shim on the
    # first access, so its DeprecationWarning comes only when it is used.  (importlib, not `from . import extra`:
    # that statement asks hasattr() first, which would call this function again.)
    if name == "extra":
        import importlib
        return importlib.import_module(__name__ + ".extra")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def fingerprint() -> str:
    """Digest of the Python source.

    A digest of every ``.py`` file of the installed package, the runtime payload's included: what a
    run records beside ``__version__``.  It covers no data file -- not the registry's generated
    block (``_runtime/geofunc_rt/registry_data/words_v1.literal``), the font store, the licence
    texts or the payload's ``CHANGES.json`` / ``MANIFEST.json`` --, so a change of one of those
    leaves it unchanged.  The digests that cover data files: ``runtime_sha256()`` (every file
    Blender loads, the literal and the fonts included) and the payload manifest's
    ``package_sha256`` (every file of the payload); record them beside
    it."""
    root = pathlib.Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def session(*args, **kwargs):
    """An in-process backend (``with geofunc.session() as gf: ...`` on Blender's ``bpy`` module).

    Not in this version: programs run in an external Blender 5.0.1 through ``run`` / ``run_many``."""
    raise NotImplementedError(
        "geofunc.session() -- an in-process backend on Blender's `bpy` module -- is "
        f"not implemented in geofunc {__version__}; run programs with geofunc.run() / geofunc.run_many() "
        "on an external Blender 5.0.1 (installed separately: $GEOFUNC_BLENDER, --blender or PATH)")
