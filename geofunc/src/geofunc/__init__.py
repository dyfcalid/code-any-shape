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

Since 1.1.0 a second runtime is available, chosen explicitly: Blender 5.2.6 as the ``bpy`` module, in a private
CPython 3.13 that ``geofunc.setup()`` (``geofunc setup``) installs from a hash-locked list (about 1.1 GB):

    geofunc.setup()                                              # once
    status = geofunc.run("bracket.py", "bracket.glb", runtime="bpy")

On CPython 3.13 (Linux x86-64), ``pip install "geofunc[bpy]"`` puts the same bpy, numpy and tbb into geofunc's own
environment instead, which is used when no runtime of ``geofunc setup`` is found.

Its profile is ``gf-1-bpy52`` (``PROFILES``): the words and operation versions of ``gf-1``, on another Blender, so
some programs build other meshes; every record names its profile
(``gf_profile``).  The default
runtime, its profile ``gf-1`` and the meaning of ``blender=`` / ``$GEOFUNC_BLENDER`` are those of 1.0.1 and 1.0.2.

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
from .exec.runtimes import PROFILES, RUNTIMES
from .exec.sandbox import SandboxUnavailable
from .payload import PayloadError, runtime_sha256

__version__ = "1.1.0"


class ExtraObjectsError(RuntimeError):
    """geofunc 1.0.1: the optional curve add-on named or installed was not the verified one.  Kept so that code
    written for 1.0.1 still imports; nothing raises it since 1.0.2, which needs no add-on."""


LANGUAGE = "gf4"                                   # the spelling of the language a program is written in
PROFILE = "gf-1"                                 # the table of operation versions the runtime executes, on Blender
#                                                  5.0.1: the default runtime's profile (PROFILES: both runtimes')
REGISTRY_VERSION = payload.registry_version()     # of the vendored vocabulary registry (None: no payload)

__all__ = [
    "run", "run_many", "setup", "find_blender", "doctor", "words", "seed_for", "session",
    "runtime_sha256", "fingerprint",
    "LANGUAGE", "PROFILE", "PROFILES", "RUNTIMES", "REGISTRY_VERSION",
    "BlenderNotFound", "BlenderVersionError", "ExtraObjectsError", "PayloadError", "SandboxUnavailable",
    "WorkerError",
]


def words() -> list:
    """The vocabulary of the language: one record per ``gf`` word, texture kind and selector --
    ``name``, ``call`` (its signature as a call), ``returns``, ``kind``, ``section``, ``layer``,
    ``version`` and one line of ``semantics``."""
    return payload.words(LANGUAGE, PROFILE)


def setup(dir=None, python=None, force=False, log=print) -> dict:      # noqa: A002 (the command's option)
    """Install the opt-in bpy runtime once (``runtime="bpy"``, profile gf-1-bpy52): CPython 3.13 (a pinned
    python-build-standalone release) with Blender 5.2.6 as the ``bpy`` module, numpy 2.5.5 and TBB's malloc proxy,
    every wheel from the hash lock, in ``dir`` (default ``$GEOFUNC_BPY_HOME``, else
    ``$XDG_CACHE_HOME/geofunc/bpy-5.2.6``, else ``~/.cache/geofunc/bpy-5.2.6``; exec/bpyenv.py).  A complete runtime
    is kept unless ``force``; ``python`` names a CPython 3.13 to build on instead of the download.  Returns what was
    installed (the runtime's ``geofunc-runtime.json``).  The default runtime, the Blender 5.0.1 binary, is not
    installed by geofunc."""
    from .exec.bpyenv import setup as install
    return install(dir, python=python, force=force, log=log)


def doctor(blender=None, run=True, extra_objects=None, runtime=None, bpy_home=None) -> dict:
    """Check that programs can run here: the runtime payload, the fonts, the sandbox, the
    runtime (``runtime``: the Blender 5.0.1 binary by default, or the bpy runtime) and (``run=True``) one small program
    end to end.  ``report["ok"]``.  ``extra_objects`` is accepted and ignored (geofunc 1.0.1: the optional curve
    add-on)."""
    from ._doctor import doctor as check
    return check(blender=blender, run=run, extra_objects=extra_objects, runtime=runtime, bpy_home=bpy_home)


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

    Not in this version: programs run in a Blender process of their own through ``run`` / ``run_many`` -- an external
    Blender 5.0.1, or (``runtime="bpy"``) Blender 5.2.6 as the bpy module in the Python ``geofunc setup`` installs."""
    raise NotImplementedError(
        "geofunc.session() -- an in-process backend on Blender's `bpy` module -- is "
        f"not implemented in geofunc {__version__}; run programs with geofunc.run() / geofunc.run_many() "
        "on an external Blender 5.0.1 (installed separately: $GEOFUNC_BLENDER, --blender or PATH) or, with "
        "runtime=\"bpy\", on the bpy runtime that `geofunc setup` installs")
