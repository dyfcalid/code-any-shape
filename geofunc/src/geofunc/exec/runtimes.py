# SPDX-License-Identifier: Apache-2.0
"""Which runtime runs the programs (geofunc 1.1.0): two, each with its profile.

    runtime   what runs the programs                                         profile       found by
    binary    the official Blender 5.0.1 binary (the default; as in 1.0.x)   gf-1          exec/blender.py
    bpy       Blender 5.2.6 as the bpy module (setup or geofunc[bpy])        gf-1-bpy52    exec/bpyrt.py

The runtime is the ``runtime=`` argument of run / run_many / doctor (``--runtime`` on the command line), else
``$GEOFUNC_RUNTIME``, else ``binary``; an argument beats the environment, so ``blender=`` (``--blender``) without
``runtime=`` selects the binary whatever ``$GEOFUNC_RUNTIME`` says (code written for 1.0.x keeps running the binary it
names).  ``blender=`` (``--blender``, else ``$GEOFUNC_BLENDER``) names the binary of the default runtime,
``bpy_home=`` (``--bpy-home``, else ``$GEOFUNC_BPY_HOME``) the bpy runtime's directory.  Only the arguments are refused
with the other runtime (``blender=`` with ``runtime="bpy"``, ``bpy_home=`` when the binary is chosen); the other
runtime ignores the variables.  A refusal names where each choice came from.  The two profiles have the same
words and operation versions; their meshes differ for a share of programs, so a record
says which one made it (``gf_profile``, runtime.json's ``profile`` and ``runtime``).

Standard library only.
"""
from __future__ import annotations

import os

from . import blender as _blender
from . import bpyrt as _bpyrt

RUNTIMES = ("binary", "bpy")
RUNTIME_ENV = "GEOFUNC_RUNTIME"
DEFAULT = "binary"
PROFILES = {"binary": "gf-1", "bpy": _bpyrt.PROFILE}


def kind(runtime=None) -> str:
    """the runtime asked for: the argument, else $GEOFUNC_RUNTIME, else ``binary``; ValueError for another name"""
    value = runtime if runtime is not None else (os.environ.get(RUNTIME_ENV) or DEFAULT)
    if value not in RUNTIMES:
        src = "runtime=" if runtime is not None else "$" + RUNTIME_ENV
        raise ValueError(f"{src} {value!r}: one of {RUNTIMES} (binary: Blender 5.0.1, profile gf-1, the default; "
                         f"bpy: Blender 5.2.6 as the bpy module, profile {_bpyrt.PROFILE}, installed by `geofunc "
                         f"setup` or {_bpyrt.EXTRA})")
    return value


class Runtime:
    """A runtime that was found and accepted: ``kind`` (binary / bpy), ``exe`` (the Blender binary, or the bpy
    runtime's Python), ``source`` (where it was named), ``profile``, ``home`` (the bpy runtime's directory -- for the
    environment geofunc runs in, its prefix -- else None) and ``info`` (its probe)."""

    __slots__ = ("kind", "exe", "source", "profile", "home", "info")

    def __init__(self, kind, exe, source, info, home=None):
        self.kind, self.exe, self.source, self.info, self.home = kind, exe, source, info, home
        self.profile = PROFILES[kind]

    def __repr__(self):
        return f"Runtime({self.kind!r}, {self.exe!r}, profile={self.profile!r})"

    def __fspath__(self):
        return self.exe

    def command(self) -> list:
        """the command that starts a worker (Blender's options follow it)"""
        return [str(self.exe)] if self.kind == "binary" else _bpyrt.command(self.exe)

    def read_dirs(self) -> list:
        """the directories a worker of this runtime reads (beyond its own, the payload and the system's): the
        binary's directory, or the bpy runtime's (bpyrt.read_dirs)"""
        if self.kind == "binary":
            return [os.path.dirname(os.path.realpath(self.exe))]
        return _bpyrt.read_dirs(self.home, self.info)

    def stamp(self) -> dict:
        """runtime.json's fields of this runtime"""
        info = self.info
        out = {"runtime": self.kind, "profile": self.profile, "blender": info.get("version_line"),
               "blender_bin": info.get("realpath"), "blender_build": info.get("build")}
        if self.kind == "bpy":
            rec = info.get("record") or {}
            out.update(blender_python=info.get("python"), blender_numpy=info.get("numpy"),
                       blender_malloc=info.get("malloc"), bpy_home=self.home, bpy_lock_sha256=rec.get("lock_sha256"),
                       bpy_install=info.get("install", "setup"))
        return out


def resolve(runtime=None, blender=None, bpy_home=None) -> str:
    """the runtime asked for by the arguments and the environment (module doc): an argument beats $GEOFUNC_RUNTIME,
    so ``blender=`` without ``runtime=`` selects the binary; ValueError for a contradictory request, naming where each
    side came from"""
    if runtime is None and blender is not None:
        if bpy_home is not None:
            raise ValueError("blender= (--blender) names the Blender 5.0.1 binary of the default runtime and bpy_home= "
                             "(--bpy-home) the bpy runtime: pass one of them, or runtime= (--runtime)")
        return "binary"
    k = kind(runtime)
    env = os.environ.get(RUNTIME_ENV)
    src = (f'runtime="{k}" (--runtime {k})' if runtime is not None
           else f"${RUNTIME_ENV}={env}" if env else "the default runtime")
    if k == "binary" and bpy_home is not None:
        raise ValueError(f"bpy_home= (--bpy-home) names the bpy runtime, but {src} is the Blender 5.0.1 binary: "
                         "pass runtime=\"bpy\" (--runtime bpy) with it")
    if k == "bpy" and blender is not None:
        raise ValueError(f"blender= (--blender) names the Blender 5.0.1 binary of the default runtime, but {src} asks "
                         "for the bpy runtime, the directory `geofunc setup` makes: bpy_home= (--bpy-home) or "
                         f"${_bpyrt.HOME_ENV}")
    return k


def select(runtime=None, blender=None, bpy_home=None) -> Runtime:
    """the runtime to use (module doc), found and accepted; BlenderNotFound / BlenderVersionError otherwise,
    ValueError for a contradictory request"""
    k = resolve(runtime, blender, bpy_home)
    if k == "binary":
        exe, source = _blender.locate(blender)
        return Runtime("binary", exe, source, _blender.check(exe))
    home, source = _bpyrt.locate(bpy_home)
    info = _bpyrt.accept(home, source)
    return Runtime("bpy", info["exe"], source, info, home=info["home"])
