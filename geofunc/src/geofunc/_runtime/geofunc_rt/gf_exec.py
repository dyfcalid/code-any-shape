"""Executor hooks of the GeoFunc runtime (spec 7.1 G1, 8.1).  Runs under Blender's bundled Python.

The `gf` a program sees is the runtime namespace (geofunc_rt/runtime.py: recording front-end, op versions, dual
values, edge ops, gf.gn backends); the static v0 namespace geofunc_rt/gf_ns.py stays for the V3 identity tests.  The
executor-side functions live here so that no program text can reach them as `gf.<name>`.
"""
import builtins
import re
import sys

from . import registry as _R
from . import gf_ns as _gf
# G1 implicit entry: gf_spell.entry_mode + the island-fn rule; stdlib, so it lives with THE reset
from .exec_reset import entry_mode  # noqa: F401,E402

PF_PATH = "pfpath-2"
_EDGE_NAMES =re.compile(r"\bgf\.(?:fillet|chamfer|tag|sel)\b|\bpf\.shape\.(?:fillet|chamfer|tag)\b|\bpf\.sel\b")
_STATE = {"ns": None, "last": None, "builtin": False}


def install(namespace=None, profile=None):
    """Bind the runtime `gf` (geofunc_rt/runtime.py) into `namespace` (a dict), or as a builtin when None (a program
    or a later prelude that binds its own `gf` wins).  Keeps every pf name the prelude bound."""
    from . import runtime
    g = runtime.build_namespace(profile or runtime.DEFAULT_PROFILE)
    _STATE["ns"] = g
    if namespace is None:
        builtins.gf = g
        _STATE["builtin"] = True
    else:
        namespace["gf"] = g
    return g


def reset():
    """per program: gf_ns' tables and the runtime's state.  a failure is never swallowed --
    ResetFailed (geofunc_rt/exec_reset.py); only a runtime that cannot be imported (the v0 namespace alone) is skipped"""
    from .exec_reset import ResetFailed
    try:
        _gf._reset()
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("gf_ns", e) from e
    try:
        from . import runtime
    except ImportError:                             # no runtime installed: the v0 namespace only
        return
    try:
        runtime.reset()
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("runtime", e) from e


def edge_twin_reasons(text):
    """the reasons (runtime.edge_twin_reasons) a program needs the attribute-adding construct twins"""
    from . import runtime
    return runtime.edge_twin_reasons(text, fillet_native=runtime.version_of("fillet") != "v0")


def _rebind_builtin():
    """the executor re-binds every name it injects, per program (spec 8.1 reset contract): builtins.gf
    when install() bound the runtime namespace there"""
    if _STATE["builtin"] and _STATE["ns"] is not None and getattr(builtins, "gf", None) is not _STATE["ns"]:
        builtins.gf = _STATE["ns"]
        return True
    return False


def _begin(reasons):
    from . import runtime
    rebound = _rebind_builtin()
    runtime.set_edge_program(bool(reasons))
    runtime.STATE.edge_reasons = list(reasons)
    if rebound:
        runtime.STATE.recorder.event("builtin", "rebound", "gf")


def begin_program(text, reset_done=False):
    """per program, after executor_reset / .reset: the runtime's state, the injected `gf` re-bound, and the edge twins iff needed (reset_done: the executor ran reset() itself already, with the rest of its reset: -A3)"""
    if not reset_done:
        reset()
    _STATE["last"] = None
    if _STATE["ns"] is not None:
        _begin(edge_twin_reasons(text))


def begin_prelude(profile=None, reasons=None):
    """per program, for an executor without these hooks (runtime_prelude_line): install the runtime namespace once per process (the profile of the first install wins"""
    from . import runtime
    if _STATE["ns"] is None:
        install({}, profile)
    elif profile is not None and runtime.STATE.profile_name != profile:
        raise RuntimeError(f"gf runtime: installed with profile {runtime.STATE.profile_name!r}, "
                           f"a program asks for {profile!r}")
    reset()
    _STATE["last"] = None
    _begin(["unknown text (fail closed)"] if reasons is None else reasons)
    return _STATE["ns"]


def finish_program(namespace, text):
    """G1: a gf text with an implicit entry (a bare `def geometry()` and no `*_result`) gets its asset_result here"""
    if namespace is None or any(k.endswith("_result") for k in namespace) or "geometry" not in namespace:
        return None
    if not re.search(r"\bgf\.", text or ""):
        return None
    mode = entry_mode(text)
    if mode is not None:
        return run_entry(namespace, mode)
    return None


def run_entry(namespace, mode):
    return _gf._run_entry(namespace, mode)
