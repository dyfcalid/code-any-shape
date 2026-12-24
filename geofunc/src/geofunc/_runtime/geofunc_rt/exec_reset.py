"""THE per-program reset of every program executor (GeoFunc spec 8.1, "reset in one place": every executor calls
this module).

Runs under Blender's bundled Python.  Module level imports stdlib + geofunc_rt.registry (stdlib only);
bpy, the gf executor hooks (geofunc_rt/gf_exec.py), rt_base, the runtime and edge_ops are imported
lazily, at the moments the executor imports them, so the import order a program meets is
unchanged.

The order (the gf flavour's second kc pass was dropped: a reset audit found it removed
nothing in 2,257 / 2,257 programs):

The purge list has ONE definition, geofunc_rt/registry.py RESET_CONTRACT["purge"]; this module never spells it
(the development repository's reset test scans the tree for new copies).
"""
from __future__ import annotations

import builtins
import os
import re
import sys
import types

from . import registry as R
from . import _names

VERSION = "exec_reset-2026-11-06a"
FLAVOURS = ("gf",)
MODES = {"exec": None, "audit": "gf"}
WORKER_FIRST = tuple(R.RESET_CONTRACT["worker_first"])
PURGE = tuple(R.RESET_CONTRACT["purge"])

_STATE = {"factory": None, "factory_kc": None, "gf_installed": False, "edge_profile": None, "edge": False,
          "audit": {}, "impl": "pf_x", "forced": False, "purge_skips": 0}


class ResetFailed(RuntimeError):
    """a step of the per-program reset (or the
    seeding) failed.  The process is no longer known to be clean, so the program must not run in it: the worker records
    the failure apart from the status file and exits (tools/exec_worker.py EXIT_RESET_FAILED); the launcher runs the
    program again in a fresh worker.  `step` names the step; the cause is chained."""

    def __init__(self, step, exc):
        self.step = step
        super().__init__(f"reset step {step!r} failed: {type(exc).__name__}: {exc}"[:1000])
# the profile whose per-program reset is geofunc's (geofunc_rt/rt_base)
PROFILE = R.DEFAULT_PROFILE


def resolve_profile(profile):
    """THE executor-profile name rule (tools/exec_worker.py calls this one): None / '' / 'gf' ->
    registry.DEFAULT_PROFILE (gf-1); a registry.PROFILES name (gf-1, the only one) -> itself; anything else
    ValueError -- 'pf' and PF_PROFILE too (the pf executor is gone)"""
    if profile in (None, "", "gf"):
        return R.DEFAULT_PROFILE
    if profile in R.PROFILES:
        return profile
    raise ValueError(f"unknown executor profile {profile!r}; known: {sorted(R.PROFILES)} "
                     "(alias: gf)")


def reset_impl(flavour, profile=None):
    """which runtime's per-program reset (steps 5 and 8) a program gets: 'rt_base' = geofunc's (geofunc_rt/rt_base), the reset of gf-1 -- the one profile resolve_profile admits (another raises ValueError there), so '' ('s reset of the older profiles) is never returned."""
    forced = ""
    if resolve_profile(profile) == PROFILE:
        return "rt_base"
    return "pf_x"


def flavour_of(profile, edge_profile=None):
    """'gf' -- the one flavour -- for an
    executor profile resolve_profile admits; its ValueError for any other (edge_profile is not read)"""
    profile = resolve_profile(profile)
    return "gf"


def check_mode(mode, flavour):
    """None when tools/exec_worker.py can run `mode` in `flavour`, else the reason: MODES = exec and audit (the gf
    flavour); the old modes det / gn-replay / lift-compare / p1-gate are unknown modes"""
    if mode not in MODES:
        return f"unknown mode {mode!r} (modes: {sorted(MODES)})"
    need = MODES[mode]
    if need is not None and flavour != need:
        return f"mode {mode!r} runs in the {need} flavour (got {flavour!r})"
    return None


# the mode / flavour options of tools/exec_worker.py: option -> (default, allowed values, the modes it serves (None:
# any), the flavours it serves (None: any)) -- empty (--lift-words / --det-factory / --gn-diag
# left with their modes and flavours)
MODE_OPTIONS = {}


def check_mode_args(mode, flavour, opts):
    """None when every mode option in `opts` ({'--key': value}) serves `mode` in `flavour`, else the reason (refuse
    rather than approximate).  An unknown key, a value outside the option's choices, or a
    NON-DEFAULT value in a mode / flavour that would ignore it is refused; the default value is accepted anywhere (it
    changes nothing).  MODE_OPTIONS is empty so every key is unknown; tools/exec_worker.py main
    calls this rule with no option."""
    for key, val in opts.items():
        if key not in MODE_OPTIONS:
            return f"unknown mode option {key!r} (known: {sorted(MODE_OPTIONS)})"
        default, choices, modes, flavours = MODE_OPTIONS[key]
        val = str(val)
        if val not in choices:
            return f"{key} {val!r}: one of {choices}"
        if val == default:
            continue
        if modes is not None and mode not in modes:
            return f"{key} {val} serves mode {' / '.join(modes)} only (mode {mode!r} would ignore it)"
        if flavours is not None and flavour not in flavours:
            return f"{key} {val} serves the {' / '.join(flavours)} flavour only (flavour {flavour!r} would ignore it)"
    return None


# =================================================================================================== the scene side
def _count(bpy):
    return None


def _diff(before, after):
    if before is None:
        return None
    return {k: before[k] - after.get(k, 0) for k in before if before[k] - after.get(k, 0)}


def _purge(bpy, factory):
    """the kc purge: every collection of RESET_CONTRACT['purge'] emptied, the factory collections kept (all go
    when `factory` is empty), then the orphans (an ID that cannot be removed directly, e.g. Blender 5.0's shape keys:
    RESET_CONTRACT['noop_5_0'], stays and goes with its owner / the orphan purge)"""
    for name in PURGE:
        coll = getattr(bpy.data, name, None)
        if coll is None or not hasattr(coll, "remove"):
            continue
        for d in list(coll):
            if name == "collections" and d.name in factory:
                continue
            try:
                coll.remove(d)
            except Exception:  # noqa: BLE001  (an ID that cannot be removed directly: Blender 5.0's shape keys --
                _STATE["purge_skips"] += 1     # RESET_CONTRACT['noop_5_0']; it goes with its owner / the orphan purge;
                #                                counted, status event reset:purge_skip)
    try:
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("orphans_purge", e) from e


def _clear_registries():
    """'s per-program registries through 's single entry point (RESET_CONTRACT['entry_point']"""
    from . import rt_base
    rt_base.clear_program_registries()


def worker_reset():
    """steps 1-6: the worker's own reset (once an older worker's `_reset`; that alias and its
    importers' hook are gone ); reset_program runs it first"""
    import bpy
    if _STATE["factory"] is None:
        _STATE["factory"] = {c.name for c in bpy.data.collections}
    before = _count(bpy)
    for name in WORKER_FIRST:
        coll = getattr(bpy.data, name)
        for d in list(coll):
            if name == "objects":
                coll.remove(d, do_unlink=True)
            else:
                coll.remove(d)
    _purge(bpy, _STATE["factory"])
    # scene state a program may change and the next program in this process would inherit: the 3D cursor
    # (primitive adds / origin_set use it), the mesh select mode (edit-mode selection ops), the frame
    try:
        sc = bpy.context.scene
        sc.cursor.location = (0.0, 0.0, 0.0)
        sc.cursor.rotation_euler = (0.0, 0.0, 0.0)
        sc.tool_settings.mesh_select_mode = (True, False, False)
        sc.frame_current = 1
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("scene_state", e) from e     # never swallowed
    try:
        _clear_registries()
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("registries", e) from e
    # a builtin `gf` an earlier program set is removed (or the executor's own restored), and an earlier
    # prelude-managed gf program's edge twins are switched off (a no-op until the prelude module is loaded)
    gfp = sys.modules.get(_names.mod("gf_prelude"))
    if gfp is not None:
        try:
            gfp.executor_reset()
        except Exception as e:  # noqa: BLE001
            raise ResetFailed("prelude_reset", e) from e
    if before is not None:
        _STATE["audit"]["worker"] = _diff(before, _count(bpy))


def reset_program(key, flavour, profile=None, edge_profile=None, bind_gf=True, *, lift_words=False, extra_pass=None,
                  worker_clear=None):
    """the whole per-program reset (steps 1-8 of the module doc) before the program of sample `key` (the work item's
    seed_key or id).  `flavour` must be 'gf' and `profile` the gf runtime profile (resolve_profile's rule);
    `worker_clear` = a callable that replaces steps 1-6 (tools/exec_worker.py passes its extension's worker_reset;
    default worker_reset).  `edge_profile` / `bind_gf` / `lift_words` (the edge flavour's binding) and `extra_pass`
    (det mode's second kc pass) are accepted and not read: their flavour and mode are gone ."""
    if flavour not in FLAVOURS:
        raise ValueError(f"flavour {flavour!r}")
    _STATE["audit"] = {}
    _STATE["purge_skips"] = 0
    _STATE["impl"] = reset_impl(flavour, profile)
    _STATE["forced"] = bool("")
    # every step below raises ResetFailed instead of being swallowed -- a program never runs
    # in a process whose reset failed (tools/exec_worker.py stops the worker; the launcher runs it in a fresh one)
    try:
        (worker_clear or worker_reset)()
    except ResetFailed:
        raise
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("worker_reset", e) from e
    if _STATE["impl"] == "rt_base":
        from . import rt_base
        try:
            rt_base.drop_attr_bridge()
        except Exception as e:  # noqa: BLE001
            raise ResetFailed("attr_bridge", e) from e
    if not _STATE["gf_installed"]:
        from . import gf_exec
        try:
            gf_exec.install(None, resolve_profile(profile))
        except Exception as e:  # noqa: BLE001
            raise ResetFailed("install", e) from e
        _STATE["gf_installed"] = True
    try:
        from . import rt_base
        rt_base.reset(rt_base.seed_for(key))
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("rt_base", e) from e


def reset_state(flavour):
    """the runtime's per-program state (gf: geofunc_rt/gf_exec.reset = gf_ns' tables + runtime.reset: the DAG,
    profile and namespace restore, dual / edge tables), the first half of begin_program, done before the program's start
    line with the rest of the reset (ResetFailed when it fails); begin_program(text, flavour, reset_done=True) then
    does the text-dependent half only"""
    from . import gf_exec
    try:
        gf_exec.reset()
    except ResetFailed:
        raise
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("runtime_reset", e) from e


def begin_program(text, flavour, reset_done=False):
    """step 9: the per-program begin that needs the program's text (reset_done: reset_state ran already, -A3)"""
    from . import gf_exec
    gf_exec.begin_program(text, reset_done=reset_done)


def finish_program(ns, text, flavour, run_path=None):
    """after the module ran (inside the run's stdout redirect and recorder bracket, as before): G1 implicit entry"""
    if flavour == "gf":
        from . import gf_exec
        gf_exec.finish_program(ns, text)
    return ns


_ISLAND_BMESH = "_gf_island_bmesh"


def entry_mode(text):
    """G1 (spec 7.1): the executors' implicit-entry decision for a gf text = geofunc_rt/gf_spell.entry_mode, except
    that a `bmesh` name inside the fn of a gf.island(x, fn) call -- a lambda in that position, or a function whose name
    is passed there (positional or fn=) -- is not a reason for 'call': L2b admits bmesh only there (registry lint
    note).  Without it every island text got 'call' (asset_result = geometry(),
    an unrealised value) and the executor exported every scene mesh, the island's intermediates included -- the
    reason gf.island was held (registry ISLAND_HOLD).  Decided by gf_spell itself on the text with those names
    renamed, so the rule stays gf_spell's; a text whose bmesh (or bpy) use lies outside island fns stays 'call'.
    A NAMED fn is exempt only when its name is bound exactly once in the text, by a def, and every load of the name
    is the fn argument of a gf.island call (a fn also called directly, or a name defined
    twice / shadowed, keeps 'call'); helpers called from an island fn are not followed (conservative).
    stdlib only (geofunc_rt/gf_exec.entry_mode re-exports it; the gf and edge flavours' finish_program use it)."""
    from . import gf_spell
    mode = gf_spell.entry_mode(text)
    if mode != "call" or "island" not in (text or "") or "bmesh" not in text:
        return mode
    import ast
    import collections
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return mode
    fns, lambdas, fn_args = set(), [], set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "island" \
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "gf":
            cand = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == "fn"), None)
            if isinstance(cand, ast.Name):
                fns.add(cand.id)
                fn_args.add(id(cand))
            elif isinstance(cand, ast.Lambda):
                lambdas.append(cand)
    binds, other_loads = collections.Counter(), set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            binds[n.name] += 1
        elif isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                if id(n) not in fn_args:
                    other_loads.add(n.id)
            else:
                binds[n.id] += 1                       # Store / Del
        elif isinstance(n, ast.arg):
            binds[n.arg] += 1
        elif isinstance(n, ast.alias):
            binds[(n.asname or n.name).split(".")[0]] += 1
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            binds.update(n.names)
        elif isinstance(getattr(n, "name", None), str) and not isinstance(n, ast.alias):
            binds[n.name] += 1                         # except ... as name, match-case captures
        elif isinstance(getattr(n, "rest", None), str):
            binds[n.rest] += 1                         # match {**rest}
    fns = {f for f in fns if binds[f] == 1 and f not in other_loads}
    scopes = lambdas + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n.name in fns]
    hit = 0
    for sc in scopes:
        for n in ast.walk(sc):
            if isinstance(n, ast.Name) and n.id == "bmesh":
                n.id = _ISLAND_BMESH
                hit += 1
    if not hit:
        return mode
    return gf_spell.entry_mode(ast.unparse(tree))


def status_fields(flavour):
    """the flavour's fields of a finished program's status record (after `threads`)"""
    from . import runtime
    rec = {"gf_profile": runtime.STATE.profile_name, "gf_rt": runtime.program_stats()}
    if _STATE["purge_skips"]:                   # datablocks the reset could not remove directly
        rec["gf_rt"]["events"]["reset:purge_skip"] = _STATE["purge_skips"]
    if _PROC["restored"]:                       # process state an earlier program had changed
        rec["gf_rt"]["events"]["reset:restored"] = _PROC["restored"]
    # the program's events by class (registry STATUS_EVENTS: noop / degraded / labels / info / unclassified)
    rec["gf_deg"] = R.event_classes(rec["gf_rt"].get("events"))
    if _STATE["impl"] != "pf_x" or _STATE["forced"]:   # gf-1 or any forced A/B arm: which reset ran
        rec["gf_reset"] = _STATE["impl"]                # (old profiles' unforced records unchanged)
    if _STATE["impl"] == "rt_base":
        from . import rt_base
        if rt_base.attr_bridge_on():
            rec["gf_bridge"] = "on"                     # in its text); dropped before the next program
    return rec


def audit():
    """datablocks the last reset removed per pass: {} """
    return dict(_STATE["audit"])


PROC_TOP = ("builtins", "math", "random", "itertools", "numpy", "mathutils", "bmesh", "warnings",
            # the permissive prelude's modules (gf_ns.PRELUDE; statistics, colorsys and cmath are first imported by
            # that prelude: the snapshot imports them itself)
            "functools", "collections", "statistics", "dataclasses", "types", "copy", "bisect", "colorsys", "string",
            "operator", "contextlib", "cmath", "hashlib",
            # what the worker, its runner and the sandbox module use between two programs
            "os", "posixpath", "json", "shutil", "io", "time", "runpy", "traceback", "tempfile", "re", "stat", "glob",
            "inspect", "ctypes")
# numpy's submodules that numpy 1.x imported with numpy itself and numpy 2.x (the bpy module's, geofunc 1.1.0's opt-in
# runtime) imports at their first use (np.ma also at every export: the glTF exporter's np.unique reaches it): with numpy
# 2 they are imported before the snapshot, as numpy 1.x had them, so a program that first touches one does not leave
# the next program half of it (restore_process_state).  numpy 1.x (Blender 5.0.1): nothing changes
PROC_SUBMODULES = ("numpy.linalg", "numpy.fft", "numpy.polynomial", "numpy.random", "numpy.ctypeslib", "numpy.ma")
PROC_DEPTH = 3                 # submodules a text names through attributes (np.lib.stride_tricks), three levels at most
PROC_QUIET_ENV = ("GNIR_DEPS",)  # the worker writes it before every program: restored, never counted
_SCALARS = (str, bytes, int, float, bool, type(None))
_SYS_HOOKS = ("stdin", "stdout", "stderr", "excepthook", "displayhook", "unraisablehook", "breakpointhook")
_SYS_LISTS = ("path", "meta_path", "path_hooks")
_MISSING = object()
_PROC = {"snap": None, "restored": 0, "last": []}


def _proc_modules():
    """{name: module} a program can reach through PROC_TOP: each top module and its submodules of the same package
    that are attributes of it, PROC_DEPTH levels deep"""
    out = {}
    todo = [(sys.modules[n], 0) for n in PROC_TOP if sys.modules.get(n) is not None]
    while todo:
        m, d = todo.pop()
        name = getattr(m, "__name__", None)
        if not isinstance(name, str) or name in out:
            continue
        out[name] = m
        if d >= PROC_DEPTH:
            continue
        top = name.split(".")[0]
        for v in list(vars(m).values()):
            if isinstance(v, types.ModuleType):
                vn = getattr(v, "__name__", None)
                if isinstance(vn, str) and vn.split(".")[0] == top and vn not in out:
                    todo.append((v, d + 1))
    return out


def _np():
    return sys.modules.get("numpy")


def _lazy_numpy() -> bool:
    """numpy 2 or later: submodules imported at their first use (PROC_SUBMODULES)"""
    np = _np()
    try:
        return int(str(getattr(np, "__version__", "0")).split(".")[0]) >= 2
    except ValueError:
        return False


def _changed(cur, v):
    """a value a program changed: another object, unless both are equal scalars (a str the worker builds anew for every
    program, tempfile.tempdir, is the same value)"""
    return cur is not v and not (type(cur) is type(v) and isinstance(v, _SCALARS) and cur == v)


def snapshot_process_state():
    """remember the process-level Python state (once, after the first program's reset); -> the number of
    module attributes remembered"""
    import gc
    import importlib
    import threading
    import warnings
    for n in PROC_TOP:                     # the prelude imports some of them only in the first program: import them now
        if n not in sys.modules:
            try:
                importlib.import_module(n)
            except ImportError:
                pass
    lazy = _lazy_numpy()
    for n in PROC_SUBMODULES if lazy else ():
        if n not in sys.modules:
            try:
                importlib.import_module(n)
            except ImportError:
                pass
    snap = {"lazy_numpy": lazy,
            "modules": {n: (m, dict(vars(m))) for n, m in _proc_modules().items()},
            "sys_modules": dict(sys.modules),
            "environ": dict(os.environ),
            "recursion": sys.getrecursionlimit(),
            "int_digits": sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None,
            "hooks": {k: getattr(sys, k, None) for k in _SYS_HOOKS},
            "sys_attrs": {k: getattr(sys, k) for k in ("dont_write_bytecode",) if hasattr(sys, k)},
            "lists": {k: list(getattr(sys, k)) for k in _SYS_LISTS},
            "importer_cache": dict(sys.path_importer_cache),
            "trace": (sys.gettrace(), sys.getprofile()),
            "warnings": (list(warnings.filters), dict(warnings.onceregistry)),
            "gc": (gc.isenabled(), gc.get_threshold()),
            "threads": set(threading.enumerate())}
    old = os.umask(0o022)
    os.umask(old)
    snap["umask"] = old
    np = _np()
    if np is not None:
        snap["np"] = {"err": np.geterr(), "errcall": np.geterrcall(), "bufsize": np.getbufsize(),
                      "print": np.get_printoptions()}
    if "locale" in sys.modules:
        import locale
        snap["locale"] = locale.setlocale(locale.LC_ALL)
    try:
        import resource
        snap["rlimits"] = {n: resource.getrlimit(getattr(resource, n)) for n in dir(resource)
                           if n.startswith("RLIMIT_")}
    except ImportError:
        snap["rlimits"] = {}
    try:
        import signal
        snap["signals"] = {s: signal.getsignal(s) for s in signal.valid_signals()}
        snap["itimers"] = {t: signal.getitimer(t) for t in (signal.ITIMER_REAL, signal.ITIMER_VIRTUAL,
                                                            signal.ITIMER_PROF)}
    except (ImportError, AttributeError, ValueError, OSError):
        snap["signals"], snap["itimers"] = {}, {}
    _PROC["snap"] = snap
    _PROC["restored"] = 0
    return sum(len(d) for _m, d in snap["modules"].values())


def restore_process_state():
    """put back what a program changed in the snapshot's state (before the next program's reset); -> the
    names restored (also counted for the next status record, event reset:restored).  ResetFailed when something cannot
    be restored (the worker then stops: the next program runs in a fresh process).  No-op before the snapshot."""
    snap = _PROC["snap"]
    _PROC["restored"], _PROC["last"] = 0, []
    if snap is None:
        return []
    import gc
    import threading
    import warnings
    done = []
    try:
        if sys.getrecursionlimit() != snap["recursion"]:          # first: what follows needs some depth
            sys.setrecursionlimit(snap["recursion"])
            done.append("recursionlimit")
        cur = os.umask(snap["umask"])
        if cur != snap["umask"]:
            done.append("umask")
        left = [t for t in threading.enumerate() if t not in snap["threads"] and t.is_alive()]
        if left:          # a thread the program started is still running: it could change anything restored below
            raise RuntimeError(f"{len(left)} thread(s) of an earlier program still running: "
                               f"{[t.name for t in left][:5]}")
        for name, m in list(snap["sys_modules"].items()):        # a module object a program replaced or removed
            if sys.modules.get(name, _MISSING) is not m:
                sys.modules[name] = m
                done.append(f"sys.modules[{name}]")
        for name, (m, saved) in snap["modules"].items():           # attributes of the modules a program can name
            cur = vars(m)
            for k in [k for k in cur if k not in saved]:
                v = cur.pop(k)
                done.append(f"{name}.{k}")
                if snap["lazy_numpy"] and isinstance(v, types.ModuleType) and \
                        getattr(v, "__name__", None) == f"{name}.{k}":
                    # numpy 2: a submodule the program imported first (np.<k> loads at its first use): its entry goes
                    # too, so the next use imports it again -- with the entry and without the attribute, numpy's
                    # __getattr__ would recurse
                    sys.modules.pop(f"{name}.{k}", None)
            for k, v in saved.items():
                c = cur.get(k, _MISSING)
                if c is _MISSING or _changed(c, v):
                    cur[k] = v
                    done.append(f"{name}.{k}")
        env = snap["environ"]                                      # the environment (os.environ: putenv / unsetenv)
        for k in [k for k in os.environ if k not in env]:
            del os.environ[k]
            if k not in PROC_QUIET_ENV:
                done.append(f"environ[{k}]")
        for k, v in env.items():
            if os.environ.get(k) != v:
                os.environ[k] = v
                if k not in PROC_QUIET_ENV:
                    done.append(f"environ[{k}]")
        if snap["int_digits"] is not None and sys.get_int_max_str_digits() != snap["int_digits"]:
            sys.set_int_max_str_digits(snap["int_digits"])
            done.append("int_max_str_digits")
        for k, v in snap["hooks"].items():
            if getattr(sys, k, None) is not v:
                setattr(sys, k, v)
                done.append(f"sys.{k}")
        for k, v in snap["sys_attrs"].items():                    # sys's own small settings
            if _changed(getattr(sys, k, _MISSING), v):
                setattr(sys, k, v)
                done.append(f"sys.{k}")
        for k, v in snap["lists"].items():
            cur = getattr(sys, k)
            if cur != v or any(a is not b for a, b in zip(cur, v)):
                cur[:] = v
                done.append(f"sys.{k}")
        pic = sys.path_importer_cache
        for k, v in snap["importer_cache"].items():
            if pic.get(k, _MISSING) is not v:
                pic[k] = v
                done.append("sys.path_importer_cache")
        tr, pr = snap["trace"]
        if sys.gettrace() is not tr:
            sys.settrace(tr)
            done.append("sys.settrace")
        if sys.getprofile() is not pr:
            sys.setprofile(pr)
            done.append("sys.setprofile")
        filters, once = snap["warnings"]
        if list(warnings.filters) != filters:
            warnings.filters[:] = filters
            warnings._filters_mutated()
            done.append("warnings.filters")
        if dict(warnings.onceregistry) != once:
            warnings.onceregistry.clear()
            warnings.onceregistry.update(once)
            done.append("warnings.onceregistry")
        en, th = snap["gc"]
        if gc.isenabled() != en:
            (gc.enable if en else gc.disable)()
            done.append("gc")
        if gc.get_threshold() != th:
            gc.set_threshold(*th)
            done.append("gc.threshold")
        np = _np()
        if np is not None and "np" in snap:
            s = snap["np"]
            if np.geterr() != s["err"]:
                np.seterr(**s["err"])
                done.append("numpy.seterr")
            if np.geterrcall() is not s["errcall"]:
                np.seterrcall(s["errcall"])
                done.append("numpy.seterrcall")
            if np.getbufsize() != s["bufsize"]:
                np.setbufsize(s["bufsize"])
                done.append("numpy.setbufsize")
            if np.get_printoptions() != s["print"]:
                np.set_printoptions(**s["print"])
                done.append("numpy.printoptions")
        if "locale" in snap and "locale" in sys.modules:
            import locale
            if locale.setlocale(locale.LC_ALL) != snap["locale"]:
                locale.setlocale(locale.LC_ALL, snap["locale"])
                done.append("locale")
        if snap["rlimits"]:
            import resource
            inf = resource.RLIM_INFINITY
            for n, (soft, hard) in snap["rlimits"].items():
                r = getattr(resource, n)
                cs, ch = resource.getrlimit(r)
                if (cs, ch) == (soft, hard):
                    continue
                if ch != hard and (hard == inf or (ch != inf and ch < hard)):     # cannot be raised again
                    raise RuntimeError(f"{n}: the hard limit was lowered to {ch} (from {hard})")
                resource.setrlimit(r, (soft, ch))
                done.append(n)
        if snap["signals"]:
            import signal
            for s, h in snap["signals"].items():
                cur = signal.getsignal(s)
                if cur is h:
                    continue
                if h is None:          # a handler Python did not install (Blender's own): it cannot come back
                    raise RuntimeError(f"the handler of signal {s} was replaced")
                signal.signal(s, h)
                done.append(f"signal {s}")
            for t, v in snap["itimers"].items():
                if signal.getitimer(t) != v:
                    signal.setitimer(t, *v)
                    done.append(f"itimer {t}")
    except ResetFailed:
        raise
    except Exception as e:  # noqa: BLE001
        raise ResetFailed("process_state", e) from e
    _PROC["restored"], _PROC["last"] = len(done), done[:50]
    return done




def lift_words_for(mode, edge_profile, asked=False):
    """True when an edge-flavour worker binds the lift words (bind_lift_words): only when asked (the old tools/exec_worker.py --lift-words 1)."""
    return bool(asked)

