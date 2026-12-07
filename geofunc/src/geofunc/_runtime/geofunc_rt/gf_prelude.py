"""The `gf` binding of the executor prelude (spec 5.1, 7.1 G1, 8.1).

Every executor that runs a program text through ensure_prelude (the pf prelude builder; under gf-1
gf_ns.ensure_prelude, which the payload's worker tools/exec_worker.py calls) understands gf texts through these
lines:

    PRELUDE (every program)      from geofunc_rt import gf_prelude as _gf_prelude
                                 gf = _gf_prelude.pf_program(globals())  (the LAZY proxy; construct twins off)
    + for a gf TEXT only         gf = _gf_prelude.begin(globals(), [<edge-twin reasons>])   (before the text)
                                 _gf_prelude.entry(globals(), '<mode>')            (after it; G1 implicit entry,
                                                                                     only when the text has one)

An executor that binds `gf` ITSELF keeps full control: an executor that installs it as a builtin
(geofunc_rt/gf_exec.install), an executor that binds a builtin `gf` in its first reset (before any program), or a
tool that puts `gf` into the program's globals before the prelude runs.  For these the prelude keeps their object,
never resets the runtime, never switches the construct twins and never adds the entry (the executor does all
three).

Which `gf` counts as executor-bound (_external; history independence):
  * a `gf` in the program's globals before the PRELUDE line ran (not our LAZY);
  * the builtin geofunc_rt/gf_exec.install put there (gf_exec._STATE['builtin']);
  * the builtin present when this process prepared its FIRST program (note_executor(), called by ensure_prelude for
    every text before it runs): an executor that binds its builtin in its first reset does so before that.
  A builtin `gf` a PROGRAM sets is never honoured, and executor_reset() (a worker's per-program reset) removes
  it again -- or restores the executor's own when a program overwrote it.

A text is a gf TEXT (is_gf_text) when it READS the namespace -- a Load of the name `gf` that is not a
local of its function or comprehension (geofunc_rt/runtime._gf_local_scopes / _gf_local_at, the scope rules the gf
executor's edge-twin decision uses) -- and does not bind `gf` at module level (assignment / for / with / import /
def / class / except-as / walrus at module level, or `global gf` + a binding in a function).  `def scale(gf): ...` or
`[gf for gf in xs]` beside a top-level `gf.box(...)` is still a gf text; `gf = make()` makes it a pf text.

Module level: stdlib only.  ensure_prelude calls note_executor() and wrap(); is_gf_text /
wrap import geofunc_rt/runtime.py (stdlib + registry + values: numpy; no side effects) lazily, and only as said above
(they degrade to a stdlib rule / a regex when it cannot be imported); begin / entry / the proxy import the runtime
lazily, inside Blender.
"""
from __future__ import annotations

import ast
import os
import re
from . import _names

VERSION = "gf_prelude-2026-10-13b"
_GF_REF = re.compile(r"(?<![\w.])gf\s*\.")
# gf_exec._EDGE_NAMES (the regex fallback when the AST helper cannot be imported)
_EDGE_RX = re.compile(r"\bgf\.(?:fillet|chamfer|tag|sel)\b")
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


# ------------------------------------------------------------------------------------------- the text side (stdlib)
def is_gf_text(text: str) -> bool:
    """the text reads the gf NAMESPACE (a non-local Load of `gf`) and does not bind `gf` at module level"""
    if not text or not _GF_REF.search(text):
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    if not any(isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, ast.Load) for n in ast.walk(tree)):
        return False                      # 'gf.' only in strings / attributes: no runtime import
    parent = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parent[ch] = n
    if _binds_module_gf(tree, parent):
        return False                      # the program's own module-level gf (stdlib check: no runtime import)
    try:
        from .runtime import _gf_local_scopes
    except Exception:  # noqa: BLE001  (no numpy / registry: the conservative stdlib rule)
        return _is_gf_text_stdlib(tree)
    local = _gf_local_scopes(tree)
    reads = any(isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, ast.Load)
                and _reads_namespace(n, parent, local) for n in ast.walk(tree))
    return reads


def _reads_namespace(n, parent, local) -> bool:
    """the Load `n` of gf resolves to the module / builtin `gf`: no comprehension on the way up binds gf as a target
    (runtime._gf_local_at's comprehension rule) and no enclosing function binds it locally (runtime._gf_local_scopes;
    walked outward through closures as Python resolves a free name -- runtime._gf_local_at looks at the innermost
    function only, a deliberate over-approximation for its fail-closed edge twins); `global gf` ends the walk"""
    p = parent.get(n)
    while p is not None:
        if isinstance(p, _COMPS) and any(isinstance(t, ast.Name) and t.id == "gf"
                                         for g in p.generators for t in ast.walk(g.target)):
            return False
        if isinstance(p, _FUNCS):
            if id(p) in local:
                return False
            if _declares_global_gf(p):
                return True
        p = parent.get(p)
    return True


def _declares_global_gf(fn) -> bool:
    stack = [fn.body] if isinstance(fn, ast.Lambda) else list(fn.body)
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Global) and "gf" in n.names:
            return True
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue                      # another scope
        stack.extend(ast.iter_child_nodes(n))
    return False


def _binding_is_module(node, parent) -> bool:
    """the scope a binding of `gf` at `node` lands in is the module (Python 3 scoping: a comprehension target binds
    in the comprehension; a walrus in a comprehension binds in the enclosing function / module; a class body is its
    own scope; a function binds locally unless it declares `global gf`)"""
    child, p = node, parent.get(node)
    while p is not None:
        if isinstance(p, ast.comprehension) and child is p.target:
            return False
        if isinstance(p, _FUNCS):
            return _declares_global_gf(p)
        if isinstance(p, ast.ClassDef) and child in p.body:
            return False
        child, p = p, parent.get(p)
    return True


def _binds_module_gf(tree, parent) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, (ast.Store, ast.Del)):
            # a comprehension target: Name -> (Tuple ...) -> comprehension.target
            t, q = n, parent.get(n)
            while isinstance(q, (ast.Tuple, ast.List, ast.Starred)):
                t, q = q, parent.get(q)
            if isinstance(q, ast.comprehension) and t is q.target:
                continue
            if _binding_is_module(n, parent):
                return True
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            if any((a.asname or (a.name.split(".")[0] if isinstance(n, ast.Import) else a.name)) == "gf"
                   for a in n.names) and _binding_is_module(n, parent):
                return True
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == "gf":
            if _binding_is_module(n, parent):
                return True
        elif isinstance(n, ast.ExceptHandler) and n.name == "gf":
            if _binding_is_module(n, parent):
                return True
        elif type(n).__name__ in ("MatchAs", "MatchStar") and getattr(n, "name", None) == "gf":
            if _binding_is_module(n, parent):
                return True
    return False


def _is_gf_text_stdlib(tree) -> bool:
    """the conservative stdlib rule (any binding of gf anywhere makes the text pf): only when geofunc_rt/runtime.py
    cannot be imported, i.e. never in Blender or a Python with numpy"""
    reads = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == "gf":
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                return False
            reads = True
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) == "gf" for a in n.names):
                return False
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == "gf":
            return False
        elif isinstance(n, ast.arg) and n.arg == "gf":
            return False
        elif isinstance(n, ast.ExceptHandler) and n.name == "gf":
            return False
        elif isinstance(n, (ast.Global, ast.Nonlocal)) and "gf" in n.names:
            return False
    return reads


def edge_reasons(text: str) -> list:
    """runtime.edge_twin_reasons(text, fillet_native=True): the profile-independent superset ('gf.fillet' is kept
    here and dropped by begin() under fillet@v0)"""
    try:
        from . import runtime
        return list(runtime.edge_twin_reasons(text, fillet_native=True))
    except Exception:  # noqa: BLE001  (no numpy / registry: the executor's regex)
        return ["gf.edge?"] if _EDGE_RX.search(text or "") else []


def entry_mode(text: str):
    try:
        from .gf_spell import entry_mode as _em
        return _em(text)
    except Exception:  # noqa: BLE001
        return None


def wrap(text: str):
    """(prologue, epilogue) ensure_prelude adds around a gf text; ("", "") for any other text"""
    if not is_gf_text(text):
        return "", ""
    pro = f"gf = _gf_prelude.begin(globals(), {edge_reasons(text)!r})\n"
    mode = entry_mode(text)
    epi = "" if mode is None else f"\n_gf_prelude.entry(globals(), {mode!r})\n"
    return pro, epi


# ------------------------------------------------------------------------------------------- the run side (Blender)
_UNSET = object()
_STATE = {"ns": None, "managed": False, "exec_builtin": _UNSET}


def note_executor():
    """ensure_prelude calls this before every program text it prepares.  The first call of the process records the
    builtin `gf` an executor bound BEFORE any program ran (e.g. in its first reset); a
    builtin a program sets later is never mistaken for it."""
    if _STATE["exec_builtin"] is _UNSET:
        import builtins
        _STATE["exec_builtin"] = getattr(builtins, "gf", None)


def _executor_builtin():
    """the builtin `gf` an executor installed (else None): gf_exec.install's, or the one
    present when the process prepared its first program"""
    import sys
    gx = sys.modules.get(_names.mod("gf_exec"))
    if gx is not None and gx._STATE.get("builtin") and gx._STATE.get("ns") is not None:
        return gx._STATE["ns"]
    eb = _STATE["exec_builtin"]
    return None if eb is _UNSET else eb


def _external(g):
    """the `gf` an executor bound itself: in the program's globals before the prelude ran (not our LAZY), or an
    executor-installed builtin (_executor_builtin).  None: the prelude manages gf."""
    v = (g or {}).get("gf")
    if v is not None and v is not LAZY:
        return v
    return _executor_builtin()


def bind():
    """the process's gf namespace (installed once; an executor's own install wins)"""
    from . import gf_exec
    ns = gf_exec._STATE.get("ns")
    if ns is None:
        ns = gf_exec.install({}, os.environ.get("GF_RT_PROFILE") or None)
    _STATE["ns"] = ns
    return ns


def begin(g=None, reasons=None):
    """per gf program, before its text runs: bind() + gf_exec.begin_prelude (reset, `gf` re-bound, edge twins from
    `reasons`; None = unknown text -> twins on, fail closed); returns the namespace.  An executor-bound `gf`
    (_external) is returned untouched and the program is left to that executor."""
    ext = _external(g)
    _STATE["managed"] = ext is None
    if ext is not None:
        return ext
    ns = bind()
    from . import gf_exec
    from . import runtime
    rs = None if reasons is None else \
        [r for r in reasons if r != "gf.fillet" or runtime.version_of("fillet") != "v0"]
    return gf_exec.begin_prelude(None, rs)


def entry(namespace, mode):
    """G1: bind asset_result as the stripped pf entry line did, unless the program bound a `*_result` itself (or its
    executor manages gf: it puts the entry back itself)"""
    if not _STATE.get("managed") or any(k.endswith("_result") for k in namespace) or "geometry" not in namespace:
        return None
    from . import gf_exec
    return gf_exec.run_entry(namespace, mode)


def pf_program(g=None):
    """the PRELUDE's `gf` for every program (a gf text rebinds it with begin()): the LAZY proxy, after switching the
    runtime's construct twins OFF when an earlier gf program of this process turned them on (runtime.set_edge_program
    swaps pf.shape's union / cut / ... for attribute-adding twins; a pf program must meet the frozen functions).  A
    no-op (no import) in a process where no gf program ran.  An executor-bound `gf` is returned untouched."""
    ext = _external(g)
    if ext is not None:
        return ext
    import sys
    rt = sys.modules.get(_names.mod("runtime"))
    if rt is not None and getattr(rt.STATE, "edge_program", False):
        rt.set_edge_program(False)
        rt.STATE.edge_reasons = []
    return LAZY


def strict_names(g):
    """L1' (the strict program namespace, registry PROGRAM_NAMES): called by the last line of the strict prelude (geofunc_rt/gf_ns.PRELUDE_STRICT), after every prelude line ran: every global of the program that is not a program name, a dunder or this module's own binding (_gf_prelude) is removed, so a program sees exactly the language's names."""
    from . import registry as _R
    keep = set(_R.PROGRAM_NAMES) | {"_gf_prelude"}
    for k in [k for k in g if k not in keep and not (k.startswith("__") and k.endswith("__"))]:
        del g[k]


def executor_reset():
    """a worker's per-program reset (before the next program): a builtin
    `gf` a program set is removed -- or the executor's own restored when a program overwrote it -- and the construct
    twins are switched off (pf_program).  Returns what it did ('removed' / 'restored' / None)."""
    import builtins
    want = _executor_builtin()
    has = hasattr(builtins, "gf")
    did = None
    if want is None and has:
        del builtins.gf
        did = "removed"
    elif want is not None and (not has or builtins.gf is not want):
        builtins.gf = want
        did = "restored"
    pf_program()
    return did


class _Lazy:
    """`gf` of a pf text: builds the namespace on first use (a pf text never uses it)"""
    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(bind(), name)

    def __setattr__(self, name, value):
        raise AttributeError("gf is read-only")

    def __dir__(self):
        return dir(bind())

    def __repr__(self):
        return f"<gf (lazy: {_names.PKG}/gf_prelude.py)>"


LAZY = _Lazy()
