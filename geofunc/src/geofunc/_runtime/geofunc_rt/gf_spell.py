"""pf <-> gf root codec (spec 8.3 V0-V2).  Stdlib only: runs under Blender's Python, in the loader, in
the host's text tools.

    canon_dotted(expr)      gf.* / pf.* attribute chain -> the INTERNAL key (pf.shape.arc, pf.nodes.geo.x, gf.<word>)
    internal_key(dotted)    the same on a dotted string
    to_gf(text)             byte splice of every `pf` attribute root -> `gf` at its AST position (never ast.unparse:
                            byte length, line breaks and every (line, col) stay); raises Refused
    to_pf(text)             the inverse; only meaningful on text that ORIGINATED as pf (V1)
    rename_root_vars(text)  a program variable named like a root (`gf`) -> a fresh name (scope-free: in pf-origin
                            text every `gf` identifier is a program variable), by token splice; raises Refused
    v0_check / v1_check / v2_check   the static ladder (levels V0 / V1 / V2)
"""
from __future__ import annotations

import ast
import io
import sys
import tokenize

ROOTS = ("gf", "pf")
SPELL_GF0 = "gf0"      # to_gf output: the root swapped, everything else pf (`gf.shape.box`): an internal stage only

_GF_NS = {"gn": "pf.nodes", "x": "pf.x", "ops": "pf.ops", "v0": "pf.shape",
          # the to_gf intermediate (gf0) spelling
          "shape": "pf.shape", "nodes": "pf.nodes", "t": "pf.t"}
_GN_SPECIAL = {"fn": "pf.nodes.node_function", "t": "pf.t", "ProcNode": "pf.ProcNode", "MeshObject": "pf.MeshObject",
               "CurveObject": "pf.CurveObject", "VolumeObject": "pf.VolumeObject",
               "PointCloudObject": "pf.PointCloudObject", "Vector": "pf.Vector", "Euler": "pf.Euler",
               "Color": "pf.Color"}


class Refused(Exception):
    """The text cannot be converted safely (dynamic root access, a bare root, an unsplittable binding)."""


# ------------------------------------------------------------------------------------------------- dotted names
def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def internal_key(d):
    """'gf.gn.geo.transform' -> 'pf.nodes.geo.transform'; 'gf.box' -> 'gf.box'; 'gf.v0.rect' -> 'pf.shape.rect'."""
    if d is None:
        return None
    if not d.startswith("gf."):
        return d
    rest = d[3:]
    seg, _, tail = rest.partition(".")
    if seg == "gn" and tail:
        first, _, more = tail.partition(".")
        if first in _GN_SPECIAL:
            base = _GN_SPECIAL[first]
            return base + ("." + more if more else "")
        return "pf.nodes." + tail
    if seg == "gn":
        return "pf.nodes"
    if seg in _GF_NS and seg != "gn":
        return _GF_NS[seg] + ("." + tail if tail else "")
    if seg == "sel":
        return d
    return d          # gf.<word>: its own registry key


def canon_dotted(node):
    return internal_key(dotted(node))


# ------------------------------------------------------------------------------------------------- analysis
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def bindings_of(tree, name):
    """Every place `name` is BOUND in the program (any scope): Store / Del names, args, defs, classes, imports,
    global / nonlocal, except handlers, match captures."""
    hits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del)):
            hits.append(n)
        elif isinstance(n, ast.arg) and n.arg == name:
            hits.append(n)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            hits.append(n)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if (a.asname or a.name.split(".")[0]) == name:
                    hits.append(n)
        elif isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names:
            hits.append(n)
        elif isinstance(n, ast.ExceptHandler) and n.name == name:
            hits.append(n)
        elif hasattr(ast, "MatchAs") and isinstance(n, (ast.MatchAs, ast.MatchStar)) and getattr(n, "name", None) == name:
            hits.append(n)
    return hits


_ROOT_WORD = __import__("re").compile(r"\b[pg]f(?![A-Za-z0-9])")


def dynamic_access(tree, roots=ROOTS):
    """Reasons the root may be reached dynamically (V0 refusal): eval / exec, globals()[...] / vars() / locals()
    lookups of a root name, getattr / setattr / hasattr / __import__ with a root name, a root name in a string that
    is executed."""
    why = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            fname = f.id if isinstance(f, ast.Name) else None
            if fname in ("eval", "exec", "compile", "__import__"):
                # a constant argument that never names a root is harmless (`__import__('random')`)
                args = list(n.args) + [k.value for k in n.keywords]
                if not all(isinstance(a, ast.Constant) for a in args) or any(
                        isinstance(a.value, str) and _ROOT_WORD.search(a.value) for a in args):
                    why.append(f"{fname}()")
            if fname in ("getattr", "setattr", "hasattr", "delattr") and len(n.args) >= 2:
                a = n.args[1]
                if isinstance(a, ast.Constant) and a.value in roots:
                    why.append(f"{fname}(.., {a.value!r})")
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) \
                and n.value.func.id in ("globals", "locals", "vars"):
            s = n.slice
            if isinstance(s, ast.Constant) and s.value in roots:
                why.append(f"{n.value.func.id}()[{s.value!r}]")
    return why


def root_uses(tree, root):
    """(attribute-root Name nodes, bare uses) of `root` in Load context."""
    attr_roots = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == root:
            attr_roots.add(id(n.value))
    roots, bare = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == root and isinstance(n.ctx, ast.Load):
            (roots if id(n) in attr_roots else bare).append(n)
    return roots, bare


# ------------------------------------------------------------------------------------------------- splicing
def _lines_b(text):
    return text.encode("utf-8").splitlines(keepends=True)


def _splice(text, positions, old, new):
    """Replace `old` by `new` (same byte length) at each (lineno, col_offset) (UTF-8 byte columns)."""
    assert len(old.encode()) == len(new.encode())
    lines = _lines_b(text)
    ob, nb = old.encode(), new.encode()
    for ln, col in positions:
        b = lines[ln - 1]
        if b[col:col + len(ob)] != ob:
            raise Refused(f"splice mismatch at {ln}:{col}: {b[col:col + len(ob)]!r} != {ob!r}")
        lines[ln - 1] = b[:col] + nb + b[col + len(ob):]
    return b"".join(lines).decode("utf-8")


def _swap_root(text, old, new):
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise Refused(f"V0 parse: {e.msg} (line {e.lineno})") from None
    dyn = dynamic_access(tree)
    if dyn:
        raise Refused("V0 dynamic root access: " + ", ".join(sorted(set(dyn))))
    if bindings_of(tree, new):
        raise Refused(f"a program binding of `{new}` (run rename_root_vars first)")
    if bindings_of(tree, old):
        raise Refused(f"a program binding of `{old}` (the root is shadowed)")
    roots, bare = root_uses(tree, old)
    if bare:
        raise Refused(f"bare use of `{old}` (not an attribute root) at line {bare[0].lineno}")
    stray = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == new]
    if stray:
        raise Refused(f"`{new}` already used at line {stray[0].lineno}")
    return _splice(text, [(n.lineno, n.col_offset) for n in roots], old, new)


def to_gf(text):
    """pf attribute roots -> gf (byte splice)."""
    return _swap_root(text, "pf", "gf")


def to_pf(text):
    """gf attribute roots -> pf (byte splice).  Inverse of to_gf on text that originated as pf (V1)."""
    return _swap_root(text, "gf", "pf")


def rename_root_vars(text, name="gf"):
    """Program identifiers spelled like a root (`gf`) -> a fresh name, by token splice.  Only for pf-origin text
    (there every `gf` identifier is a program variable).  Returns (text, new_name or None)."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError) as e:
        raise Refused(f"tokenize: {e}") from None
    names = {t.string for t in toks if t.type == tokenize.NAME}
    if name not in names:
        if sys.version_info < (3, 12) and _fstring_mentions(text, name):
            raise Refused(f"`{name}` inside an f-string (python < 3.12 cannot rename it)")
        return text, None
    new = name + "_"
    k = 1
    while new in names:
        new, k = f"{name}_{k}", k + 1
    pos = []
    prev = None
    for t in toks:
        if t.type == tokenize.NAME and t.string == name and not (prev is not None and prev.type == tokenize.OP
                                                                  and prev.string == "."):
            pos.append(t.start)
        if t.type not in (tokenize.NL, tokenize.COMMENT):
            prev = t
    lines = text.splitlines(keepends=True)
    for ln, col in sorted(pos, reverse=True):          # tokenize columns are CHARACTER offsets
        s = lines[ln - 1]
        assert s[col:col + len(name)] == name, (ln, col)
        lines[ln - 1] = s[:col] + new + s[col + len(name):]
    out = "".join(lines)
    a, b = ast.parse(text), ast.parse(out)
    if _dump_renamed(a, name, new) != ast.dump(b) or any(isinstance(n, ast.Name) and n.id == name
                                                          for n in ast.walk(b)):
        raise Refused(f"rename of `{name}` did not verify")
    return out, new


def _fstring_mentions(text, name):
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except Exception:  # noqa: BLE001
        return False
    return any(t.type == tokenize.STRING and t.string.lstrip("rRbBuU").startswith(("f", "F")) and name in t.string
               for t in toks)


def _dump_renamed(tree, old, new):
    class _R(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id == old:
                n.id = new
            return n

        def visit_arg(self, n):
            if n.arg == old:
                n.arg = new
            self.generic_visit(n)
            return n

        def visit_keyword(self, n):
            if n.arg == old:
                n.arg = new
            self.generic_visit(n)
            return n

        def _named(self, n):
            if n.name == old:
                n.name = new
            self.generic_visit(n)
            return n

        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _named

        def visit_Global(self, n):
            n.names = [new if x == old else x for x in n.names]
            return n

        visit_Nonlocal = visit_Global

        def visit_alias(self, n):
            if n.asname == old:
                n.asname = new
            elif n.asname is None and n.name == old:
                n.name = new
            return n

        def visit_ExceptHandler(self, n):
            if n.name == old:
                n.name = new
            self.generic_visit(n)
            return n
    import copy
    return ast.dump(_R().visit(copy.deepcopy(tree)))


# ------------------------------------------------------------------------------------------------- the static ladder
def v0_check(text):
    """V0: parses; no dynamic root access.  Returns None or the refusal reason."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return f"parse: {e.msg}"
    dyn = dynamic_access(tree)
    return ("dynamic: " + ", ".join(sorted(set(dyn)))) if dyn else None


def v1_check(t_pf, t_gf):
    """V1: pure root swap: equal byte length and to_pf(t_gf) == t_pf."""
    if len(t_pf.encode()) != len(t_gf.encode()):
        return "byte length differs"
    try:
        back = to_pf(t_gf)
    except Refused as e:
        return f"to_pf refused: {e}"
    return None if back == t_pf else "to_pf(to_gf(t)) != t"


def v2_check(t_pf, t_gf):
    """V2: the AST including every position is equal under the gf -> pf root map."""
    a = ast.dump(ast.parse(t_pf), include_attributes=True)
    b = ast.dump(ast.parse(t_gf), include_attributes=True)
    b = b.replace("Name(id='gf'", "Name(id='pf'")
    return None if a == b else "AST differs under gf -> pf"


# ------------------------------------------------------------------------------------------------- G1 entry protocol
_LEGACY_ROOTS = {"x", "ops"}
# pf.x names a GN program may call without leaving node land (material / tag sinks the GN emitters write)
_NON_IMPERATIVE_X = {"sink"}
_OBJECT_MAKERS = {"to_mesh_object", "to_mesh_object_with_attributes", "to_objects_multi", "to_curve_object"}


def entry_mode(text):
    """G1: which pf entry line an executor puts back for a gf text with an implicit entry (spec 7.1).

    'node_function'  @pf.nodes.node_function on geometry + asset_result = to_mesh_object(geometry())   (GN / pf.shape)
    'call'           asset_result = geometry()           (imperative: the program reaches gf.x / gf.ops / bpy / bmesh)
    None             the text writes its own entry (a module-level asset_result), or has no single geometry()
    """
    tree = ast.parse(text)
    defs = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "geometry"]
    if len(defs) != 1:
        return None
    for s in tree.body:
        if s is defs[0]:
            continue
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and n.id == "asset_result":
                return None
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[id(c)] = n
        if isinstance(n, ast.Attribute) and n.attr in _OBJECT_MAKERS:
            return "call"
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "gf" \
                and n.attr in _LEGACY_ROOTS:
            up = parents.get(id(n))
            if n.attr == "x" and isinstance(up, ast.Attribute) and up.attr in _NON_IMPERATIVE_X:
                continue
            return "call"
        if isinstance(n, ast.Name) and n.id in ("bpy", "bmesh"):
            return "call"
    return "node_function"
