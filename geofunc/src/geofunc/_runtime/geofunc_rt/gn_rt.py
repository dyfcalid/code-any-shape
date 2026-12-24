"""Construction support for the generated Geometry-Nodes bindings (geofunc_rt/gn_v0).

The bindings return procfunc compute-graph nodes (ProcNode), so procfunc's operators,
`node_function` subgraphs and executor keep working.  What procfunc 0.35.1's executor
cannot do for Blender 5.0.1 nodes lives here, as hooks installed by `install()`
(never at import time):

Core: the compute-graph / executor package the hooks act on is `core()` -- the geofunc
core `geofunc_rt._core` when it is loaded in this process (geofunc_rt/runtime.select_core loads it, profile gf-1,
before anything builds a graph), else procfunc 0.35.1 (every earlier profile).

Module level imports: stdlib + the selected core (bpy inside functions); runs under Blender's bundled Python.
"""
from __future__ import annotations

import collections
import importlib
import itertools
import re
import sys
from . import _names

CORE_PKG = _names.CORE     # the geofunc core: copied + trimmed procfunc 0.35.1, BSD-3


def core_name() -> str:
    """the core package of this process: the geofunc core when it is loaded (runtime.select_core), else procfunc"""
    return CORE_PKG


def core(sub: str = ""):
    """`import <core>[.<sub>]` -> that module (sub = a procfunc-relative module path, e.g. 'nodes.types')"""
    return importlib.import_module(core_name() + ("." + sub if sub else ""))


def core_from(sub: str, name: str):
    """`from <core>[.<sub>] import <name>`: the attribute, else the submodule (Python's from-import order)"""
    m = core(sub)
    try:
        return getattr(m, name)
    except AttributeError:
        return core((sub + "." if sub else "") + name)


cg = core("compute_graph")
nt = core("nodes.types")

MENU_PREFIX = "__gf_menu__:"
ZONE_LINK_KEY = "__gf_zone_in__"
ITEMS_ATTR = "__gf_items__"
HANDLE_ATTR = "_gf_handle_type"

# static tables, filled by the generated modules at import (geofunc_rt/gn_v0/_tables.py)
MENUS: dict = {}          # node_type -> socket name -> {normalized alias: 5.0 item}       (extended mode only)
MENU_ITEMS: dict = {}     # node_type -> socket name -> [5.0 items] (registry defaults; Menu Switch is dynamic)
GF_MENU_BINDINGS: set = set()   # binding ids whose documented menu spelling is UPPER_SNAKE (new / full bindings)
BROADCAST: dict = {}      # node_type -> input key -> component count (3 or 4) of a fixed VECTOR / RGBA / ROTATION socket
SPECIAL_NODES: set = set()  # node types whose bindings route menu values / items / handles through the hooks
NODE_TYPES: set = set()     # every node type a binding can build (the construction hook is chained for each)
ATTR_ROUTES: dict = {}      # node_type -> attr key -> ["menu" | "socket", socket name]   (raw_node)
NODE_PROPS: dict = {}       # node_type -> writable RNA properties                         (raw_node)
SPECIAL_ATTRS: dict = {}    # node_type -> attrs procfunc's special cases consume          (raw_node)

STATS: collections.Counter = collections.Counter()
FALLBACKS: collections.Counter = collections.Counter()   # pf.nodes names served by procfunc (not generated)
_ZONE_IDS = itertools.count(1)
_ZONE_OUT: dict = {}
_INSTALLED = {"done": False}
MENU_MODES = ("strict", "extended")
PROFILE = {"menu": "strict"}


def _norm(s) -> str:
    t = "".join(c for c in str(s).lower() if c.isalnum())
    for long, short in (("minimum", "min"), ("maximum", "max")):
        t = t.replace(long, short)
    return t


def upper_snake(name: str) -> str:
    """The gf spelling of a 5.0 menu item: 'Keep Corners, Junctions' -> 'KEEP_CORNERS_JUNCTIONS'."""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_").upper()


def pf_candidates(v) -> list:
    """'s `_menu_candidates`, in its order and de-duplicated the way `_set_menu_socket` iterates them."""
    v = str(v)
    words = v.replace("_", " ").split()
    return list(dict.fromkeys([v, v.title(), v.capitalize(), " ".join(w.capitalize() for w in words),
                               "-".join(w.capitalize() for w in words), v.lower()]))


def set_menu_mode(mode: str) -> str:
    """'strict' (default, -identical) or 'extended' (normalised spellings + 4.2 ids"""
    if mode not in MENU_MODES:
        raise ValueError(f"gf.gn menu mode {mode!r}: one of {MENU_MODES}")
    PROFILE["menu"] = mode
    return mode


# ---------------------------------------------------------------------------------------------------------------
# node construction (call time)
# ---------------------------------------------------------------------------------------------------------------

# nodes of the bindings (generated from Blender 5.0.1) that Blender 5.2 removed or changed so that a binding cannot
# build them with 5.0.1's meaning: refused by name on Blender 5.2 (geofunc 1.1.0's opt-in runtime, profile gf-1-bpy52)
REMOVED_52 = {"GeometryNodeList": "Blender 5.2 removed the List node",
              "GeometryNodeListGetItem": "Blender 5.2 replaced its data_type by socket_type / structure_type"}
_LATER = {}


def _later_blender() -> bool:
    """Blender 5.2 or later (the bpy module of the opt-in runtime); False on Blender 5.0.1"""
    if "v" not in _LATER:
        import bpy
        _LATER["v"] = tuple(bpy.app.version[:2]) >= (5, 2)
    return _LATER["v"]


def node(node_type: str, inputs: dict, attrs: dict, _b: str | None = None, drop_none: bool = False) -> nt.ProcNode:
    """procfunc's `ProcNode.from_nodetype` plus the binding id in the node's metadata (`gf`).  `drop_none` (new
    bindings): an input left at None is not mentioned at all, so the socket keeps Blender's default / implicit
    field."""
    if node_type in REMOVED_52 and _later_blender():
        raise NotImplementedError(
            f"gf.gn{'.' + _b if _b else ''}: the node {node_type} is not available on Blender 5.2.6 (profile "
            f"gf-1-bpy52): {REMOVED_52[node_type]}; it runs on the default runtime, Blender 5.0.1 (profile gf-1)")
    if drop_none:
        inputs = {k: v for k, v in inputs.items() if v is not None}
        attrs = {k: v for k, v in attrs.items() if v is not None}
    pn = nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=attrs)
    if _b:
        pn.item().metadata["gf"] = _b
    STATS["nodes"] += 1
    return pn


def raw_node(node_type: str, inputs=None, attrs=None, _b: str = "node") -> nt.ProcNode:
    """`gf.gn.node`: pf.x.node's call shape, v0 translation from the static tables."""
    inputs, attrs = dict(inputs or {}), dict(attrs or {})
    routes = ATTR_ROUTES.get(node_type) or {}
    props = set(NODE_PROPS.get(node_type) or ()) | set(SPECIAL_ATTRS.get(node_type) or ())
    for k in list(attrs):
        if k in props or k in ("data_type", "input_type") or k == ITEMS_ATTR or node_type not in NODE_PROPS:
            continue
        r = routes.get(k)
        v = attrs.pop(k)
        if r is None:
            STATS["raw_dropped_attr"] += 1
        elif r[0] == "menu":
            inputs[MENU_PREFIX + r[1]] = v
        else:
            inputs[r[1]] = v
    return node(node_type, inputs, attrs, _b=_b)


def menu_item(node_type: str, socket: str, value, binding: str | None = None, mode: str | None = None,
              items=None):
    """The 5.0 menu item a value is written as, or None (the write raises).  Static form of what `_set_menu` does
    on a live socket (`items`: the socket's items; default the registry's, `MENU_ITEMS`)."""
    mode = mode or PROFILE["menu"]
    items = list(items if items is not None else ((MENU_ITEMS.get(node_type) or {}).get(socket) or ()))
    if mode == "extended":
        hit = ((MENUS.get(node_type) or {}).get(socket) or {}).get(_norm(value))
        if hit is not None:
            return hit
        return str(value) if str(value) in items else None
    for c in pf_candidates(value):
        if c in items:
            return c
    if binding in GF_MENU_BINDINGS:
        for it in items:
            if upper_snake(it) == str(value):
                return it
    return None


def _set_menu(sock, node_type: str, socket: str, value, binding: str | None):
    """Write `value` to a live 5.0 menu socket under the active mode (see `menu_item`)."""
    v = str(value)
    if PROFILE["menu"] == "extended":
        hit = ((MENUS.get(node_type) or {}).get(socket) or {}).get(_norm(v))
        sock.default_value = hit if hit is not None else v     # raises (TypeError) on an unknown item
        STATS["menu_extended_respelled" if hit is not None and hit != v else "menu_set"] += 1
        return
    for c in pf_candidates(v):
        try:
            sock.default_value = c
        except Exception:
            continue
        STATS["menu_set" if c == v else "menu_respelled"] += 1
        return
    if binding in GF_MENU_BINDINGS:
        for it in (MENU_ITEMS.get(node_type) or {}).get(socket) or ():
            if upper_snake(it) == v:
                sock.default_value = it
                STATS["menu_gf_alias"] += 1
                return
    STATS["menu_rejected"] += 1
    raise ValueError(f"gf.gn ({PROFILE['menu']} menus): {node_type} menu {socket!r} has no item "
                    f"for {v!r} (tried {pf_candidates(v)}); items "
                    f"{list((MENU_ITEMS.get(node_type) or {}).get(socket) or ())}")


class Result:
    """Named outputs of a zone / dynamic-item binding: attribute access (`r.geometry`), item access by name or
    position, iteration in item order, `._asdict()`.  Static multi-output nodes get NamedTuple classes instead."""

    __slots__ = ("_n", "_v")

    def __init__(self, names, values):
        object.__setattr__(self, "_n", list(names))
        object.__setattr__(self, "_v", list(values))

    def __getattr__(self, k):
        n = object.__getattribute__(self, "_n")
        if k in n:
            return object.__getattribute__(self, "_v")[n.index(k)]
        raise AttributeError(k)

    def __getitem__(self, k):
        if isinstance(k, str):
            return self._v[self._n.index(k)]
        return self._v[k]

    def __iter__(self):
        return iter(self._v)

    def __len__(self):
        return len(self._v)

    def _asdict(self):
        return dict(zip(self._n, self._v))

    def __repr__(self):
        return f"Result({', '.join(self._n)})"


def result(names, values) -> Result:
    return Result(names, values)


# ---------------------------------------------------------------------------------------------------------------
# construction hooks (inside Blender)
# ---------------------------------------------------------------------------------------------------------------

_SOCKET_TO_ITEM = {"VALUE": "FLOAT", "INT": "INT", "BOOLEAN": "BOOLEAN", "VECTOR": "VECTOR", "RGBA": "RGBA",
                   "ROTATION": "ROTATION", "MATRIX": "MATRIX", "STRING": "STRING", "GEOMETRY": "GEOMETRY",
                   "OBJECT": "OBJECT", "COLLECTION": "COLLECTION", "MATERIAL": "MATERIAL", "IMAGE": "IMAGE",
                   "MENU": "MENU", "BUNDLE": "BUNDLE", "CLOSURE": "CLOSURE", "TEXTURE": "TEXTURE",
                   "SHADER": "SHADER"}


def infer_item_type(v, default: str = "FLOAT") -> str:
    """The item socket type for a value bound to a dynamic item (bpy socket, Python constant)."""
    import bpy
    if isinstance(v, bpy.types.NodeSocket):
        return _SOCKET_TO_ITEM.get(v.type, default)
    if isinstance(v, bool):
        return "BOOLEAN"
    if isinstance(v, int):
        return "INT"
    if isinstance(v, float):
        return "FLOAT"
    if isinstance(v, str):
        return "STRING"
    try:
        n = len(v)
    except TypeError:
        return default
    if n == 4 and all(isinstance(r, (list, tuple)) or hasattr(r, "__len__") for r in v):
        return "MATRIX"
    return {3: "VECTOR", 4: "RGBA"}.get(n, default)


def _input_socket(bl_node, name: str, index: int = 0):
    """The `index`-th input whose display name (or identifier) is `name` -- enabled sockets first."""
    hits = [s for s in bl_node.inputs if s.name == name and s.identifier != "__extend__"]
    if not hits:
        hits = [s for s in bl_node.inputs if s.identifier == name]
    if not hits:
        hits = [s for s in bl_node.inputs if _norm(s.name) == _norm(name)]
    en = [s for s in hits if s.enabled] or hits
    if index >= len(en):
        raise ValueError(f"{bl_node.bl_idname} has no input {name!r} #{index}: "
                         f"{[s.name for s in bl_node.inputs]}")
    return en[index]


def _assign(tree, sock, v):
    """Link a bpy socket or assign a constant (procfunc's connect_single_input, which also handles colours,
    vectors, matrices and datablocks)."""
    cs = core("nodes.execute.construct_standard")
    cs.connect_single_input(tree, sock, v)


def _apply_menus(node_tree, bl_node, kwargs, inputs):
    import bpy
    for k in [k for k in list(kwargs) if isinstance(k, str) and k.startswith(MENU_PREFIX)]:
        sock_name = k[len(MENU_PREFIX):]
        v = inputs.pop(k, None)
        kwargs.pop(k, None)
        if v is None:
            continue
        sock = _input_socket(bl_node, sock_name)
        if isinstance(v, bpy.types.NodeSocket):
            node_tree.links.new(v, sock)
            STATS["menu_linked"] += 1
            continue
        _set_menu(sock, bl_node.bl_idname, sock_name, v, _STACK[-1] if _STACK else None)


def _apply_items(bl_node, attrs, inputs):
    spec = attrs.pop(ITEMS_ATTR, None)
    if not spec:
        return
    cleared = set()
    for coll_name, socket_type, name in spec:
        coll = getattr(bl_node, coll_name)
        if coll_name not in cleared:
            coll.clear()
            cleared.add(coll_name)
        if coll_name == "enum_items":
            coll.new(name)
        elif coll_name == "index_switch_items":
            coll.new()
        else:
            st = socket_type or infer_item_type(inputs.get(name))
            coll.new(st, name)
        STATS["items"] += 1


def _apply_handles_after(bl_node, handle):
    if handle is None or handle == "AUTO":
        return
    pts = bl_node.mapping.curves[0].points
    if isinstance(handle, (list, tuple)):
        for pt, h in zip(pts, handle):
            pt.handle_type = h
    else:
        for pt in pts:
            pt.handle_type = handle
    bl_node.mapping.update()
    STATS["handles"] += 1


_STACK: list = []          # binding id of the node under construction (None: built by procfunc's own bindings)
REMOVED_SOCKETS = {("GeometryNodeTriangulate", "minvertices")}
_VECTORISH = {"VECTOR": 3, "ROTATION": 3, "RGBA": 4}
_SCALAR = {"VALUE", "INT", "BOOLEAN"}


def _pf_name_match(sock_name: str, key: str) -> bool:
    k = str(key).lower()
    return sock_name.lower() in (k, k.replace("_", " "))


def _nth_enabled(sockets, name: str, index: int):
    """procfunc get_nth_socket's rule (enabled sockets, display name), returning None instead of raising."""
    count = 0
    for sk in sockets:
        if sk.enabled and _pf_name_match(sk.name, name):
            if count == index:
                return sk
            count += 1
    return None


def _narrowable(v) -> bool:
    """.assign_shim's sequence test (`hasattr(v, "__len__") and len(v) > 0`): tuples, lists, numpy arrays, mathutils vectors ..."""
    if isinstance(v, (str, bytes, dict)) or not hasattr(v, "__len__"):
        return False
    try:
        import bpy
        if isinstance(v, (bpy.types.NodeSocket, bpy.types.ID)):
            return False
    except ImportError:  # pragma: no cover - outside Blender
        pass
    try:
        return len(v) > 0
    except TypeError:          # 0-d numpy array: has __len__, len() raises
        return False


def _wrap_connect(prev):
    """`connect_single_input` for gf-built nodes: a Python scalar bound to a VECTOR / ROTATION / RGBA socket is broadcast ((v,)*3 / (v,)*4 -- what 's assign retry ends up writing)"""
    if getattr(prev, "_gf_wrap", False):
        return prev

    def connect(node_tree, to_socket, input_val):
        if isinstance(input_val, (int, float)) and not isinstance(input_val, bool):
            n = _VECTORISH.get(getattr(to_socket, "type", ""))
            if n and "_gf" in to_socket.node:
                input_val = (float(input_val),) * n
                STATS["broadcast"] += 1
        elif getattr(to_socket, "type", "") in _SCALAR and "_gf" in to_socket.node and _narrowable(input_val):
            input_val = input_val[0]
            STATS["narrow"] += 1
        return prev(node_tree, to_socket, input_val)

    connect._gf_wrap = True
    return connect


def _wrap_primary_output(prev):
    """A gf-built node with several enabled outputs used where one value is expected (gf.gn.node on Extrude Mesh, ...): its FIRST enabled output -- the v0 profile's rule ('s primary-output fallback), owned here for gf nodes"""
    if getattr(prev, "_gf_wrap", False):
        return prev

    def primary(node_spec, bpy_node):
        try:
            owned = "_gf" in bpy_node
        except Exception:  # noqa: BLE001
            owned = False
        if not owned:
            return prev(node_spec, bpy_node)
        enabled = [x for x in bpy_node.outputs if x.enabled and x.identifier != "__extend__" and x.name != ""]
        if not enabled:
            return prev(node_spec, bpy_node)
        if len(enabled) > 1:
            STATS["primary_output"] += 1
        return enabled[0]

    primary._gf_wrap = True
    return primary


def _gf_owned(sockets) -> bool:
    try:
        return len(sockets) > 0 and "_gf" in sockets[0].node
    except Exception:  # noqa: BLE001
        return False


def _wrap_nth_socket(prev):
    """Socket lookup for gf-built nodes (named outputs, and inputs procfunc binds itself): display name, then identifier (5.0 drift), then a disabled socket of that name -- the v0 profile's rule, owned here instead of in ."""
    if getattr(prev, "_gf_wrap", False):
        return prev

    def nth(sockets, socket_name, index, debug_node_name=""):
        sk = _nth_enabled(sockets, socket_name, index)     # procfunc's own first rule: same answer for every node
        if sk is not None:
            return sk
        if not _gf_owned(sockets):
            return prev(sockets, socket_name, index, debug_node_name)
        want = _norm(socket_name)
        hits = [x for x in sockets if x.enabled and _norm(getattr(x, "identifier", "")) == want]
        if index < len(hits):
            STATS["socket_by_identifier"] += 1
            return hits[index]
        dis = [x for x in sockets if not x.enabled and (_norm(x.name) == want or
                                                       _norm(getattr(x, "identifier", "")) == want)]
        if dis:
            STATS["disabled_socket"] += 1
            return dis[0]
        raise ValueError(f"gf: node {debug_node_name} has no socket matching {socket_name!r} #{index}; "
                         f"enabled {[x.name for x in sockets if x.enabled]}")

    nth._gf_wrap = True
    return nth


def _chain_special_case(node_type: str):
    sc = core("nodes.execute.construct_special_cases")
    prev = sc.NODE_SPECIAL_CASES.get(node_type)
    if getattr(prev, "_gf_chain", False):
        return

    def special(node_tree=None, bl_node=None, attrs=None, kwargs=None, inputs=None, **kw):
        gf = _STACK[-1] if _STACK else None
        if gf is None:                                  # built by procfunc's own bindings: untouched
            if prev is not None:
                prev(node_tree=node_tree, bl_node=bl_node, attrs=attrs, kwargs=kwargs, inputs=inputs, **kw)
            return
        attrs = attrs if attrs is not None else {}
        kwargs = kwargs if kwargs is not None else {}
        inputs = inputs if inputs is not None else {}
        try:
            bl_node["_gf"] = str(gf)       # ID property: marks the node's sockets as gf-owned (see _nth_socket)
        except Exception:  # noqa: BLE001
            pass
        _apply_items(bl_node, attrs, inputs)
        _apply_menus(node_tree, bl_node, kwargs, inputs)
        handle = attrs.pop(HANDLE_ATTR, None)
        if prev is not None:
            prev(node_tree=node_tree, bl_node=bl_node, attrs=attrs, kwargs=kwargs, inputs=inputs, **kw)
        _apply_handles_after(bl_node, handle)
        STATS["gf_constructed"] += 1

    special._gf_chain = True
    special._gf_prev = prev
    sc.NODE_SPECIAL_CASES[node_type] = special


# --- zones ------------------------------------------------------------------------------------------------------

ZONES = {
    # kind: (input node, output node, item collection on the output node)
    "repeat": ("GeometryNodeRepeatInput", "GeometryNodeRepeatOutput", "repeat_items"),
    "simulation": ("GeometryNodeSimulationInput", "GeometryNodeSimulationOutput", "state_items"),
    "foreach": ("GeometryNodeForeachGeometryElementInput", "GeometryNodeForeachGeometryElementOutput", None),
    "closure": ("NodeClosureInput", "NodeClosureOutput", None),
}


# the zone input's fixed output the zone output depends on (procfunc constructs inputs before their consumer, so
# the zone input -- which creates the pair -- is always built first); closure inputs have none
ZONE_FIXED_OUT = {"repeat": "Iteration", "simulation": "Delta Time", "foreach": "Index", "closure": None}


def _zone_key(tree, zid):
    return (tree.as_pointer(), zid)


def _connect_named(tree, bl_node, input_results, skip=()):
    for k, v in input_results.items():
        if k in skip or v is None:
            continue
        name, idx = (k if isinstance(k, tuple) else (k, 0))
        sock = _input_socket(bl_node, name, idx)
        _assign(tree, sock, v)


def _add_items(bl_node, groups, values):
    """groups: [(collection attr, [(name, socket type or None, value key)])]; a None type is inferred from
    `values[value key]` (the bpy socket or constant bound to the item)."""
    for coll_attr, items in groups:
        coll = getattr(bl_node, coll_attr)
        for name, st, vkey in items:
            st = st or infer_item_type(values.get(vkey if vkey is not None else name))
            coll.new(st, name)
            STATS["items"] += 1


def _construct_zone(node: cg.ProceduralNode, tree, input_results):
    spec = node.metadata["gf_zone"]
    kind, role, zid = spec["kind"], spec["role"], spec["id"]
    in_type, out_type, _ = ZONES[kind]
    if role == "input":
        zin = tree.nodes.new(in_type)
        zout = tree.nodes.new(out_type)
        zin.pair_with_output(zout)
        for attr, v in (spec.get("out_attrs") or {}).items():
            setattr(zout, attr, v)
        for coll_attr in spec.get("clear") or ():
            getattr(zout, coll_attr).clear()
        _add_items(zout, spec.get("items") or (), input_results)
        _ZONE_OUT[_zone_key(tree, zid)] = zout
        _connect_named(tree, zin, input_results)
        STATS[f"zone_{kind}"] += 1
        return zin
    zout = _ZONE_OUT.pop(_zone_key(tree, zid), None)
    if zout is None:
        # a body that never reads the zone input (closure: its input node has no inputs, so nothing orders it
        # first): the output builds the pair
        if ZONE_FIXED_OUT.get(kind) is not None:
            raise ValueError(f"gf zone {kind} #{zid}: the output was constructed before its input")
        zin = tree.nodes.new(in_type)
        zout = tree.nodes.new(out_type)
        zin.pair_with_output(zout)
        for coll_attr in spec.get("in_clear") or ():
            getattr(zout, coll_attr).clear()
        _add_items(zout, spec.get("in_items") or (), input_results)
    _add_items(zout, spec.get("items") or (), input_results)
    _connect_named(tree, zout, input_results, skip=(ZONE_LINK_KEY,))
    return zout


def install(menu: str | None = None) -> dict:
    """Install the construction hooks (idempotent).  Only what the generated bindings mark is touched: a node
    built by procfunc's own bindings never carries a gf menu key, items attr, handle attr or zone spec, so its
    construction is unchanged.  `menu`: the menu mode ('strict' default; see `set_menu_mode`)."""
    if menu is not None:
        set_menu_mode(menu)
    if _INSTALLED["done"]:
        return dict(STATS)
    cs = core("nodes.execute.construct_standard")
    for t in sorted(set(SPECIAL_NODES) | set(NODE_TYPES)):
        _chain_special_case(t)
    orig = cs._construct_procnode_standard

    def construct(node, bl_node_tree, input_results):
        md = getattr(node, "metadata", None) or {}
        if "gf_zone" in md:
            return _construct_zone(node, bl_node_tree, input_results)
        _STACK.append(md.get("gf"))
        try:
            return orig(node, bl_node_tree, input_results)
        finally:
            _STACK.pop()

    construct._gf_wrap = True
    cs._construct_procnode_standard = construct
    cn = core("nodes.execute.construct_nodes")
    eu = core("nodes.execute.util")
    for m in (eu, cn, cs):
        if hasattr(m, "get_nth_socket"):
            m.get_nth_socket = _wrap_nth_socket(m.get_nth_socket)
    cs.connect_single_input = _wrap_connect(cs.connect_single_input)
    cs._get_primary_output_socket = _wrap_primary_output(cs._get_primary_output_socket)
    if hasattr(cn, "_get_primary_output_socket"):
        cn._get_primary_output_socket = _wrap_primary_output(cn._get_primary_output_socket)
    _INSTALLED["done"] = True
    return dict(STATS)


def zone_nodes(kind: str, in_inputs: dict, in_items: list, out_attrs: dict | None, _b: str,
               clear=()) -> tuple:
    """The zone-input ProcNode and the zone id; the caller builds the body and then calls `zone_close`.
    `in_items` are created when the input is constructed (they shape the input node's outputs), `clear` names the
    output node's item collections to empty first (their Blender default items)."""
    zid = next(_ZONE_IDS)
    in_type, _, _ = ZONES[kind]
    zin = nt.ProcNode.from_nodetype(node_type=in_type, inputs=in_inputs, attrs={})
    zin.item().metadata["gf_zone"] = {"kind": kind, "role": "input", "id": zid, "items": list(in_items),
                                      "out_attrs": dict(out_attrs or {}), "clear": list(clear)}
    zin.item().metadata["gf"] = _b
    STATS["zones"] += 1
    return zin, zid


def zone_close(kind: str, zid: int, zin: nt.ProcNode, out_inputs: dict, _b: str, out_items=()) -> nt.ProcNode:
    """The zone-output ProcNode; `out_items` (types inferred from `out_inputs`) are created on the output node
    when it is constructed (for-each main / generation items)."""
    _, out_type, _ = ZONES[kind]
    link = ZONE_FIXED_OUT.get(kind)
    ins = dict(out_inputs)
    if link is not None:
        ins[ZONE_LINK_KEY] = zin._output_socket(link)
    zout = nt.ProcNode.from_nodetype(node_type=out_type, inputs=ins, attrs={})
    zspec = zin.item().metadata["gf_zone"]
    zout.item().metadata["gf_zone"] = {"kind": kind, "role": "output", "id": zid, "items": list(out_items),
                                       "in_items": zspec.get("items"), "in_clear": zspec.get("clear")}
    zout.item().metadata["gf"] = _b
    return zout


def resolve_dt(options: list, deps: list, default: str, values: list):
    """`data_type=None` on a new binding: procfunc's run-time inference from the dependent inputs when any is
    given, else the node's Blender default."""
    RuntimeResolveDataType = core_from("nodes.util.bindings_util", "RuntimeResolveDataType")
    NodeDataType = core_from("nodes.util.bpy_node_info", "NodeDataType")
    if any(v is not None for v in values):
        return RuntimeResolveDataType([NodeDataType[o] for o in options], list(deps))
    return default


def stats() -> dict:
    return {"stats": dict(STATS), "fallbacks": dict(FALLBACKS), "menu_mode": PROFILE["menu"]}


__all__ = ["node", "menu_item", "result", "Result", "install", "stats", "zone_nodes", "zone_close", "resolve_dt",
           "infer_item_type", "set_menu_mode", "pf_candidates", "upper_snake", "MENU_PREFIX", "ITEMS_ATTR",
           "HANDLE_ATTR", "PROFILE"]
