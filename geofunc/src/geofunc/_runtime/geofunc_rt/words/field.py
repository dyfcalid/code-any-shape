"""GeoFunc native words: fields, noise, legacy textures, displacement, twist and the primitives grid / icosphere
(spec 5.4, 5.7, 5.10, 8.1, 8.4).
Every word is NATIVE from birth (op version v1, spec 8.3); the registry signature
(geofunc_rt/registry.py WORDS[w].signature) is authoritative.

tag= (spec 5 opening, registry TAG_FEATURE): grid / icosphere take it like every primitive.  The runtime front end
pops tag= and applies edge_ops.tag; a direct call with tag= does the same here.  In an edge program (runtime
STATE.edge_program) the two primitives are labelled the way edge_ops' construct twins label box / sphere: grid =
roles by local normal (+Z / -Z), every face known flat (gf_crv -1), ungrouped (box's rule); icosphere = one smooth
group per part, every face on a sphere (gf_crv 2: sphere's rule).

Error semantics (spec 8.4): an illegal dimension (r <= 0, a size <= 0, a vertex / subdivision count below the word's
floor or above Blender's hard maximum, a non-integer count, a non-finite number, an unknown menu value, a legacy texture
setting outside its RNA range -- Blender would clamp it, i.e. approximate) raises; no word here takes a selector, so
there is no empty selection.  Menu values are STRICT: lower-case spellings as in the signatures ('normal',
'local', 'fbm', 'plastic' ...), axis upper-case ('X' / 'Y' / 'Z', as bend / taper).

Module level: stdlib + numpy only; bpy / bmesh / mathutils / procfunc / the pf and gf runtime
modules are imported lazily, so a conda interpreter can import this module for the static tests (signatures, Tex
validation, NODE_INPUTS).
Exports: IMPLEMENTATIONS {word: {'v1': fn}} (tex: the gf.tex namespace object),
NODE_INPUTS {word: {node / modifier / texture: {input: value or rule}}}, SEMANTICS {word: text}, TEX_KINDS (the
per-kind signatures and RNA maps, for the registry), VERSION.
"""
from __future__ import annotations

import inspect
import math
import numbers
import types as _types

import numpy as np

VERSION = "gf_field-2026-10-21"     # gf.noise(seed=k) in OBJECT units (Vector = position x scale,
#                                     node Scale 1, W = k unscaled: canon1-exact); input_normal_50
WORDS = ("deform", "noise", "tex", "displace", "twist", "grid", "icosphere")

# construction metadata a deforming word drops (edge_ops ATTR crv / cax / cax2 / group / group_max / tangent)
META_ATTRS = ("gf_crv", "gf_cax", "gf_cax2", "gf_sg", "gf_sga", "gf_sgt")
CANON_ISLAND_ORDER = True        # spec 8.1 (v1 islands canonicalise their exit order); False only in the raw A/B test
GRID_MIN_VERTS = 2               # a grid needs 2 x 2 vertices for a face
GRID_MAX_VERTS = 1000000         # per axis (sanity; Blender has no hard maximum)
ICO_MIN_SUB, ICO_MAX_SUB = 1, 10     # GeometryNodeMeshIcoSphere Subdivisions hard range (Blender 5.0.1)


# ================================================================================================ small helpers
def _real(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _socket(v):
    """a procfunc socket / node (a GN field or value): passed through to the node graph unchecked"""
    return any(c.__name__ == "ProcNode" for c in type(v).__mro__)


def _finite(word, name, v, *, socket_ok=False):
    if socket_ok and _socket(v):
        return v
    if not _real(v):
        raise TypeError(f"gf.{word}: {name} takes a number, got {type(v).__name__}")
    if not math.isfinite(float(v)):
        raise ValueError(f"gf.{word}: {name} = {v!r} is not finite")
    return float(v)


def _count(word, name, v, lo, hi=None):
    """an integer count in [lo, hi] (spec 8.4: a non-integer count / one below the floor raises)"""
    if not _int(v):
        raise TypeError(f"gf.{word}: {name} takes an integer, got {v!r}")
    v = int(v)
    if v < lo or (hi is not None and v > hi):
        raise ValueError(f"gf.{word}: {name} = {v} outside [{lo}, {'inf' if hi is None else hi}]")
    return v


def _vec3(word, name, v):
    try:
        t = tuple(v)
    except TypeError:
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}") from None
    if len(t) != 3:
        raise ValueError(f"gf.{word}: {name} takes 3 numbers, got {len(t)}")
    return tuple(_finite(word, name, c) for c in t)


def _vec3_gn(word, name, v):
    """a GN route's placement: a GN socket, 3 numbers, or 3 entries with GN sockets among them (-> an explicit
    Combine XYZ: procfunc takes a whole-vector socket, not a tuple holding one)"""
    if _socket(v):
        return v
    try:
        if isinstance(v, (str, bytes)):
            raise TypeError
        t = tuple(v)
    except TypeError:
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}") from None
    if len(t) != 3:
        raise ValueError(f"gf.{word}: {name} takes 3 numbers, got {len(t)}")
    t = tuple(_finite(word, name, c, socket_ok=True) for c in t)
    return _combine(*t) if any(_socket(c) for c in t) else t


def _menu(word, name, v, allowed):
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"gf.{word}: {name}={v!r}; one of {sorted(allowed)}")
    return v


def _zero(t):
    return not _socket(t) and all(_real(c) and c == 0 for c in t)


def _rt():
    try:
        from .. import runtime
        return runtime
    except Exception:  # noqa: BLE001
        return None


def _event(op, kind, detail=None):
    rt = _rt()
    if rt is not None:
        try:
            rt.STATE.recorder.event(op, kind, detail)
        except Exception:  # noqa: BLE001
            pass


def _edge_program():
    rt = _rt()
    return bool(rt is not None and getattr(rt.STATE, "edge_program", False))


def _node(node_type, inputs, attrs=None):
    from .._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=dict(attrs or {}))


def _position():
    return _node("GeometryNodeInputPosition", {})


NORMAL50_TREE = "gf_input_normal_5_0"
NORMAL50_SOCKET = "Normal"
_N50 = {}


def _normal50_ok(ng):
    """`ng` is exactly the 5.0-normal group: Input Normal (legacy off) -> Group Output, one vector output, no input"""
    try:
        items = [i for i in ng.interface.items_tree if getattr(i, "item_type", "SOCKET") == "SOCKET"]
        nodes = sorted(n.bl_idname for n in ng.nodes)
        nrm = [n for n in ng.nodes if n.bl_idname == "GeometryNodeInputNormal"]
        return (ng.bl_idname == "GeometryNodeTree" and nodes == ["GeometryNodeInputNormal", "NodeGroupOutput"]
                and len(items) == 1 and items[0].in_out == "OUTPUT" and items[0].name == NORMAL50_SOCKET
                and items[0].socket_type == "NodeSocketVector" and len(nrm) == 1
                and nrm[0].legacy_corner_normals is False and len(ng.links) == 1
                and ng.links[0].from_socket == nrm[0].outputs["Normal"])
    except Exception:  # noqa: BLE001
        return False


def normal50_tree():
    """the bpy node group of gf.gn.geo.input_normal(legacy_corner_normals=False) (found by name and checked, else
    built): Input Normal with legacy_corner_normals = False -> Group Output 'Normal' (NodeSocketVector)"""
    import bpy
    ng = bpy.data.node_groups.get(NORMAL50_TREE)
    if ng is not None and _normal50_ok(ng):
        return ng
    ng = bpy.data.node_groups.new(NORMAL50_TREE, "GeometryNodeTree")
    ng.interface.new_socket(name=NORMAL50_SOCKET, in_out="OUTPUT", socket_type="NodeSocketVector")
    nrm = ng.nodes.new("GeometryNodeInputNormal")
    nrm.legacy_corner_normals = False
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(nrm.outputs["Normal"], out.inputs[NORMAL50_SOCKET])
    if not _normal50_ok(ng):
        raise RuntimeError("gf.gn.geo.input_normal(legacy_corner_normals=False): the 5.0-normal group did not build "
                           "as pinned (Blender changed the Input Normal node)")
    return ng


def _normal50_asset():
    if "asset" not in _N50:
        from .._core import types as pt

        class Normal50Tree(pt.BlenderAsset):
            """the 5.0-normal node group, resolved when procfunc constructs the Group node (construct_standard
            _set_node_attribute calls .item() on a BlenderAsset attr): no datablock exists before a graph needs it"""

            def __init__(self):            # no bpy item yet (BlenderAsset.__init__ would need one)
                pass

            def item(self):
                return normal50_tree()

            def __repr__(self):
                return f"<gf node group {NORMAL50_TREE}: Input Normal, legacy_corner_normals False>"

        _N50["asset"] = Normal50Tree()
    return _N50["asset"]


def input_normal_50():
    """GN Input Normal with Blender 5.0's corner normals (legacy_corner_normals False): the Normal socket of a Group
    node calling normal50_tree() (see above; gf.gn.geo.input_normal(legacy_corner_normals=False))"""
    return _node("GeometryNodeGroup", {}, {"node_tree": _normal50_asset()})._output_socket(NORMAL50_SOCKET)


def _math(op, a, b):
    """ShaderNodeMath (float): both operands set, the third (inactive for a binary op) pinned 0, no clamp"""
    return _node("ShaderNodeMath", {("Value", 0): a, ("Value", 1): b, ("Value", 2): 0.0},
                 {"operation": op, "use_clamp": False})


def _vmath(op, a, b=(0.0, 0.0, 0.0), scale=1.0):
    """ShaderNodeVectorMath: every input set (the ones the operation does not read pinned to Blender's defaults)"""
    return _node("ShaderNodeVectorMath", {("Vector", 0): a, ("Vector", 1): b, ("Vector", 2): (0.0, 0.0, 0.0),
                                          ("Scale", 0): scale}, {"operation": op})


def _combine(x, y, z):
    return _node("ShaderNodeCombineXYZ", {"X": x, "Y": y, "Z": z})


def _set_position(x, position, offset):
    return _node("GeometryNodeSetPosition", {"Geometry": x, "Selection": True, "Position": position,
                                             "Offset": offset})


def _drop_meta_gn(g, op):
    """GN route: Remove Named Attribute (Exact) for each construction-metadata name -- only in an edge program (the
    recorder event `<op>:meta_dropped` marks it)"""
    if not _edge_program():
        return g
    from .._core import nodes
    for name in META_ATTRS:
        g = nodes.geo.remove_attribute(g, name=name, pattern_mode="EXACT")
    _event(op, "meta_dropped", "gn")
    return g


# ================================================================================================ island plumbing
def canon_order(me):
    """spec 8.1 island entry / exit order, in place -- the definition geofunc_rt/words/query.canon_exit uses:
    vertices KEPT (a deform island's output keeps its input's vertex
    order: vertices(x) / with_vertices index the same points before and after), edges sorted by their (low, high)
    vertex pair AND written as (low, high) (canon_exit rebuilds them so; an edge's orientation carries
    no geometry -- loops reference edges by index), faces by their vertex tuple rotated to start at its smallest index
    (ties by the previous face index), each face's own corner order kept (rotating corners would re-triangulate a
    non-planar quad).  bmesh sorts the sequences in place, so every attribute layer rides along (no rebuild, no skip
    case).  Returns the (edge, face) permutations (old index per new position)."""
    eorder, forder = _canon_sort(me)
    _orient_edges(me)
    return eorder, forder


def _orient_edges(me):
    """every edge as (low, high) vertex index (MeshEdge.vertices written in place: EDGE attributes stay on their edge;
    Blender 5.0.1 probe: Mesh.validate() finds nothing to change afterwards)"""
    nE = len(me.edges)
    if not nE:
        return
    ev = np.empty(nE * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(nE, 2)
    if bool((ev[:, 0] > ev[:, 1]).any()):
        me.edges.foreach_set("vertices", np.sort(ev, axis=1).astype(np.int32).ravel())
        me.update()


def _canon_sort(me):
    import bmesh
    nE, nF = len(me.edges), len(me.polygons)
    ev = np.empty(nE * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(nE, 2)
    eorder = np.lexsort((np.arange(nE), ev.max(axis=1), ev.min(axis=1))) if nE else np.zeros(0, np.int64)
    ls = np.empty(nF, np.int64)
    lt = np.empty(nF, np.int64)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    keys = []
    for f in range(nF):
        ids = lv[ls[f]:ls[f] + lt[f]].tolist()
        k = ids.index(min(ids))
        keys.append((tuple(ids[k:] + ids[:k]), f))
    forder = np.array([f for _, f in sorted(keys)], dtype=np.int64)
    if np.array_equal(eorder, np.arange(nE)) and np.array_equal(forder, np.arange(nF)):
        return eorder, forder
    erank = np.empty(nE, np.int64)
    erank[eorder] = np.arange(nE)
    frank = np.empty(nF, np.int64)
    frank[forder] = np.arange(nF)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.edges.index_update()
        bm.faces.index_update()
        er, fr = erank.tolist(), frank.tolist()
        bm.edges.sort(key=lambda e: er[e.index])
        bm.faces.sort(key=lambda f: fr[f.index])
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    return eorder, forder


def _drop_meta_mesh(me):
    gone = []
    for name in META_ATTRS:
        a = me.attributes.get(name)
        if a is not None:
            me.attributes.remove(a)
            gone.append(name)
    return gone


def _apply_modifier(ob, m):
    import bpy
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def _island_entry(ob):
    """spec 8.1 island ENTRY order: the realised input in canon_order before the modifier.  It is not
    redundant with the exit: DISPLACE along the normal reads vertex normals, which Blender sums in FACE order -- the
    same mesh with its faces reversed displaces 42 / 162 vertices differently in the last bit (max 3.0e-8, Blender
    5.0.1 probe) -- so an input whose face / edge order varies by process or history (EXACT boolean, MC bridge loft,
    bpy join: spec 8.1's registered sources) would pass that variation into the geometry.  Vertices are kept (the
    shared definition): a vertex-order variation still passes through."""
    if CANON_ISLAND_ORDER:
        canon_order(ob.data)
    return ob


def _island_exit(ob, op):
    from .. import edge_ops as E
    me = ob.data
    gone = _drop_meta_mesh(me)
    if gone:
        _event(op, "meta_dropped", gone)
    if CANON_ISLAND_ORDER:
        canon_order(me)
    return E.handback(ob)           # no `like`: the geometry changed (a MeshCoder consumer copies, never replays)


def _matrix(at, rotation):
    """4x4 placement (exact signed permutation for whole quarter turns: .quarter_turns, as gf.place)"""
    from mathutils import Euler, Matrix
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    ks = _cad.quarter_turns(rotation)
    if ks is not None:
        r = _cad.quarter_turn_matrix(ks)
        R3 = Matrix([[float(c) for c in row] for row in r])
    else:
        R3 = Euler(tuple(float(c) for c in rotation), "XYZ").to_matrix()
    M = R3.to_4x4()
    M.translation = tuple(float(c) for c in at)
    return M


def _inverse(at, rotation):
    """the exact inverse placement: R^T and -R^T at (R orthonormal)"""
    M = _matrix(at, rotation)
    R3 = M.to_3x3().transposed()
    Mi = R3.to_4x4()
    Mi.translation = -(R3 @ M.translation)
    return Mi


# ================================================================================================ Tex values
class Tex:
    """an immutable texture recipe (spec 3 `Tex`): kind 'noise' (GN Noise Texture) or a legacy kind; `params` = the
    word's resolved parameters in signature order, `rna` = for a legacy kind the bpy texture type + every RNA property
    the island sets (explicit, Blender defaults included)"""
    __slots__ = ("kind", "params", "rna")

    def __init__(self, kind, params, rna=None):
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "params", tuple(params))
        object.__setattr__(self, "rna", None if rna is None else (rna[0], tuple(rna[1])))

    def __setattr__(self, k, v):
        raise AttributeError("gf Tex values are immutable")

    def __delattr__(self, k):
        raise AttributeError("gf Tex values are immutable")

    def get(self, name):
        return dict(self.params)[name]

    @property
    def legacy(self):
        return self.kind != "noise"

    def __repr__(self):
        head = "gf.noise" if self.kind == "noise" else f"gf.tex.{self.kind}"
        return f"{head}(" + ", ".join(f"{k}={v!r}" for k, v in self.params) + ")"


# ------------------------------------------------------------------------------------------------ gf.noise
NOISE_TYPES = {"fbm": "FBM", "multifractal": "MULTIFRACTAL", "ridged_multifractal": "RIDGED_MULTIFRACTAL",
               "hybrid_multifractal": "HYBRID_MULTIFRACTAL", "hetero_terrain": "HETERO_TERRAIN"}
NOISE_PINNED = {"Offset": 0.0, "Gain": 1.0}      # no signature parameter: Blender 5.0.1's defaults, set explicitly


def noise(*, scale=5, detail=2, roughness=0.5, lacunarity=2, distortion=0, dims=3, w=None, type="fbm",
          normalize=True, seed=None):
    """GN Noise Texture recipe (a Tex value; spec 5.10).  noise_dimensions = dims; W is wired only for dims 1 / 4
    (w=None there = W 0, Blender's value, written explicitly); seed=k (an integer; new rows) means dims 4, w = k --
    with w= it is an error, with dims other than 3 (its default: G5, written or not) or 4 too.  Numbers may be GN
    sockets (lifted rows wire fields into them); Blender clamps Detail [0, 15], Roughness [0, 1], Lacunarity [0, 1000]
    as the node does (the node IS the semantics)."""
    w_ = "noise"
    vals = {}
    for k, v in (("scale", scale), ("detail", detail), ("roughness", roughness), ("lacunarity", lacunarity),
                 ("distortion", distortion)):
        vals[k] = _finite(w_, k, v, socket_ok=True)
    d = _count(w_, "dims", dims, 1, 4)
    _menu(w_, "type", type, NOISE_TYPES)
    if not isinstance(normalize, bool):
        raise TypeError(f"gf.noise: normalize takes True / False, got {normalize!r}")
    if seed is not None:
        if not _int(seed):
            raise TypeError(f"gf.noise: seed takes an integer literal, got {seed!r}")
        if w is not None:
            raise TypeError("gf.noise: seed= and w= are exclusive (seed=k means dims=4, w=k)")
        if d not in (3, 4):
            raise ValueError(f"gf.noise: seed= means dims=4; dims={d} contradicts it")
        d, w = 4, float(int(seed))
    if w is not None:
        if d not in (1, 4):
            raise ValueError(f"gf.noise: w= is wired only for dims 1 / 4 (Blender reads W there), dims={d}")
        w = _finite(w_, "w", w, socket_ok=True)
    params = [("scale", vals["scale"]), ("detail", vals["detail"]), ("roughness", vals["roughness"]),
              ("lacunarity", vals["lacunarity"]), ("distortion", vals["distortion"]), ("dims", d),
              ("w", w if w is not None else (0.0 if d in (1, 4) else None)), ("type", type),
              ("normalize", normalize), ("seed", None if seed is None else int(seed))]
    return Tex("noise", params)


SEED_OBJECT_UNITS = True


def _noise_node(t, vector):
    """the explicit ShaderNodeTexNoise of a noise Tex evaluated at `vector` (a vector field); the seed form in object
    units (SEED_OBJECT_UNITS: Vector = vector x scale, Scale 1, W = seed)"""
    p = dict(t.params)
    d = p["dims"]
    sc = p["scale"]
    if p.get("seed") is not None and d == 4:
        vector = _vmath("SCALE", vector, scale=sc)
        sc = 1.0
    inputs = {"Vector": vector if d != 1 else (0.0, 0.0, 0.0),        # 1-D: the socket is inactive (pinned 0)
              "W": p["w"] if d in (1, 4) else 0.0,                     # 2-D / 3-D: inactive (pinned 0)
              "Scale": sc, "Detail": p["detail"], "Roughness": p["roughness"], "Lacunarity": p["lacunarity"],
              "Distortion": p["distortion"]}
    inputs.update(NOISE_PINNED)
    return _node("ShaderNodeTexNoise", inputs, {"noise_dimensions": f"{d}D", "noise_type": NOISE_TYPES[p["type"]],
                                                "normalize": bool(p["normalize"])})


# ------------------------------------------------------------------------------------------------ gf.tex.<kind>
_BASIS = ("blender_original", "original_perlin", "improved_perlin", "voronoi_f1", "voronoi_f2", "voronoi_f3",
          "voronoi_f4", "voronoi_f2_f1", "voronoi_crackle", "cell_noise")
_WAVE = ("sin", "saw", "tri")
_REAL, _INT, _ENUM, _HARD, _BOOL, _W4 = "real", "int", "enum", "hard", "bool", "weights4"
# common to every legacy kind: (param, rna, default, kind, lo, hi); RNA hard ranges from Blender 5.0.1
# (measured); out of range raises (Blender would clamp = approximate)
_TEX_COMMON = (("brightness", "intensity", 1.0, _REAL, 0.0, 2.0), ("contrast", "contrast", 1.0, _REAL, 0.0, 5.0),
               ("saturation", "saturation", 1.0, _REAL, 0.0, 2.0), ("clamp", "use_clamp", False, _BOOL, None, None))
# pinned for every kind (no parameter; their Blender 5.0.1 defaults, set explicitly)
_TEX_PINNED_COMMON = (("use_color_ramp", False), ("factor_red", 1.0), ("factor_green", 1.0), ("factor_blue", 1.0),
                      ("use_preview_alpha", False), ("use_nodes", False))
_SIZE = ("size", "noise_scale", 0.25, _REAL, 1e-4, 3.4028234663852886e+38)
_TURB = ("turbulence", "turbulence", 5.0, _REAL, 1e-4, 3.4028234663852886e+38)
_DEPTH = ("depth", "noise_depth", 2, _INT, 0, 30)
_BASIS_P = ("basis", "noise_basis", "blender_original", _ENUM, _BASIS, None)
_HARD_P = ("hard", "noise_type", False, _HARD, None, None)
_NABLA = ("nabla", 0.025)                      # pinned (bump normals only; no effect on a displacement value)
# kind -> (bpy type, positional params, keyword params, pinned (rna, value))
_TEX_SPEC = {
    "blend": ("BLEND", (), (("progression", "progression", "linear", _ENUM,
                              ("linear", "quadratic", "easing", "diagonal", "spherical", "quadratic_sphere", "radial"),
                              None),
                             ("flip_axis", "use_flip_axis", "horizontal", _ENUM, ("horizontal", "vertical"), None)),
              ()),
    "clouds": ("CLOUDS", (_SIZE, _DEPTH), (("type", "cloud_type", "grayscale", _ENUM, ("grayscale", "color"), None),
                                           _BASIS_P, _HARD_P), (_NABLA,)),
    "distorted_noise": ("DISTORTED_NOISE", (_SIZE, ("distortion", "distortion", 1.0, _REAL, 0.0, 10.0)),
                        (_BASIS_P, ("distortion_basis", "noise_distortion", "blender_original", _ENUM, _BASIS, None)),
                        (_NABLA,)),
    "magic": ("MAGIC", (_DEPTH, _TURB), (), ()),
    "marble": ("MARBLE", (_SIZE, _TURB), (_DEPTH, ("type", "marble_type", "soft", _ENUM, ("soft", "sharp", "sharper"),
                                                   None),
                                          ("wave", "noise_basis_2", "sin", _ENUM, _WAVE, None), _BASIS_P, _HARD_P),
               (_NABLA,)),
    "musgrave": ("MUSGRAVE", (_SIZE,), (("type", "musgrave_type", "multifractal", _ENUM,
                                         ("multifractal", "ridged_multifractal", "hybrid_multifractal", "fbm",
                                          "hetero_terrain"), None),
                                        ("dimension", "dimension_max", 1.0, _REAL, 1e-4, 2.0),
                                        ("lacunarity", "lacunarity", 2.0, _REAL, 0.0, 6.0),
                                        ("octaves", "octaves", 2.0, _REAL, 0.0, 8.0),
                                        ("intensity", "noise_intensity", 1.0, _REAL, 0.0, 10.0),
                                        ("offset", "offset", 1.0, _REAL, 0.0, 6.0),
                                        ("gain", "gain", 1.0, _REAL, 0.0, 6.0), _BASIS_P), (_NABLA,)),
    "stucci": ("STUCCI", (_SIZE, _TURB), (("type", "stucci_type", "plastic", _ENUM, ("plastic", "wall_in", "wall_out"),
                                           None), _BASIS_P, _HARD_P), ()),
    "voronoi": ("VORONOI", (_SIZE,), (("metric", "distance_metric", "distance", _ENUM,
                                       ("distance", "distance_squared", "manhattan", "chebychev", "minkovsky_half",
                                        "minkovsky_four", "minkovsky"), None),
                                      ("exponent", "minkovsky_exponent", 2.5, _REAL, 0.01, 10.0),
                                      ("color", "color_mode", "intensity", _ENUM,
                                       ("intensity", "position", "position_outline", "position_outline_intensity"),
                                       None),
                                      ("intensity", "noise_intensity", 1.0, _REAL, 0.01, 10.0),
                                      ("weights", ("weight_1", "weight_2", "weight_3", "weight_4"), (1.0, 0.0, 0.0, 0.0),
                                       _W4, -2.0, 2.0)), (_NABLA,)),
    "wood": ("WOOD", (_SIZE, _TURB), (("type", "wood_type", "bands", _ENUM, ("bands", "rings", "bandnoise", "ringnoise"),
                                       None), ("wave", "noise_basis_2", "sin", _ENUM, _WAVE, None), _BASIS_P, _HARD_P),
             (_NABLA,)),
}
TEX_EXCLUDED = {"noise": "legacy NOISE is random per evaluation (Blender manual; spec 5.10: not admitted before an "
                         "A/A probe)",
                "image": "IMAGE needs an image datablock (spec 5.10: not admitted)"}


def _fmt_default(v):
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return repr(int(v))
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt_default(c) for c in v) + ")"
    return repr(v)


def _tex_signature(kind):
    _bt, pos, kw, _pin = _TEX_SPEC[kind]
    parts = [f"{p[0]}={_fmt_default(p[2])}" for p in pos]
    rest = [f"{p[0]}={_fmt_default(p[2])}" for p in tuple(kw) + _TEX_COMMON]
    return ", ".join(parts + (["*"] + rest if rest else []))


def _tex_value(kind, p, v):
    """validate one legacy parameter; -> list of (rna, value)"""
    name, rna, _d, typ, lo, hi = p
    w_ = f"tex.{kind}"
    if typ == _REAL:
        x = _finite(w_, name, v)
        if not (lo <= x <= hi):
            raise ValueError(f"gf.tex.{kind}: {name}={v!r} outside Blender's range [{lo}, {hi}] (it would clamp)")
        return [(rna, x)]
    if typ == _INT:
        return [(rna, _count(w_, name, v, lo, hi))]
    if typ == _ENUM:
        return [(rna, _menu(w_, name, v, lo).upper())]
    if typ == _HARD:
        if not isinstance(v, bool):
            raise TypeError(f"gf.tex.{kind}: {name} takes True / False, got {v!r}")
        return [(rna, "HARD_NOISE" if v else "SOFT_NOISE")]
    if typ == _BOOL:
        if not isinstance(v, bool):
            raise TypeError(f"gf.tex.{kind}: {name} takes True / False, got {v!r}")
        return [(rna, v)]
    if typ == _W4:
        try:
            t = tuple(v)
        except TypeError:
            raise TypeError(f"gf.tex.{kind}: {name} takes 4 numbers, got {v!r}") from None
        if len(t) != 4:
            raise ValueError(f"gf.tex.{kind}: {name} takes 4 numbers, got {len(t)}")
        out = []
        for r, c in zip(rna, t):
            x = _finite(w_, name, c)
            if not (lo <= x <= hi):
                raise ValueError(f"gf.tex.{kind}: {name} {x} outside Blender's range [{lo}, {hi}]")
            out.append((r, x))
        return out
    raise AssertionError(typ)


def _make_tex(kind):
    btype, pos, kw, pinned = _TEX_SPEC[kind]
    allp = tuple(pos) + tuple(kw) + _TEX_COMMON
    sig = inspect.Signature(
        [inspect.Parameter(p[0], inspect.Parameter.POSITIONAL_OR_KEYWORD, default=p[2]) for p in pos]
        + [inspect.Parameter(p[0], inspect.Parameter.KEYWORD_ONLY, default=p[2]) for p in tuple(kw) + _TEX_COMMON])

    def fn(*args, **kwargs):
        try:
            b = sig.bind(*args, **kwargs)
        except TypeError as e:
            raise TypeError(f"gf.tex.{kind}: {e}") from None
        b.apply_defaults()
        params, rna = [], [("type", btype)]
        for p in allp:
            v = b.arguments[p[0]]
            params.append((p[0], tuple(v) if p[3] == _W4 else v))
            rna.extend(_tex_value(kind, p, v))
        rna.extend(_TEX_PINNED_COMMON)
        rna.extend(pinned)
        return Tex(kind, params, (btype, rna))
    fn.__signature__ = sig
    fn.__name__ = kind
    fn.__qualname__ = f"gf.tex.{kind}"
    fn.__doc__ = f"gf.tex.{kind}({_tex_signature(kind)}) -- legacy {btype} texture recipe (displace islands only)"
    return fn


TEX_KINDS = {k: {"type": v[0], "signature": _tex_signature(k),
                 "rna": {p[0]: p[1] for p in tuple(v[1]) + tuple(v[2]) + _TEX_COMMON},
                 "pinned": dict(_TEX_PINNED_COMMON + tuple(v[3]))} for k, v in _TEX_SPEC.items()}


class _TexNamespace(_types.ModuleType):
    """gf.tex: the legacy-texture constructors (read-only once built)"""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in TEX_EXCLUDED:
            raise AttributeError(f"gf.tex.{name} is not admitted: {TEX_EXCLUDED[name]}")
        raise AttributeError(f"gf.tex has no kind {name!r}; kinds {sorted(_TEX_SPEC)}")

    def __setattr__(self, name, value):
        if self.__dict__.get("_gf_frozen"):
            raise AttributeError(f"gf.tex is read-only: cannot set {name!r}")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        raise AttributeError(f"gf.tex is read-only: cannot delete {name!r}")

    def __dir__(self):
        return sorted(_TEX_SPEC)


tex = _TexNamespace("gf.tex")
for _k in _TEX_SPEC:
    setattr(tex, _k, _make_tex(_k))
tex.__dict__["_gf_frozen"] = True
del _k


# ================================================================================================ mesh inputs
_CURVE_VTYPES = ("Profile", "Path")
_NOT_GEOMETRY = (numbers.Number, str, bytes, tuple, list, dict, Tex, type(None))


def _need_mesh(word, x):
    """deform / displace / twist take a Mesh (or Group) value and return a Mesh (registry `returns`; spec 3: a Profile /
    Path is consumed by solid / lathe / sweep / loft / tube / curve_deform, never by these words).  A curve value -- a
    gf word's Profile / Path record, a dual value (gf.rect / gf.circle / the three-point arc), a MeshCoder curve spec
    (gf.bezier) -- or a plain Python value raises TypeError at call time (spec 8.4) instead of failing later inside
    procfunc's graph build or exporting a placeholder.  The island words met curve specs in edge_ops.realize before;
    now every route says the same thing.  A raw GN curve socket made with gf.gn carries no record: not detectable here
    (L1, the author's responsibility)."""
    kind = None
    rt = _rt()
    if rt is not None:
        try:
            rec = rt.STATE.recorder.lookup(x)
            if rec is not None and rec.vtype in _CURVE_VTYPES:
                kind = f"{rec.vtype} ({rec.op})"
        except Exception:  # noqa: BLE001  (an unreadable record never decides a type)
            kind = None
    if kind is None:
        try:
            from ..edge_ops import layer as _layer
            _mc = _layer("mc")
            if _mc._spec_of(x) is not None:
                kind = "pf.shape curve spec"
        except ImportError:  # pragma: no cover
            pass
    if kind is not None:
        raise TypeError(f"gf.{word} takes a Mesh value, got a {kind}: a curve is made into a mesh by solid / lathe / "
                        "sweep / loft / tube first")
    if isinstance(x, _NOT_GEOMETRY) and not _socket(x):
        raise TypeError(f"gf.{word}: x takes a Mesh value, got {type(x).__name__}")


# ================================================================================================ deform
_FIELD_CLS = []
_VEC, _FLT, _NUM, _TUP = "vec", "float", "num", "tuple"
# output kind of a procfunc node, by a small static table (None = unknown: procfunc / Blender decide at build time)
# (procfunc writes context-dependent nodes as ContextualMath / ContextualCompare ...: gf.gn.math.* is ContextualMath)
_FLOAT_NODES = ("ShaderNodeMath", "ContextualMath", "ShaderNodeSeparateXYZ", "FunctionNodeCompare", "ContextualCompare",
                "ShaderNodeClamp", "ContextualValue", "ContextualInt", "ContextualBoolean")
_VEC_NODES = ("GeometryNodeInputPosition", "GeometryNodeInputNormal", "ShaderNodeCombineXYZ", "ContextualCombineXYZ",
              "ContextualVector")
_VMATH_FLOAT_OPS = ("DOT_PRODUCT", "DISTANCE", "LENGTH")
_VM_OP = {}          # OperatorType -> Vector Math operation (filled with the Field class)


def _node_kind(n, depth=0):
    """'vec' / 'float' / None for a procfunc compute-graph node: known_value_type, a node type of the table above, an
    output socket name, or an operator over such nodes (vector when an operand is, float when all are scalars)"""
    import operator as _op
    from .._core import compute_graph as cg
    if depth > 200:
        return None
    if _real(n):
        return _NUM
    if isinstance(n, (tuple, list)):
        return _TUP if len(n) == 3 else None
    if not isinstance(n, cg.Node):
        return None
    vt = (n.metadata or {}).get("known_value_type")
    if vt in (float, int, bool):
        return _FLT
    if vt is not None and getattr(vt, "__name__", "") == "Vector":
        return _VEC
    if isinstance(n, cg.GetAttributeNode):
        src, name = n.args[0], str(n.attribute_name).lower()
        if isinstance(src, cg.ProceduralNode):
            t = src.node_type
            if t in _FLOAT_NODES:
                return _FLT
            if t == "ShaderNodeVectorMath":
                return {"vector": _VEC, "value": _FLT}.get(name)
            if t in _VEC_NODES:
                return _VEC
            if t == "ShaderNodeTexNoise":
                return _FLT if name == "fac" else None
        return None
    if isinstance(n, cg.ProceduralNode):
        t = n.node_type
        if t in _FLOAT_NODES:
            return _FLT
        if t in _VEC_NODES:
            return _VEC
        if t == "ShaderNodeVectorMath":
            return _FLT if (n.attrs or {}).get("operation") in _VMATH_FLOAT_OPS else _VEC
        return None
    if isinstance(n, cg.FunctionCallNode):
        if n.func in (_op.lt, _op.le, _op.gt, _op.ge, _op.eq, _op.ne):
            return _FLT                                   # a boolean field: scalar
        if n.func in (_op.add, _op.sub, _op.mul, _op.truediv, _op.pow, _op.mod) and len(n.args) == 2:
            ks = [_node_kind(a, depth + 1) for a in n.args]
            if any(k in (_VEC, _TUP) for k in ks):
                return _VEC
            if all(k in (_FLT, _NUM) for k in ks):
                return _FLT
        return None
    return None


def _kind(v):
    """the field kind of an operand: 'num' (a Python number), 'tuple' (3 components), 'vec' / 'float' (a socket of
    known type), None (a socket of unknown type, e.g. some gf.gn results), 'other'"""
    if _real(v):
        return _NUM
    if isinstance(v, (tuple, list)):
        return _TUP if len(v) == 3 else None
    if _socket(v):
        if _FIELD_CLS and isinstance(v, _FIELD_CLS[0]):
            return v._gf_kind
        return _node_kind(v.item())
    return "other"


def _field_class():
    """the position field's class: a procfunc ProcNode whose arithmetic reads the spec's field math (spec 5.10: p
    supports + - * /, .x .y .z, gf.gn.math) where procfunc alone refuses it.  Operand rules (exact: each is what
    Blender itself computes for the vector / scalar pair):
        an int operand is a float (procfunc types a Python int as an INT socket: `p * 2` would fail);
        a NUMBER added to / subtracted from / dividing / divided by a VECTOR field is the vector (n, n, n) (`p / 4` is
        the element-wise Vector Math DIVIDE by (4, 4, 4), not a multiply by 0.25); `vector * number` stays procfunc's
        Vector Math SCALE (the same values as an element-wise multiply);
        a SCALAR FIELD (`p.x`, a gf.gn.math result, a comparison) + - / with a vector (a vector field or 3
        components), in either order, is an explicit Vector Math ADD / SUBTRACT / DIVIDE of the vector and Combine
        XYZ (s, s, s) -- Blender's float -> vector conversion written out; a scalar field times 3 components is
        Vector Math MULTIPLY of the same Combine; a scalar field times a vector field stays procfunc's SCALE;
        a socket of UNKNOWN type (a gf.gn result outside the kind table) next to a vector is linked straight into the
        Vector Math node: Blender's implicit conversion makes a float (s, s, s) and keeps a vector as it is;
        3 components holding a socket are an explicit Combine XYZ;
        `**` with a vector operand and `%` on any field raise TypeError (spec 5.10 lists + - * / only: write p * p or
        per component (p.x ** k, ...); `%` reads floored in Python but Blender's MODULO truncates: write
        gf.gn.math.modulo / floor_mod).  `**` of scalar fields stays procfunc's Math POWER.
    Every value made here keeps this class with its kind (vec / float / None), so the rules hold along a chain; the
    reflected operators are this class's own, so `gf.gn.math.sin(p.x) + p` (a plain ProcNode on the left) also lands
    here (Python tries a subclass's own reflected method first)."""
    if _FIELD_CLS:
        return _FIELD_CLS[0]
    from .._core.compute_graph.operators_info import OperatorType as OT
    from .._core.nodes import types as nt
    arith = {OT.ADD, OT.SUB, OT.MUL, OT.DIV, OT.TRUEDIV, OT.POW, OT.MOD}
    widen = {OT.ADD, OT.SUB, OT.DIV, OT.TRUEDIV}
    _VM_OP.update({OT.ADD: "ADD", OT.SUB: "SUBTRACT", OT.DIV: "DIVIDE", OT.TRUEDIV: "DIVIDE", OT.MUL: "MULTIPLY"})
    sym = {OT.POW: "**", OT.MOD: "%"}

    def _f(v):
        if _int(v):
            return float(v)
        if isinstance(v, (tuple, list)) and len(v) == 3:
            if any(_socket(c) for c in v):
                return _combine(*(c if _socket(c) else _finite("deform", "a vector component", c) for c in v))
            return tuple(float(c) if _int(c) else c for c in v)
        if isinstance(v, (tuple, list)):
            raise TypeError(f"gf.deform: a vector operand takes 3 components, got {len(v)}")
        return v

    def _wrap(node, kind):
        out = Field(node)
        out._gf_kind = kind
        return out

    def _as_vec(v, k):
        """the vector side of an explicit Vector Math node: a known scalar field -> Combine XYZ (s, s, s); a vector, 3
        components or an unknown socket as it is"""
        return _combine(v, v, v) if k == _FLT else v

    class Field(nt.ProcNode):
        _gf_kind = None

        def _procnode_operator(self, op, lhs, rhs, reverse=False):
            r = _f(rhs)
            ka, kb = _kind(self), _kind(r)
            if op == OT.MOD:
                raise TypeError("gf.deform: `%` on a position field is not field math (spec 5.10: + - * /; Python's % "
                                "floors, Blender's MODULO truncates): write gf.gn.math.modulo(...) or floor_mod(...)")
            if op == OT.POW and (ka in (_VEC, _TUP) or kb in (_VEC, _TUP)):
                raise TypeError("gf.deform: `**` with a vector field is not field math (spec 5.10: + - * /): write "
                                "p * p, or per component (p.x ** k, p.y ** k, p.z ** k)")
            va, vb = ka in (_VEC, _TUP), kb in (_VEC, _TUP)
            sa = ka in (_FLT, None)                        # self is a socket: scalar or unknown
            sb = kb in (_FLT, None) and _socket(r)
            explicit = op in _VM_OP and ((va and sb and op in widen) or (sa and vb and op in widen)
                                         or (op == OT.MUL and ((sa and kb == _TUP) or (sb and ka == _TUP))))
            if explicit:
                a, b = _as_vec(self, ka), _as_vec(r, kb)
                if reverse:
                    a, b = b, a
                return _wrap(_vmath(_VM_OP[op], a, b).item(), _VEC)
            if ka == _VEC and kb == _NUM and op in widen:
                r = (float(r), float(r), float(r))
            node = nt.ProcNode._procnode_operator(self, op, lhs, r, reverse).item()
            if op in arith:
                kind = _VEC if (va or vb) else (_FLT if ka in (_FLT, _NUM) and kb in (_FLT, _NUM) else None)
            else:
                kind = _FLT                                # comparisons: a boolean field
            return _wrap(node, kind)

        def _getattr_xyz(self, name):
            return _wrap(nt.ProcNode._getattr_xyz(self, name).item(), _FLT)

        # own reflected operators: Python then tries them BEFORE a plain ProcNode's forward operator
        def __radd__(self, other):
            return self._procnode_operator(OT.ADD, self, other, reverse=True)

        def __rsub__(self, other):
            return self._procnode_operator(OT.SUB, self, other, reverse=True)

        def __rmul__(self, other):
            return self._procnode_operator(OT.MUL, self, other, reverse=True)

        def __rtruediv__(self, other):
            return self._procnode_operator(OT.DIV, self, other, reverse=True)

        def __rpow__(self, other):
            return self._procnode_operator(OT.POW, self, other, reverse=True)

        def __rmod__(self, other):
            return self._procnode_operator(OT.MOD, self, other, reverse=True)

    _FIELD_CLS.append(Field)
    return Field


def deform(x, fn):
    """gf.deform(x, fn): Set Position with Position = fn(p), p the Position field (spec 5.10).  fn returns a VECTOR
    field (a procfunc socket) or three components (sockets or numbers -> Combine XYZ).  A scalar field returned as the
    vector (Blender would splat it to (s, s, s)) and a vector field as one component (Blender would average it) raise
    TypeError, as does a curve / non-geometry x (_need_mesh)."""
    if not callable(fn):
        raise TypeError(f"gf.deform: fn must be callable (fn(p) -> vector field), got {type(fn).__name__}")
    _need_mesh("deform", x)
    p = _field_class()(_position().item())
    p._gf_kind = _VEC
    out = fn(p)
    if _socket(out):
        if _kind(out) == _FLT:
            raise TypeError("gf.deform: fn(p) returned a scalar field; fn(p) -> vector (Blender would splat a scalar "
                            "to (s, s, s)): return 3 components")
        vec = out
    elif isinstance(out, (tuple, list)) or type(out).__name__ == "Vector":
        comps = tuple(out)
        if len(comps) != 3:
            raise TypeError(f"gf.deform: fn(p) returned {len(comps)} components, a vector needs 3")
        for i, c in enumerate(comps):
            if _socket(c) and _kind(c) == _VEC:
                raise TypeError(f"gf.deform: component {i} of fn(p) is a vector field (Blender would average it): "
                                "use its .x / .y / .z")
        vec = _combine(*(c if _socket(c) else _finite("deform", "fn(p) component", c) for c in comps))
    else:
        raise TypeError(f"gf.deform: fn(p) must return a vector field or 3 components, got {type(out).__name__}")
    return _drop_meta_gn(_set_position(x, vec, (0.0, 0.0, 0.0)), "deform")


# ================================================================================================ displace
DIRECTIONS = {"normal": "NORMAL", "x": "X", "y": "Y", "z": "Z", "rgb_to_xyz": "RGB_TO_XYZ"}
# coords: ONE spelling.  A gf value is world-frame and has no object, so the texture is always read at
# the value's own coordinates -- Blender's LOCAL on the island's identity-matrix object, which equals its GLOBAL there.
# 'local' is the registry default (the printer omits it, G5); 'global' would be a second spelling of the same meaning
# (and reads as Blender's GLOBAL, which differs from LOCAL on a transformed source object): refused.
COORDS = {"local": "LOCAL"}
COORDS_REFUSED = {"global": "the same as the default on a gf value (world-frame, no object): omit coords"}
COORDS_NOT_YET = ("object", "uv")


def displace(x, tex, strength, *, direction="normal", midlevel=0.5, coords="local"):
    """gf.displace (spec 5.7): offset = (texture value - midlevel) * strength along `direction` (the vertex normal, an
    axis of the value's own frame, or the texture colour as XYZ), the texture read at the value's own (world-frame)
    coordinates (coords='local', the only v1 value).  tex = gf.noise(...) -> the GN route; tex = gf.tex.<kind>(...) ->
    the legacy DISPLACE modifier island (exact).  Lifting a source DISPLACE: an identity-matrix object (LOCAL or
    GLOBAL) -> the default coords; a non-identity object with LOCAL -> place(displace(<object-frame value>, ...),
    <the object's placement>); a non-identity object with GLOBAL -> refused (never a copied texture_coords)."""
    if not isinstance(tex, Tex):
        raise TypeError(f"gf.displace: tex takes gf.noise(...) or gf.tex.<kind>(...), got {type(tex).__name__}")
    _menu("displace", "direction", direction, DIRECTIONS)
    if coords in COORDS_NOT_YET:
        raise NotImplementedError(f"gf.displace(coords={coords!r}): needs a coordinate object / UV map the value "
                                  "language does not carry (v1 reads the value's own coordinates)")
    if isinstance(coords, str) and coords in COORDS_REFUSED:
        raise ValueError(f"gf.displace: coords={coords!r} is {COORDS_REFUSED[coords]} (one spelling, G5)")
    _menu("displace", "coords", coords, COORDS)
    if tex.legacy:
        s = _finite("displace", "strength", strength)
        m = _finite("displace", "midlevel", midlevel)
        _need_mesh("displace", x)
        return _displace_legacy(x, tex, s, direction, m, coords)
    s = _finite("displace", "strength", strength, socket_ok=True)
    m = _finite("displace", "midlevel", midlevel, socket_ok=True)
    _need_mesh("displace", x)
    return _displace_gn(x, tex, s, direction, m)


def _displace_gn(x, t, strength, direction, mid):
    n = _noise_node(t, _position())
    if direction == "rgb_to_xyz":
        c = _vmath("SUBTRACT", n._output_socket("color"), _combine(mid, mid, mid))
        off = _vmath("SCALE", c, scale=strength)
    else:
        d = _math("MULTIPLY", _math("SUBTRACT", n._output_socket("fac"), mid), strength)
        if direction == "normal":
            nrm = _node("GeometryNodeInputNormal", {}, {"legacy_corner_normals": True})
            off = _vmath("SCALE", nrm._output_socket("normal"), scale=d)
        else:
            off = _combine(d if direction == "x" else 0.0, d if direction == "y" else 0.0,
                           d if direction == "z" else 0.0)
    return _drop_meta_gn(_set_position(x, _position(), off), "displace")


_TEXN = [0]
DISPLACE_PINNED = {"space": "LOCAL", "vertex_group": "", "invert_vertex_group": False, "texture_coords_object": None,
                   "texture_coords_bone": "", "uv_layer": ""}


def _displace_legacy(x, t, strength, direction, mid, coords):
    import bpy
    from .. import edge_ops as E
    ob = _island_entry(E.realize(x))
    btype, rna = t.rna
    _TEXN[0] += 1
    tx = bpy.data.textures.new(f"gf_tex{_TEXN[0]}", type=btype)
    try:
        for k, v in rna:
            if k == "type":
                continue
            setattr(tx, k, v)
        m = ob.modifiers.new("gf_displace", "DISPLACE")
        from .. import modpin
        modpin.pin(m)                                    # Blender 5.0.1's defaults first, then DISPLACE_PINNED
        props = dict(DISPLACE_PINNED, texture=tx, texture_coords=COORDS[coords], direction=DIRECTIONS[direction],
                     mid_level=mid, strength=strength)
        for k, v in props.items():
            setattr(m, k, v)
        _apply_modifier(ob, m)
    finally:
        bpy.data.textures.remove(tx)
    return _island_exit(ob, "displace")


# ================================================================================================ twist
AXES = ("X", "Y", "Z")
# SIMPLE_DEFORM: `angle` and `factor` are ONE DNA field (SimpleDeformModifierData.factor; Blender 5.0.1 RNA): only
# `angle` is written.  origin None: the frame (at, rotation) is applied to the mesh exactly (quarter turns are exact
# permutations) instead of an origin object, whose matrix Blender rebuilds from a float32 Euler
SIMPLE_DEFORM_PINNED = {"origin": None, "limits": (0.0, 1.0), "lock_x": False, "lock_y": False, "lock_z": False,
                        "vertex_group": "", "invert_vertex_group": False}


def twist(x, angle, *, axis="Z", at=(0, 0, 0), rotation=(0, 0, 0)):
    """gf.twist (spec 5.7): the Simple Deform TWIST modifier island about `axis` of the frame (at, rotation): a point at
    height h along the axis (from `at`) turns by angle * h / (extent of the value along the axis) -- Blender's TWIST
    with limits (0, 1); positive = counter-clockwise seen from +axis."""
    a = _finite("twist", "angle", angle)
    _menu("twist", "axis", axis, AXES)
    at_ = _vec3("twist", "at", at)
    rot = _vec3("twist", "rotation", rotation)
    _need_mesh("twist", x)
    from .. import edge_ops as E
    ob = _island_entry(E.realize(x))
    me = ob.data
    ident = _zero(at_) and _zero(rot)
    if not ident:
        me.transform(_inverse(at_, rot))
    m = ob.modifiers.new("gf_twist", "SIMPLE_DEFORM")
    from .. import modpin
    modpin.pin(m)                                        # Blender 5.0.1's defaults first, then the word's
    m.deform_method = "TWIST"
    m.deform_axis = axis
    m.angle = a
    for k, v in SIMPLE_DEFORM_PINNED.items():
        setattr(m, k, v)
    _apply_modifier(ob, m)
    if not ident:
        me.transform(_matrix(at_, rot))
    return _island_exit(ob, "twist")


# ================================================================================================ primitives
def _place(g, at, rotation):
    """as .part: placed only when the placement is not the identity (by value)"""
    if _zero(at) and _zero(rotation):
        return g
    if _socket(at) or _socket(rotation):
        return _node("GeometryNodeTransform", {"Geometry": g, "Translation": at, "Rotation": rotation,
                                               "Scale": (1.0, 1.0, 1.0)}, {"mode": "COMPONENTS"})
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    return _cad.transform(g, translation=tuple(at), rotation=tuple(rotation), scale=(1, 1, 1))


def _grid_size(size):
    """size = (sx, sy), the grid's two full lengths -- ONE spelling (a number for a square and a flat
    (sx, sy, 0) would be second spellings of the same grid): a number or a lone socket raises TypeError (write (s, s)),
    3 entries ValueError.  Entries are numbers > 0 or GN sockets."""
    if _real(size) or _socket(size):
        raise TypeError(f"gf.grid: size takes (sx, sy) (one spelling: write ({size!r}, {size!r}) for a square)"
                        if _real(size) else "gf.grid: size takes (sx, sy); a lone socket is not a size pair")
    try:
        if isinstance(size, (str, bytes)):
            raise TypeError
        t = tuple(size)
    except TypeError:
        raise TypeError(f"gf.grid: size takes (sx, sy), got {size!r}") from None
    if len(t) != 2:
        raise ValueError(f"gf.grid: size takes (sx, sy) (2 lengths; a grid is flat), got {size!r}")
    out = []
    for c in t:
        if _socket(c):
            out.append(c)
            continue
        v = _finite("grid", "size", c)
        if v <= 0:
            raise ValueError(f"gf.grid: size {size!r} must be > 0")
        out.append(v)
    return tuple(out)


def grid(size, nu, nv, *, at=(0, 0, 0), rotation=(0, 0, 0), tag=None):
    """gf.grid (spec 5.4): a flat nu x nv-VERTEX grid of size (sx, sy) centred on `at`, normal +Z before `rotation` (GN Mesh Grid = .part('grid', size_x, size_y, vertices_x, vertices_y) then its placement)."""
    sx, sy = _grid_size(size)
    cu = nu if _socket(nu) else _count("grid", "nu", nu, GRID_MIN_VERTS, GRID_MAX_VERTS)
    cv = nv if _socket(nv) else _count("grid", "nv", nv, GRID_MIN_VERTS, GRID_MAX_VERTS)
    at_ = _vec3_gn("grid", "at", at)
    rot = _vec3_gn("grid", "rotation", rotation)
    g = _node("GeometryNodeMeshGrid", {"Size X": sx, "Size Y": sy, "Vertices X": cu, "Vertices Y": cv})
    out = _place(g._output_socket("mesh"), at_, rot)
    if _edge_program():
        out = _label("grid", out, lambda: _lab_grid(out, rot))
    return _tag(out, tag)


def icosphere(r, *, subdivisions=2, at=(0, 0, 0), tag=None):
    """gf.icosphere (spec 5.4): GN Ico Sphere of radius r (Subdivisions 1 = the icosahedron, 12 vertices), centred on
    `at`.  Its topology differs from the UV sphere's: the two never substitute."""
    rr = r if _socket(r) else _finite("icosphere", "r", r)
    if not _socket(rr) and rr <= 0:
        raise ValueError(f"gf.icosphere: r {r!r} must be > 0")
    sub = subdivisions if _socket(subdivisions) else _count("icosphere", "subdivisions", subdivisions, ICO_MIN_SUB,
                                                            ICO_MAX_SUB)
    at_ = _vec3_gn("icosphere", "at", at)
    g = _node("GeometryNodeMeshIcoSphere", {"Radius": rr, "Subdivisions": sub})
    out = _place(g._output_socket("mesh"), at_, (0.0, 0.0, 0.0))
    if _edge_program():
        out = _label("icosphere", out, lambda: _lab_icosphere(out))
    return _tag(out, tag)


def _tag(out, tag):
    if tag is None:
        return out
    from .. import edge_ops as E
    return E.tag(out, tag)


def _label(word, body, fn):
    """the construct-twin labels of edge_ops (best effort: the geometry is `body` either way)"""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        try:
            from .. import edge_ops as E
            E._event(word, "attr_fail", error=f"{type(exc).__name__}: {exc}"[:300])
        except Exception:  # noqa: BLE001
            pass
        return body


def _lab_grid(body, rot):
    """box's rule on a plane: roles by the local face normal (+Z / -Z), every face known flat, ungrouped"""
    from .. import edge_ops as E
    from .. import sel as S
    if _socket(rot) or not all(_real(c) for c in rot):
        E._event("grid", "attr_skip", reason="non-numeric rotation")
        return body
    R = E._euler_matrix(rot)
    ob = E.realize(body)
    md = E.MeshData(ob.data)
    nl = md.face_normal @ R
    role = np.where(nl[:, 2] > 1 - 1e-6, S.ROLES["+Z"], np.where(nl[:, 2] < -1 + 1e-6, S.ROLES["-Z"], 0))
    E._write_attr(ob.data, E.ATTR["role"], "FACE", "INT", role.astype(np.int64))
    E.label_groups(ob.data, md, np.zeros(md.n_edges, dtype=bool))
    E.write_circles(ob.data, E.MeshData(ob.data), np.zeros(md.n_faces, dtype=bool), (0.0, 0.0, 1.0),
                    flat=np.ones(md.n_faces, dtype=bool))
    E.STATS["prim_tagged"] += 1
    return E.handback(ob, like=body)


def _lab_icosphere(body):
    """sphere's rule: every manifold edge joins (one smooth group per part), every face on a sphere (gf_crv 2)"""
    from .. import edge_ops as E
    ob = E.realize(body)
    md = E.MeshData(ob.data)
    E.label_groups(ob.data, md, md.edge_nfaces == 2)
    E.write_spheres(ob.data, E.MeshData(ob.data), np.ones(md.n_faces, dtype=bool))
    E.STATS["prim_tagged"] += 1
    return E.handback(ob, like=body)


# ================================================================================================ exports
IMPLEMENTATIONS = {
    "deform": {"v1": deform},
    "noise": {"v1": noise},
    "tex": {"v1": tex},                 # a namespace (gf.tex), not a callable: bind it as the namespace attribute
    "displace": {"v1": displace},
    "twist": {"v1": twist},
    "grid": {"v1": grid},
    "icosphere": {"v1": icosphere},
}
for _w, _f in (("deform", deform), ("noise", noise), ("displace", displace), ("twist", twist), ("grid", grid),
               ("icosphere", icosphere)):
    _f._gf_impl = f"field.{_w}_v1"
del _w, _f

_NOISE_NODE = {"ShaderNodeTexNoise": {
    "Vector": "Position field (dims 2 / 3 / 4); (0, 0, 0) for dims 1 (inactive)",
    "W": "w (dims 1 / 4; 0.0 when w is None; seed=k -> k, NOT scaled: see Scale); 0.0 for dims 2 / 3 (inactive)",
    "Scale": "scale; seed=k form: 1.0 with Vector = ShaderNodeVectorMath SCALE(Position, scale) (object units)", "Detail": "detail", "Roughness": "roughness", "Lacunarity": "lacunarity",
    "Distortion": "distortion", "Offset": NOISE_PINNED["Offset"], "Gain": NOISE_PINNED["Gain"],
    "@noise_dimensions": "f'{dims}D'", "@noise_type": "type.upper() (fbm -> FBM ...)", "@normalize": "normalize",
    "@texture_mapping / @color_mapping": "node defaults (identity; geometry nodes do not read them)"}}
_META_NODES = {"GeometryNodeRemoveAttribute x6 (edge programs only)": {
    "Geometry": "previous", "Name": list(META_ATTRS), "Pattern Mode": "Exact"}}
NODE_INPUTS = {
    "deform": dict({"GeometryNodeInputPosition": {},
                    "ShaderNodeCombineXYZ (fn returned 3 components)": {"X": "fn(p)[0]", "Y": "fn(p)[1]",
                                                                        "Z": "fn(p)[2]"},
                    "ShaderNodeCombineXYZ (a scalar field widened next to a vector)": {"X": "s", "Y": "s", "Z": "s"},
                    "ShaderNodeVectorMath (vector + - / scalar field; scalar field * 3 components)": {
                        "Vector[0]": "left operand (vector side)", "Vector[1]": "right operand (vector side)",
                        "Vector[2]": (0.0, 0.0, 0.0), "Scale": 1.0, "@operation": "ADD | SUBTRACT | DIVIDE | MULTIPLY"},
                    "(other operators)": "procfunc's operator nodes (vector +- number: Vector Math with (n, n, n); "
                                         "vector * number / scalar field: Vector Math SCALE; scalars: Math)",
                    "GeometryNodeSetPosition": {"Geometry": "x", "Selection": True, "Position": "fn(p)",
                                                "Offset": (0.0, 0.0, 0.0)}}, **_META_NODES),
    "noise": dict(_NOISE_NODE, **{"(value)": "a Tex recipe: the node is built by its consumer (displace)"}),
    "tex": {"bpy.data.textures.new(type=<KIND>)": {"(per kind)": "TEX_KINDS[kind]['rna'] (every parameter) + "
                                                                  "TEX_KINDS[kind]['pinned']"}},
    "displace": {
        "route gf.noise": dict({
            "GeometryNodeInputPosition": {},
            **_NOISE_NODE,
            "ShaderNodeMath SUBTRACT": {"Value[0]": "noise.fac", "Value[1]": "midlevel", "Value[2]": 0.0,
                                        "@use_clamp": False},
            "ShaderNodeMath MULTIPLY": {"Value[0]": "fac - midlevel", "Value[1]": "strength", "Value[2]": 0.0,
                                        "@use_clamp": False},
            "GeometryNodeInputNormal (direction normal)": {"@legacy_corner_normals": True,
                                                           "(output)": "Normal (POINT domain: vertex normals)"},
            "ShaderNodeVectorMath SCALE (normal / rgb_to_xyz)": {"Vector[0]": "normal | colour - midlevel",
                                                                 "Vector[1]": (0.0, 0.0, 0.0),
                                                                 "Vector[2]": (0.0, 0.0, 0.0), "Scale": "d | strength"},
            "ShaderNodeVectorMath SUBTRACT (rgb_to_xyz)": {"Vector[0]": "noise.color",
                                                           "Vector[1]": "CombineXYZ(midlevel x 3)",
                                                           "Vector[2]": (0.0, 0.0, 0.0), "Scale": 1.0},
            "ShaderNodeCombineXYZ (direction x / y / z)": {"X": "d | 0", "Y": "d | 0", "Z": "d | 0"},
            "GeometryNodeSetPosition": {"Geometry": "x", "Selection": True, "Position": "Position field",
                                        "Offset": "the offset above"}}, **_META_NODES),
        "route gf.tex": {
            "modifier DISPLACE": dict(DISPLACE_PINNED, texture="the gf.tex texture (every RNA property set)",
                                      texture_coords="LOCAL (coords='local', the only v1 value)",
                                      direction="direction.upper()", mid_level="midlevel", strength="strength"),
            "island": "edge_ops.realize (world frame, identity matrix) -> canon_order (entry) -> modifier_apply -> "
                      "metadata dropped -> canon_order (exit) -> edge_ops.handback (no provenance)"}},
    "twist": {"modifier SIMPLE_DEFORM": dict(SIMPLE_DEFORM_PINNED, deform_method="TWIST", deform_axis="axis",
                                             angle="angle (= the DNA field `factor` too)"),
              "frame": "mesh.transform(inverse(at, rotation)) before, mesh.transform(at, rotation) after (skipped "
                       "for the identity; quarter turns exact)",
              "island": "edge_ops.realize -> canon_order (entry) -> modifier_apply -> metadata dropped -> canon_order "
                        "(exit) -> edge_ops.handback"},
    "grid": {"GeometryNodeMeshGrid": {"Size X": "sx", "Size Y": "sy", "Vertices X": "nu", "Vertices Y": "nv"},
             "GeometryNodeTransform (unless identity)": "GN-socket placement: Components with Translation / "
                                                        "Rotation / Scale (1, 1, 1) set (per-component sockets -> "
                                                        "an explicit Combine XYZ)"},
    "icosphere": {"GeometryNodeMeshIcoSphere": {"Radius": "r", "Subdivisions": "subdivisions"},
                  "GeometryNodeTransform (unless at == 0)": "a GN-socket at: Components, every input set"},
}

SEMANTICS = {
    "deform": "Set Position: every point of x (a Mesh / Group; a curve value raises) moves to fn(p), p its position "
              "(a GN field; + - * /, .x .y .z, gf.gn.math).  A scalar field next to a vector in + - / is Combine XYZ "
              "(s, s, s) (Blender's float -> vector conversion, written out; a gf.gn socket of unknown type is linked "
              "into Vector Math directly); `**` with a vector and `%` raise.  fn(p) must be a vector: 3 components "
              "(Combine XYZ) or a vector field; a scalar field result or a vector component raises.  Drops "
              "construction metadata (edge programs).",
    "noise": "a GN Noise Texture recipe (Tex), read by displace at the value's positions: noise_dimensions = dims, "
             "W only for dims 1 / 4 (0 when unset), seed=k (integer, new rows) = dims 4 in OBJECT units: "
             "noise4(position x scale, k) -- Vector = position x scale, node Scale 1, W = k (Blender scales W by "
             "Scale, so the plain w=k form makes the seed a length; the seed form keeps every length "
             "canon1-exact); Offset 0 / Gain 1 pinned; numbers clamp as the node does. A text writes seed= WITHOUT "
             "dims= (gf_lint error otherwise): the runtime cannot tell a written dims=3 from the default (G5) and "
             "reads seed=k as 4-D either way.",
    "tex": "gf.tex.<kind>(...): a legacy texture recipe (Tex) for displace's DISPLACE island only; every RNA property "
           "explicit (Blender 5.0.1 defaults for the unwritten ones); out-of-range values raise; IMAGE and legacy "
           "NOISE are not admitted.",
    "displace": "offset = (t - midlevel) * strength along the vertex normal / an axis of the value's own (world) "
                "frame, or (rgb - midlevel) * strength as XYZ; t read at the value's own world-frame coordinates "
                "(coords: only the default 'local'; 'global' raises -- the same meaning; 'object' / 'uv' not in v1).  "
                "x a Mesh / Group (a curve raises).  gf.noise: GN chain (Set Position Offset); gf.tex: the DISPLACE "
                "modifier island (exact), entry and exit order canonical (spec 8.1).  Drops construction metadata.  "
                "Lift of a source DISPLACE: identity-matrix object -> default coords; non-identity with LOCAL -> "
                "place(displace(object-frame value), placement); non-identity with GLOBAL -> refused.",
    "twist": "Simple Deform TWIST about `axis` of the frame (at, rotation): a point at height h (from at, along the "
             "axis) turns by angle * h / extent (the value's extent along the axis; limits (0, 1)); counter-clockwise "
             "seen from +axis for angle > 0.  x a Mesh / Group (a curve raises).  Island: entry and exit order "
             "canonical; drops construction metadata.",
    "grid": "GN Mesh Grid: nu x nv vertices (>= 2 each) spanning size = (sx, sy) (the only spelling) centred on "
            "the origin, normal +Z, then placed unless identity. Edge programs: roles +Z / -Z, flat, ungrouped.",
    "icosphere": "GN Ico Sphere radius r > 0, subdivisions 1..10 (1 = icosahedron), translated to at.  Edge programs: "
                 "one smooth group per part, gf_crv 2 (sphere).",
}
