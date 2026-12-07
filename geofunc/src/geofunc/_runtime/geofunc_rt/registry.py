"""GeoFunc vocabulary registry: the RUNTIME half.
"""
from __future__ import annotations

import ast as _ast
import math as _math
import re as _re

SPEC_VERSION = "GeoFunc 1.0"
REGISTRY_LAYOUT = 2              # a SPLIT registry -- this file (the runtime half: what Blender
RUNTIME_PKG = "geofunc_rt"       # the runtime package the registry's module strings name
REGISTRY_VERSION = "1.0"     # the registry SPLIT (above);

# dimension tags (spec 10).  canon1 numeric codes: length 1, dimensionless 0,
# inv_length -1, inv_area -2, size / scale = the primitive pairing rule.
LENGTH, INV_LENGTH, INV_AREA, ANGLE, COUNT, RATIO = "length", "inv_length", "inv_area", "angle", "count", "ratio"
SIZE, SCALE, POINTS, FLAG, VALUE, STR = "size", "scale", "points", "flag", "value", "str"
SEGMENTS_MIN = {"fillet": 1, "chamfer": 1, "curve": 3}   # spec 8.4 (v0.2: per word)
TURN_TOL = 1e-6               # rad: a turn within TURN_TOL above a segment step counts as that step (fillet_segments).
#                               Blender's polygon normals are float32: 90 deg edges measure up to +5.6e-8 rad on
#                               axis-aligned cylinder rims and +1.75e-7 rad on rotated cubes


def fillet_segments(segments, turn):
    """the Bevel segment count fillet@v1 uses for a call whose steepest selected edge turns by `turn` rad (= the
    angle between the face normals = pi - interior dihedral; one Bevel modifier per call, so one count per call):
    max(1, ceil(segments * max(0, turn - TURN_TOL) / (pi / 2))).  A 90 deg edge gives `segments` (float32 normals put
    it up to 1.75e-7 rad above pi / 2, inside TURN_TOL); a 150 deg turn (30 deg wedge) gives 14 at segments 8.
    geofunc_rt/edge_ops.py segments_for_turn must return the same count (a development test compares them).
    fillet@v0 uses `segments` as the absolute count."""
    if isinstance(segments, bool) or int(segments) != segments or segments < SEGMENTS_MIN["fillet"]:
        raise ValueError(f"fillet: segments must be an integer >= {SEGMENTS_MIN['fillet']}, got {segments!r}")
    return max(1, _math.ceil(int(segments) * max(0.0, float(turn) - TURN_TOL) / (_math.pi / 2)))
# spec v0.2 8.1: one reset per program, in one place, and the launch every verifying / gf executor uses
RESET_CONTRACT = {
    "clear": ("everything pf_x.reset() clears", "pf_x._COL", "pf_x._LAST_DUP", "pf_x._CUR_TARGET",
              "pf_x._EDIT_STACK", "every bpy datablock the program made (objects, meshes, curves, node groups, "
              "collections, textures, materials, images) + orphan purge",
              "gf runtime / edge_ops program state (tag string table, smooth-group counter, island registry, events)"),
    # the full table.  `purge` = the bpy.data collections the kc reset empties after
    # the worker's own `worker_first` removals; every copy named in `purge_copies` holds this tuple verbatim (AST-equal,
    # measured; a development test checks them).  Blender 5.0.1 has every name, but
    # bpy.data.shape_keys has no remove(): the loop skips it (`noop_5_0`; shape keys go with their meshes and the
    # orphan purge).  `keep` = the collections a --factory-startup Blender 5.0.1 holds before the first program
    # (measured: exactly 'Collection'); the workers snapshot them at their first reset and never remove them.
    # `untouched` = the other bpy.data collections of Blender 5.0.1 that neither step empties (screens / workspaces /
    # window managers / the scene and its world stay, by design; the rest is listed so a leak there is findable).
    "worker_first": ("objects", "node_groups", "meshes"),
    "purge": ("curves", "collections", "textures", "materials", "images", "lights", "cameras", "lattices", "metaballs",
              "particles", "grease_pencils", "armatures", "actions", "shape_keys", "fonts", "volumes", "pointclouds",
              "hair_curves", "speakers", "lightprobes"),
    # every executor calls geofunc_rt/exec_reset.py (gf_exec and the workers); the one copy left, an older
    # exporter's replay mode, was retired with the procfunc layer: no copy left
    #
    "purge_copies": (),
    "noop_5_0": ("shape_keys",),
    "keep": ("Collection",),
    "keep_why": "the factory-startup scene and its collections (bpy.ops primitives link into 'Collection'; deleting it "
                "reorders objects: 17 stable items, measured)",
    "untouched": ("annotations", "brushes", "cache_files", "libraries", "linestyles", "masks", "movieclips",
                  "paint_curves", "palettes", "scenes", "screens", "sounds", "texts", "window_managers", "workspaces",
                  "worlds"),
    "then": "seed np.random / random with pf_x.seed_for(seed_key or id); mathutils.noise seed 1",
    # the one reset of the one executor; the kc worker was its candidate
    "reference": "exec_reset.py (reset_program; its candidate: the 'kc' worker's reset)",
    "entry_point": "pf_x.clear_program_registries()  (.clear() keeps the prelude's _IFG_COL = pf_x._COL binding)",
    "fallback_until_patch": "getattr(pf_x, 'clear_program_registries', None) or: pf_x._COL.clear(); "
                            "pf_x._LAST_DUP = None; pf_x._CUR_TARGET = None; pf_x._EDIT_STACK.clear()",
}

# ---------------------------------------------------------------------------------------------------------------
# pipeline constants, single source.  Consumers import these; a literal copy elsewhere
# is a drift.
# ---------------------------------------------------------------------------------------------------------------
# runtime profiles (spec 8.3): op -> version, + the GN backend (`gn`) and the edge-op profile (`edge`,
# geofunc_rt/edge_ops.set_profile).  geofunc_rt/runtime.py takes its working copy and its read-only _FROZEN_PROFILES
# from here at import.  Switching an op back to its delegate is a profile edit (the rollback of a runtime op).
PROFILES = {
    "gf-1": {"default": "v0", "fillet": "v1", "bevel": "v0", "chamfer": "v1", "tag": "v1", "gn": "gen-deep",
               "edge": "native", "sweep": "v1", "solid": "v1", "loft": "v1", "shell": "v2", "hole": "v2",
               "lathe": "v1"},
}
DEFAULT_PROFILE = "gf-1"

GF4_SPELL = "gf4"
GF4 = {
    "spell": GF4_SPELL, "profile": DEFAULT_PROFILE,
    "not_admitted": {
        "align": "removed from the language",
        "fit": "removed from the language",
        "aim": "not a gf4 word: mathutils is an L0 value operation -- "
               "Vector(direction).to_track_quat(track, up).to_euler()",
        "coil": "not part of the language",
        "largest": "not part of the language",
        "fill_holes": "not part of the language",
        "nearest": "not part of the language",
        "wave": "not part of the language: write the curve as an explicit gf.bezier of its points "
                "(a math.sin comprehension)",
        "ngon": "a MeshCoder-only value (one meaning per word): the regular polygon is written as "
                "the explicit gf.bezier(points, handles='V', closed=True, resolution=...) of bpy_lib's polygon",
        "tag": "not part of the language: a construct call names its faces with tag= and gf.sel.tag(name) "
               "reads them",
        "inset": "deferred (status D)",
        "minkowski": "deferred (status D)",
        "nurbs": "deferred (status D)",
        "offset": "deferred (status D)",
        "skin": "deferred (status D)",
    },
    "admitted_later": {"hole": "hole@v2 (gf's at= / rotation=, at= a list of entry points)"},
    # words gf4 keeps although their removal was discussed (Blender constructs; wave stayed until
    # the MeshCoder expansion verdict)
    "kept": {"curve_deform": "Blender Curve modifier", "tex": "Blender legacy textures gf.tex.*",
             "twist": "Blender Simple Deform TWIST", "ripple": "Blender Wave modifier",
             "modify": "gf.modify(x, '<TYPE>',...) = every modifier without a word (Corrective Smooth: "
                       "gf.modify(x, 'CORRECTIVE_SMOOTH', factor=, iterations=, scale=); no new word; on a "
                       "MeshCoder curve value (gf.bezier / gf.spiral) CORRECTIVE_SMOOTH is the curve's op "
                       "(iterations a positive int, factor / scale numbers), realised through bpy_lib's "
                       "corrective_smooth by the consumers that take it: gf.loft sections, gf.fill_grid; a sweep "
                       "path / sweep profile / lathe-revolve profile / curve_deform raises, so does a curve op "
                       "written after it (round_corners mode='offset' / subsurf / a second smoothing) -- any other "
                       "TYPE on a curve value raises)"},
    "admitted_pilot": {
        "noise": "gf.displace's GN noise texture (a Tex recipe; seed=k = 4-D noise in object units, G17) -- the one "
                 "spelling of a displacement noise; gf.gn.texture.noise stays the field node of a GN graph (another "
                 "context, condition 4)",
        "scatter": "copies of an item on a surface (GN Distribute Points on Faces -> Instance on Points -> Realize, "
                   "seed= required, G17); the GN chain stays for the forms the word does not take (poisson)",
        "scale_elements": "scale selected faces about their own centres (GN Scale Elements): extrude -> scale box "
                          "modelling at L0",
        "blend": "the SDF smooth union of closed parts (morphological closing of radius r, exact to the voxel; the "
                 "concave seams rounded, convex surface kept) -- fused organic bodies; radius 0 stays "
                 "remesh(assembly(parts), voxel) (one spelling); refusals open / voxels / band",
    },
    # the value-type rule -- one meaning per word, never chosen by
    # the consumer.  geofunc_rt/runtime.value_type_rule() (gf-1 only)
    "value_type": {
        "rule": "one meaning per word: a word's value does not depend on the consumer that reads it",
        "plain": ("circle", "rect", "arc", "ellipse", "place"),     # the plain CAD sketch / GN value, no MeshCoder Spec
        "spline": ("bezier", "spiral"),            # the explicit Blender spline curve object (MeshCoder's Spec)
        "raises": {"arc(closed=True)": "the closed three-point arc is MeshCoder-only: write the explicit gf.bezier",
                   "modify(<curve>, TYPE != 'CORRECTIVE_SMOOTH')": "a curve value takes no other modifier",
                   "CORRECTIVE_SMOOTH curve -> sweep / lathe / curve_deform": "realised only by gf.loft sections / "
                                                                             "gf.fill_grid",
                   "curve op after CORRECTIVE_SMOOTH": "round_corners(mode='offset') / subsurf / a second smoothing "
                                                       "is refused: write it before the smoothing",
                   "bezier(at= / rotation= / scale= not a 3-vector)": "scale= may be one number (expanded, as "
                                                                      "gf.place); the refusal names the keyword"},
        "not_rerouted": "a consumer that needs another meaning is re-spelled to an explicit construction (verified "
                        "A / V4 / gate) or the row is dropped with the reason; gf.bezier consumers are not rerouted",
    },
    # keywords the runtime takes whose admission (the producer condition: a producer emits
    # them, rows exist) is still open -- gf_lint --profile gf-1 reports them (sev report, sub pending_kw)
    "pending_kw": {"bezier": {"local": "the object-frame keyword the MeshCoder port asked for (209 Window gate rows); "
                                       "admitted by the runtime, pending until MeshCoder rows are written with it "
                                       "(0 of its 31,863 texts use it; a sweep path's local=True equals the baked "
                                       "spline, tol_equal)"}},
    # "kw_current" (the deprecated keywords that are CURRENT under gf-1) is DERIVED below WORDS from the one
    # statement in each word's deprecated_kw (`current_in="gf-1"`) -- not a second table
    # keyword forms that are not gf4 (the word stays): the forbidden keyword / required argument of a gf4 call
    "forbidden_kw": {"fillet": ("pct", "group", "invert"),      # fillet@v0's Bevel features belong to bevel
                     "arc": ("closed",)},     # the closed three-point arc is MeshCoder-only (value_type below)
    "forbidden_kw_why": {"fillet": "bevel's keyword at gf4 (fillet is the CAD fillet only)",
                         "arc": "the closed three-point arc is a MeshCoder-only value (write the "
                                "explicit gf.bezier)"},
    "required": {},
    "layers": ("L0", "L1", "L2a", "L2b"),
    "bridges": (),
    # the bevel / fillet split
    "bevel": "bevel = fillet@v0 (Blender Bevel modifier on the MeshCoder / pb island, BEVEL_V0_DEFAULTS: segments 8, "
             "limit ANGLE 30 deg; edges=gf.sel.sharp(a) = ANGLE a; pct= / group= / invert= = BEVEL PERCENT / VGROUP: "
             "words/modifier.bevel_limited); fillet = fillet@v1 (the CAD fillet of edge_ops.py) only",
    # Q54: normative, enforced both ways by standardize -- the spelling rules of the printer /
    # textpipe are the language's, not a style
    "q54": "normative",
}
PROGRAM_NAMES = ("gf", "math", "np", "random", "itertools", "mathutils", "Vector", "Matrix", "Euler", "bmesh")


# ---------------------------------------------------------------------------------------------------------------
# signature parsing (stdlib ast; the signature text is a Python parameter list)
# ---------------------------------------------------------------------------------------------------------------
class Param:
    __slots__ = ("name", "kind", "default", "has_default")

    def __init__(self, name, kind, default, has_default):
        self.name, self.kind, self.default, self.has_default = name, kind, default, has_default

    def __repr__(self):
        d = f"={self.default!r}" if self.has_default else ""
        return f"<{self.kind} {self.name}{d}>"


def _literal(node):
    """Literal value of a default; `math.pi` multiples evaluate to floats; non-literals -> the source text marker."""
    try:
        return _ast.literal_eval(node)
    except ValueError:
        src = _ast.unparse(node)
        if "math.pi" in src:
            import math
            return eval(src, {"math": math})  # noqa: S307  (registry text only, never program text)
        return ("<expr>", src)


def parse_signature(sig: str):
    """'r, h, *, at=(0, 0, 0)' -> [Param]; positional params (before `*`) and keyword options (after it)."""
    fn = _ast.parse(f"def _f({sig}): pass").body[0]
    a = fn.args
    out = []
    pos = list(a.posonlyargs) + list(a.args)
    defs = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for p, d in zip(pos, defs):
        out.append(Param(p.arg, "pos", _literal(d) if d is not None else None, d is not None))
    if a.vararg:
        out.append(Param(a.vararg.arg, "varpos", None, False))
    for p, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append(Param(p.arg, "kw", _literal(d) if d is not None else None, d is not None))
    if a.kwarg:
        out.append(Param(a.kwarg.arg, "varkw", None, False))
    return out


# ---------------------------------------------------------------------------------------------------------------
# word records
# ---------------------------------------------------------------------------------------------------------------
class Word:
    """One registry record (spec section 10)."""

    def __init__(self, name, section, status, stage, signature, *, layer="L0", dims=None, angles=(), returns="Mesh",
                 v0=None, v1=None, sources=(), verify="VB", replaces=(), deprecated_kw=None, pf_alias="none",
                 modes=None, exception=None, features=None, delegate=None, milestone=None, doc="", kind="word",
                 node_inputs=None, hold=None, formal_from=None):
        self.name, self.section, self.status, self.stage = name, section, status, stage
        self.formal_from = formal_from
        self.signature = signature
        self.params = parse_signature(signature) if signature is not None else []
        self.layer, self.dims, self.angle_params = layer, dict(dims or {}), tuple(angles)
        self.returns = returns
        self.versions = {}
        if v0 is not None:
            self.versions["v0"] = dict(v0) if isinstance(v0, dict) else {"semantics": v0}
        if v1 is not None:
            self.versions["v1"] = dict(v1) if isinstance(v1, dict) else {"semantics": v1}
        if node_inputs:
            for v, ni in node_inputs.items():
                self.versions.setdefault(v, {})["node_inputs"] = ni
        self.sources, self.verify_route, self.replaces = tuple(sources), verify, tuple(replaces)
        self.deprecated_kw = dict(deprecated_kw or {})
        self.pf_alias, self.modes, self.exception = pf_alias, dict(modes or {}), exception
        self.features = dict(features or {})
        self.delegate, self.milestone, self.doc, self.kind = delegate, milestone, doc, kind
        self.hold = hold
        for k in list(self.dims) + list(self.angle_params):
            b = k.split("[", 1)[0]          # `csink[1]` = item 1 of a tuple-valued parameter (hole)
            if not any(p.name == b for p in self.params) and b not in self.features and not k.startswith("@"):
                raise ValueError(f"registry: {name}: dims / angles name unknown param {k!r}")

    # -- derived views
    @property
    def positional(self):
        return [p for p in self.params if p.kind == "pos"]

    @property
    def options(self):
        return [p for p in self.params if p.kind == "kw"]

    def param(self, name):
        for p in self.params:
            if p.name == name:
                return p
        return None

    def defaults(self):
        return {p.name: p.default for p in self.params if p.has_default}

    def to_dict(self):
        return {"name": self.name, "section": self.section, "status": self.status, "stage": self.stage,
                "layer": self.layer, "kind": self.kind,
                "signature": self.signature, "returns": self.returns, "dims": self.dims,
                "angle_params": list(self.angle_params), "versions": self.versions, "sources": list(self.sources),
                "verify_route": self.verify_route, "replaces": list(self.replaces),
                "deprecated_kw": self.deprecated_kw, "pf_alias": self.pf_alias, "modes": self.modes,
                "exception": self.exception, "features": {k: list(v) for k, v in self.features.items()},
                "delegate": self.delegate, "milestone": self.milestone, "doc": self.doc, "hold": self.hold,
                "formal_from": self.formal_from}


def _dk(sunset, note, current_in=None):
    """deprecated keyword: forbidden in targets from spelling version `sunset` on (None = allowed until the profile
    round); `note` says where such a row goes meanwhile.  `current_in`: the runtime profile in
    which the keyword is NOT deprecated but an ordinary keyword (the deprecation is scoped to the older profiles)."""
    d = {"sunset": sunset, "note": note}
    if current_in is not None:
        d["current_in"] = current_in
    return d


# delegate records: {"pf": "<pf path>", "map": {gf_param: pf_param | None}, "form": "<pf dispatcher branch>"}
def _D(pf, form=None, **kmap):
    return {"pf": pf, "map": kmap, "form": form}


M11 = "the gf runtime: front end + DAG"
M12 = "lift rules + native words"
M14 = "CAD / organic coverage packs"
PR = "the P track (edge_ops.py)"
DEFER = "deferred (spec 5.13: not admitted in v0.1)"

TAG_FEATURE = ("N", "gf2")

_W = []


def W(*a, **k):
    w = Word(*a, **k)
    _W.append(w)
    return w


# ---- 5.1 2-D profiles (Profile; sketch plane z = 0, counter-clockwise, radians) --------------------------------
W("line", "5.1", "E", "gf1", "p0, p1, *, tag=None", dims={"p0": POINTS, "p1": POINTS}, returns="Profile",
  v0="GN Curve Line from (p0, 0) to (p1, 0)", verify="VA", replaces=("pf.shape.line",), pf_alias="same",
  delegate=_D("pf.shape.line"), features={"tag": TAG_FEATURE})
W("arc", "5.1", "E", "gf1", "r, start, sweep, *, at=(0, 0), closed=False, tag=None", dims={"r": LENGTH, "at": POINTS},
  angles=("start", "sweep"), returns="Profile",
  v0="GN Curve Arc (RADIUS mode), resolution ceil(|sweep| / 2pi * 64) clamped to [MIN_ARC_RES, 64]; centre-form "
     "only. MC three-point arc has no centre-form Spec yet: the gf runtime extends the v0 dual-value Spec "
     "recording to the centre form (every MC row V4-verified); rows that fail keep gf.v0.arc (spec 3, 11.1). gf-1: "
     "no dual Spec, closed= is not gf4 (the closed three-point arc raises)",
  verify="VA",
  replaces=("pf.shape.arc(r, start, sweep)",), pf_alias="none", delegate=_D("pf.shape.arc", form="centre",
  r="radius", start="start_angle", sweep="sweep_angle", at="at"),
  features={"tag": TAG_FEATURE, "closed": ("N", "gf3")})
W("circle", "5.1", "E", "gf1", "r, *, at=(0, 0), segments=64, tag=None",
  dims={"r": LENGTH, "at": POINTS, "segments": COUNT},
  returns="Profile", v0="GN Curve Circle (64 or segments=); 2-D only; also records the MC Spec a MC island "
  "consumer realises as Blender's 4-point Bezier circle (spec 3 dual value) -- not under gf-1 (GF4 value_type, one "
  "meaning: the GN circle only; MeshCoder's circle is the explicit gf.bezier)", verify="VA",
  replaces=("pf.shape.circle(r, at=(x, y))", "resolution= -> segments="), pf_alias="none",
  delegate=_D("pf.shape.circle", form="2d", r="radius", at="at", segments="resolution"), features={"tag": TAG_FEATURE})
W("rect", "5.1", "E", "gf1", "w, h, *, at=(0, 0), radius=0, angle=0, closed=True, tag=None",
  dims={"w": LENGTH, "h": LENGTH, "at": POINTS, "radius": LENGTH}, angles=("angle",), returns="Profile",
  v0="pure expansion line + arc; radius 0 -> polygon of 4 corners. MC rect (Spec, create_rectangle res 24) is "
     "another implementation: kept as gf.v0.rect until the gf runtime's Spec record covers rect (target: the gf.v0 "
     "bridge < 1 % of epoch tokens, 1.19 % measured before the dual values). gf-1: no dual Spec behind any rect "
     "(closed=False = the open GN polyline only)",
  verify="VA",
  replaces=("pf.shape.rounded_rect(w, h, r)",), pf_alias="none",
  delegate=_D("pf.shape.rounded_rect", w="width", h="depth", radius="radius", at="at"),
  features={"tag": TAG_FEATURE, "angle": ("E", "gf2"), "closed": ("N", "gf3")})
W("polygon", "5.1", "E", "gf1", "points, *, tag=None", dims={"points": POINTS}, returns="Profile",
  v0="closed polyline = list of line", verify="VA",
  replaces=("pf.shape.polygon",), pf_alias="same", delegate=_D("pf.shape.polygon"), features={"tag": TAG_FEATURE})
W("ngon", "5.1", "E", "gf1", "n, r=1, *, at=(0, 0), angle=0", dims={"n": COUNT, "r": LENGTH, "at": POINTS},
  angles=("angle",), returns="Profile", v0="regular polygon, first vertex at (0, r); the MC 3-D at / rotation / "
  "scale -> place(ngon(...),...) (Class B)", verify="VB", replaces=("pf.shape.ngon",), pf_alias="none",
  delegate=_D("pf.shape.ngon", n="sides", r="radius"), features={"at": ("N", "gf2"), "angle": ("N", "gf2")})
W("superellipse", "5.1", "E", "gf1", "w, h, *, exponent=2.6, segments=48, at=(0, 0), tag=None",
  dims={"w": LENGTH, "h": LENGTH, "at": POINTS, "exponent": RATIO, "segments": COUNT}, returns="Profile",
  v0="closed polygon of `segments` corners", verify="VA",
  replaces=("pf.shape.superellipse",), pf_alias="same", delegate=_D("pf.shape.superellipse"),
  features={"tag": TAG_FEATURE})
W("ellipse", "5.1", "N", "gf3", "rx, ry, *, at=(0, 0), angle=0, start=None, sweep=None, tag=None",
  dims={"rx": LENGTH, "ry": LENGTH, "at": POINTS}, angles=("angle", "start", "sweep"), returns="Profile",
  v1="parametric point list (PY); absorbs MC oval (the plain call also records the MeshCoder Spec('oval') "
     "cad_curve.mc_oval_dual gives, a dual value its MC consumers realise;", verify="VC",
  replaces=("pf.shape.oval",), milestone=M14 + " -- done", features={"tag": TAG_FEATURE})
W("spline", "5.1", "N", "gf3", "points, *, closed=False, start_tangent=None, end_tangent=None, param='centripetal', "
  "span=None, tag=None",
  dims={"points": POINTS, "start_tangent": POINTS, "end_tangent": POINTS, "span": RATIO}, returns="Profile",
  v1="cubic interpolating spline, periodic when closed; exact Bezier segments (PY -> GN); 3-D points return a "
     "Path. param: 'centripetal' (Onshape skFitSpline, default) | 'chord' (CadQuery spline = OCC "
     "GeomAPI_Interpolate chord-length parameters); each probed against its source kernel. Approximating splines "
     "and Fusion's exact NURBS are not this word (nurbs, deferred). span=(a, b) = the piece between two normalised "
     "parameters (exact de Casteljau subdivision; closed splines wrap when a > b); start / end tangents are "
     "lengths (canon1 scales them); 3-D points: the recorder types the value Path (runtime._vtype)",
  
  verify="VC", milestone=M14 + " -- done",
  features={"tag": TAG_FEATURE, "span": ("N", "gf3")})
W("text", "5.1", "N", "gf3", "s, size, *, at=(0, 0), angle=0, font='bfont', align='center', tag=None",
  dims={"size": LENGTH, "at": POINTS}, angles=("angle",), returns="Profile",
  v1="String to Curves -> Realize Instances -> Set Spline Resolution: the glyph outlines as a Profile (the "
     "consumer fills them); font by hash; glyph probe first. the pen origin `at` and the baseline direction "
     "`angle` = one Transform Geometry after Set Spline Resolution (translation (at, 0), rotation (0, 0, angle); "
     "only when either is not its default)",
  verify="VP",
  milestone=M14 + " -- done",
  features={"tag": TAG_FEATURE, "at": ("N", "gf3"), "angle": ("N", "gf3")})
W("round_corners", "5.1", "E", "gf1", "curve, r, *, segments=8, mode='radius'",
  dims={"r": LENGTH, "segments": COUNT}, returns="Profile",
  v0="mode='offset': MC curve bevel = vertex Bevel modifier on the curve mesh; mode='radius': GN Fillet Curve "
     "(POLY)",
  verify="VA", replaces=("pf.shape.bevel(curve, w, n)",), pf_alias="none",
  modes={"offset": ["segments"], "radius": ["segments"]},
  delegate=_D("pf.shape.bevel", form="curve", curve="x", r="width", segments="segments"),
  features={"mode='radius'": ("E", "gf2")})
W("offset2d", "5.1", "N", "gf3", "profile, d, *, join='round', d2=None", dims={"d": LENGTH, "d2": LENGTH},
  returns="Profile",
  v1="2-D offset, exact on lines / arcs (PY). Closed profile: grown by d (negative shrinks), d2 unused. OPEN profile "
     "(Onshape THIN extrudes): the closed band from offset d on the left to d2 on the right (None = one-sided "
     "= 0), butt ends; sides by the profile's direction (spec 12 Q2)",
  verify="VC",
  milestone=M14 + " -- done", features={"open profile": ("N", "gf3")})
W("wave", "5.1", "X", "gf1", "length=1, frequency=2, altitude=1, shift=0, angle=0.0",
  dims={"length": LENGTH, "frequency": INV_LENGTH, "altitude": LENGTH, "shift": RATIO}, angles=("angle",),
  returns="Profile", v0="MC wave CURVE Spec; positional dimensions with the v0 defaults (1, 2, 1, 0, 0.0): a "
  "skipped middle one is written out, trailing ones stay omitted (spec writes no defaults: spec question)", verify="VA", replaces=("pf.shape.wave",),
  pf_alias="same", exception="single source (MeshCoder); expanded to spline / points where exact",
  delegate=_D("pf.shape.wave"))
W("nurbs", "5.1", "D", None, "points, *, weights=None, knots=None, degree=3", dims={"points": POINTS},
  returns="Profile", v1="rational B-spline, exact PY evaluation (chord <= 1e-4 adaptive); no fitting",
  verify="VC", milestone=DEFER)

# ---- 5.2 3-D paths ------------------------------------------------------------------------------------------------
W("bezier", "5.2", "E", "gf1", "points, *, handles='V', radius=None, closed=False, resolution=None, at=None, "
  "rotation=None, scale=None, local=False, offset=None",
  dims={"points": POINTS, "resolution": COUNT, "at": POINTS, "scale": RATIO, "offset": LENGTH}, angles=("rotation",),
  returns="Path", v0="MC Bezier curve Spec; handles 'V' / 'auto' / explicit. omitted = bpy_lib's length-derived "
  "count); at= / rotation= / scale= = the curve object's transform in the text frame (the points are then "
  "object-local: a bevel profile follows the path OBJECT's frame); local=True = that object frame with the "
  "identity text-frame transform (MeshCoder's Z-up -> Y-up turn on the object; never dropped as a no-op: it is not "
  "the baked spline); none of the four = the spline baked into world points; offset= = curveData.offset",
  verify="VA", replaces=("pf.shape.bezier",),
  deprecated_kw={"center": _dk("gf1", "row kept as gf.v0.bezier")}, pf_alias="same", delegate=_D("pf.shape.bezier"),
  features={"resolution": ("N", "gf4"), "at": ("N", "gf4"), "rotation": ("N", "gf4"), "scale": ("N", "gf4"),
            "local": ("N", "gf4"), "offset": ("N", "gf4")})
W("qbezier", "5.2", "N", "gf1", "p0, p1, p2, *, segments=12", dims={"p0": POINTS, "p1": POINTS, "p2": POINTS,
  "segments": COUNT}, returns="Path",
  v0="GN Quadratic Bezier (resolution = segments, explicit;",
  verify="VB", replaces=("pf.shape.tube_bezier (path)",),
  pf_alias="none", delegate=_D("pf.nodes.geo.curve_quadratic_bezier", p0="start", p1="middle", p2="end",
                               segments="resolution"),
  node_inputs={"v0": {"GeometryNodeCurveQuadraticBezier": {"Resolution": "segments"}}})
W("helix", "5.2", "N", "gf3", "r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), "
  "rotation=(0, 0, 0)", dims={"r": LENGTH, "pitch": LENGTH, "turns": RATIO, "r_end": LENGTH, "segments": COUNT,
  "at": POINTS}, angles=("rotation",), returns="Path",
  v1="GN Curve Spiral, Reverse = not lefthand; OCC conformance case first", verify="VP", replaces=("pf.shape.spiral",),
  milestone=M14 + " -- done")
W("spiral", "5.2", "E", "gf1", "r=0.5, dz=0.5, turns=5, *, direction='COUNTER_CLOCKWISE', at=(0, 0, 0), "
  "rotation=(0, 0, 0)", dims={"r": LENGTH, "dz": LENGTH, "turns": RATIO, "at": POINTS}, angles=("rotation",),
  returns="Path", v0="MC spiral Spec; retires into helix (Class B)",
  verify="VA", replaces=("pf.shape.spiral(radius=, dif_z=)",),
  pf_alias="rename", delegate=_D("pf.shape.spiral", r="radius", dz="dif_z", turns="turns", direction="direction",
                                 at="at", rotation="rotation"))

# ---- 5.3 profile -> shape --------------------------------------------------------------------------------------
W("solid", "5.3", "E", "gf1", "profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, "
  "twist_angle=0, join='round', tag=None", dims={"profiles": VALUE, "depth": LENGTH, "base": LENGTH, "at": POINTS},
  angles=("rotation", "draft", "twist_angle"),
  v0="Fill Curve (N-gons) -> Extrude Mesh -> Transform; WELD 2e-4",
  verify="VA", replaces=("pf.shape.solid", "pf.shape.prism(face(S), d)"),
  deprecated_kw={"mode": _dk("gf1", "row kept as gf.v0.solid")}, pf_alias="same", delegate=_D("pf.shape.solid"),
  features={"tag": TAG_FEATURE, "draft": ("N", "gf3"), "twist_angle": ("N", "gf3"), "join": ("N", "gf3")})
_LATHE_W = W("lathe", "5.3", "E", "gf1", "profile, *, angle=2 * math.pi, axis='Z', radius=None, at=(0, 0, 0), "
  "rotation=(0, 0, 0), segments=64, tag=None",
  dims={"profile": POINTS, "radius": LENGTH, "at": POINTS, "segments": COUNT},
  angles=("angle", "rotation"),
  v0="radius R defaults to r_max and matters when angle != 2pi; a MC curve profile -> MC bezier_rotation;",
  v1="v0 + ORIENTATION NORMALISED (LATHE_V1 below)",
  verify="VB",
  replaces=("pf.shape.lathe(points, angle=deg)", "pf.shape.revolve (CAD, MC)"),
  deprecated_kw={"radius": _dk(None, "kept while angle != 2pi (v0 geometry depends on R); sunset at the profile round",
                                current_in=DEFAULT_PROFILE)}, pf_alias="none",
  delegate=_D("pf.shape.lathe", profile="points", angle="angle(deg)", radius="radius", segments="resolution"),
  features={"tag": TAG_FEATURE, "axis": ("N", "gf2"), "at": ("E", "gf1"), "rotation": ("E", "gf1"),
            "pieces": ("N", "gf2")})
LATHE_V1 = {
    "semantics": ("v0's lathe -- every route (points, pieces, MeshCoder curve), check, keyword and placement "
                  "exactly as v0 -- with its faces turned OUTWARD whatever the profile's point order (v0 follows the "
                  "order: a counter-clockwise (r, z) profile comes out inside out, signed volume -0.27 in a probe, "
                  "and EXACT gf.cut ignores such a tool).  After v0's placement ONE Flip Faces whose selection is one GN "
                  "test on the result: 3 x signed volume = Attribute Statistic (FACE, FLOAT) Sum of ((Position - bbox "
                  "centre) . Normal) x Face Area < -3 x LATHE_V1_TOL x |bbox max - bbox min|^3 AND the result is "
                  "closed (Attribute Statistic (EDGE) Max of Edge Neighbors' Face Count not in {0, 2} < 0.5).  Left as "
                  "v0: a MeshCoder curve profile (a sheet), an (r, z) point profile whose shoelace area is <= "
                  "LATHE_V1_FLAT x extent^2 (lobes that cancel), a result with an open or non-manifold edge.  A "
                  "clockwise profile (outward under v0) gets the same faces as under v0.  The test is ONE node group "
                  "(LATHE_V1_TREE, built once per program by bpy, found by name and its version stamp) and each call "
                  "adds one Group node: inline nodes per call made rows with 20+ lathes 5-21x slower (version a)."),
    "node_inputs": {
        "GeometryNodeGroup": {"props": {"node_tree": "<.gf_lathe_v1_outward lathe_v1-2026-11-09b>"},
                              "inputs": {"Geometry": "<v0 result>"}, "output": "Geometry"},
        "(inside the group) GeometryNodeBoundBox": {"props": {}, "inputs": {"Geometry": "<group input>"}},
        "(inside the group) GeometryNodeInputNormal": {"props": {"legacy_corner_normals": False}},
        "(inside the group) ShaderNodeVectorMath (centre, rel, dot, diag)": {
            "props": {"operation": "ADD -> SCALE 0.5 (centre); SUBTRACT (Position - centre); DOT_PRODUCT (rel, "
                                   "Normal); SUBTRACT -> LENGTH (max - min)"}},
        "(inside the group) ShaderNodeMath (term, bar)": {"props": {"operation": "MULTIPLY (dot x Face Area); POWER (diag, 3) -> "
                                                              "MULTIPLY (-3 x LATHE_V1_TOL)", "use_clamp": False}},
        "(inside the group) GeometryNodeAttributeStatistic (volume)": {"props": {"domain": "FACE", "data_type": "FLOAT"},
                                                    "inputs": {"Geometry": "<group input>", "Selection": True,
                                                               "Attribute": "<term>"}, "output": "Sum"},
        "(inside the group) GeometryNodeAttributeStatistic (open edges)": {"props": {"domain": "EDGE", "data_type": "FLOAT"},
                                                        "inputs": {"Geometry": "<group input>", "Selection": True,
                                                                   "Attribute": "<Face Count != 0 AND != 2>"},
                                                        "output": "Max"},
        "(inside the group) FunctionNodeCompare": {"props": {"data_type": "FLOAT | INT", "operation": "LESS_THAN (volume < bar; open "
                                                                                 "max < 0.5) | NOT_EQUAL (Face Count "
                                                                                 "vs 0 / 2)", "mode": "ELEMENT"}},
        "(inside the group) FunctionNodeBooleanMath": {"props": {"operation": "AND"}},
        "(inside the group) GeometryNodeFlipFaces": {"props": {}, "inputs": {"Mesh": "<group input>",
                                                                     "Selection": "<the test>"}}},
    "constants": {"LATHE_V1_TOL": 1e-9, "LATHE_V1_FLAT": 1e-9},
    "module": RUNTIME_PKG + ".gf_ns (lathe_v1, _lathe_outward, _lathe_v1_build / _lathe_v1_tree, _lathe_flat_points)",
    "module_version": "lathe_v1-2026-11-09b",
    "since": "", "verify": "VB",
    "probe": "a measurement of the prototype + this lowering"}
_LATHE_W.versions["v1"] = dict(LATHE_V1)
W("sweep", "5.3", "E", "gf1", "path, profile, *, caps=False, frame=None, tilt=0, radius=None, corner=None, tag=None",
  dims={"path": VALUE, "profile": VALUE, "radius": LENGTH}, angles=("tilt",),
  v0="GN Curve to Mesh or MC bevel-object sweep when the path / profile is a MC Spec; caps also takes 'start' / "
     "'end' (MC one-sided caps)",
  verify="VA",
  replaces=("pf.shape.sweep(curve, profile, fill_caps=)",), pf_alias="none",
  delegate=_D("pf.shape.sweep", path="curve", profile="profile", caps="fill_caps"),
  features={"tag": TAG_FEATURE, "radius": ("N", "gf2"), "frame": ("N", "gf3"), "tilt": ("N", "gf3"),
            "corner": ("N", "gf3")})
W("tube", "5.3", "E", "gf1", "path, r=None, *, segments=16, caps=True, closed=False, samples=12, interp='catmull_rom', "
  "corner='fillet', corner_radius=0, corner_segments=8, profile=None, up=(0, 0, 1), tag=None",
  dims={"path": POINTS, "r": LENGTH, "segments": COUNT, "samples": COUNT, "corner_radius": LENGTH,
        "corner_segments": COUNT, "profile": POINTS},
  v0="the point list is NOT a polyline unless interp='linear'", 
  verify="VA", replaces=("pf.shape.tube(points, r, spline=, resolution=, fill_caps=)",),
  pf_alias="none", delegate=_D("pf.shape.tube", form="path", path="points", r="radius", segments="resolution",
                               caps="fill_caps", closed="closed", samples="samples", interp="spline",
                               corner="corner", corner_radius="corner_radius", corner_segments="corner_segments",
                               profile="profile", up="up"),
  features={"tag": TAG_FEATURE, "r=fn / list": ("N", "gf2"), "r omitted (profile=)": ("N", "gf3")})
W("loft", "5.3", "E", "gf1", "sections, *, caps=False, smooth=False, samples=8, cuts=0, smoothness=0, shape=0, "
  "twist=0, interp='SURFACE', profile_shape='SMOOTH', flip=False, ruled=False, spine=None, tag=None",
  dims={"sections": VALUE, "samples": COUNT, "cuts": COUNT, "smoothness": RATIO, "shape": RATIO, "twist": COUNT,
        "spine": POINTS},
  v0="one v0 function, two semantics: smooth=True / samples = OCC smooth B-spline loft; cuts / smoothness / shape "
     "/ twist / interp / profile_shape / flip = MC bridge_edge_loops replay",
  verify="VA",
  replaces=("pf.shape.loft(fill_caps=)",), pf_alias="none",
  modes={"bridge": ["cuts", "smoothness", "shape", "twist", "interp", "profile_shape", "flip"],
         "smooth": ["smooth", "samples"]},
  delegate=_D("pf.shape.loft", sections="sections", caps="fill_caps", smooth="smooth", samples="samples",
              cuts="cuts", smoothness="smoothness", shape="shape", twist="twist", interp="interp",
              profile_shape="profile_shape", flip="flip"),
  features={"tag": TAG_FEATURE, "resampling": ("N", "gf3"), "ruled": ("N", "gf2"), "spine": ("N", "gf3")})
W("coil", "5.3", "N", "gf3", "profile, r, pitch, turns, *, growth=1, segments=32, lefthand=False, caps=False, "
  "at=(0, 0, 0), rotation=(0, 0, 0), tag=None",
  dims={"profile": POINTS, "r": LENGTH, "pitch": LENGTH, "turns": RATIO, "growth": RATIO, "segments": COUNT,
        "at": POINTS}, angles=("rotation",),
  v1="the self-similar growth sweep of a meridian profile about +Z: s = growth ** u, rho = r s, z = pitch (s - 1) / "
     "ln(growth), section x s about the apex (Raup); growth 1 = a screw sweep; island from the formula "
     "(words/organic.py)",
  verify="VP",
  milestone=M14 + " -- done", features={"tag": TAG_FEATURE})
W("fill", "5.3", "E", "gf1", "profile, *, mode='ngon', tag=None", dims={"profile": VALUE},
  v0="planar profile: GN Fill Curve N-gons after join / weld;",
  verify="VB", replaces=("pf.shape.face(segments)",),
  pf_alias="none", delegate=_D("pf.shape.face", profile="segments"), modes={"ngon": [], "tris": []},
  features={"tag": TAG_FEATURE, "3-D loop": ("N", "gf2")})
W("fill_grid", "5.3", "E", "gf1", "loop, *, span=None, tag=None", dims={"loop": VALUE, "span": COUNT},
  v0="MC grid fill; MC fill(c, thickness=t) -> thicken(fill_grid(c), t) (Class B)",
  verify="VA", replaces=("pf.shape.fill (MC)",), pf_alias="none",
  delegate=_D("pf.shape.fill", loop="curve"), features={"tag": TAG_FEATURE, "span": ("N", "gf2")})
_HOLE_W = W("hole", "5.3", "N", "gf3", "body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, "
  "csink=None, tip=None", dims={"d": LENGTH, "depth": LENGTH, "at": POINTS, "cbore": LENGTH, "csink": LENGTH},
  angles=("rotation", "tip", "csink[1]"), v1="hole feature: lathe section + cut (PY); depth None = through", verify="VC",
  milestone=M14 + " -- done;")
# hole@v2: its text = geofunc_rt/words/cad_shell.py SEMANTICS_V2 / NODE_INPUTS_V2 (a development test
# binds them); gf-1 runs it (PROFILES)
HOLE_V2 = {
    "semantics": ("PY expansion: cut(body, [place(lathe(section, segments=64), at=p, rotation=rotation) for p in "
                  "at]) in ONE boolean; the frame (at, rotation) drills along its local -Z; at = a point or a list "
                  "of entry points; section = core d / 2 to depth (None: through, per entry point past the body's "
                  "far side along the axis and past the head + THROUGH_MARGIN x diagonal), cbore=(D, h), csink=(D, "
                  "angle) or D (angle pi / 2), tip = drill-point included angle (None: flat; ignored when "
                  "through); the section starts ENTRY_MARGIN x d ABOVE the entry where that space is free of the "
                  "body (the core / counterbore wall straight up, the countersink cone up its slope: no tool face "
                  "coplanar with the face the hole starts on; a probe of 2 x (1 + ENTRY_PROBE) points; the hole's "
                  "region never grows; Every program: each tool carries the lathe twin's labels with the circle "
                  "axes turned by rotation; the cut is pf.shape.cut at call time (the boolean twin in an edge "
                  "program)."),
    "node_inputs": {"cad.lathe": {"points": "<hole_section: (r, -z)>", "angle": 360.0, "resolution": 64,
                                     "radius": None},
                    "cad.transform": {"translation": "<each entry point of at>",
                                         "rotation": "<rotation (XYZ Euler)>", "scale": (1.0, 1.0, 1.0)},
                    "pf.shape.cut": {"solver": "EXACT", "tools": "<one placed tool per entry point>"},
                    "constants": {"THROUGH_MARGIN": 0.01, "CSINK_ANGLE": _math.pi / 2, "ENTRY_MARGIN": 0.01,
                                  "ENTRY_PROBE": 8}},
    "module": RUNTIME_PKG + ".words.cad_shell", "module_version": "gf_cad_shell-2026-11-08a",
    "since": "", "verify": "VC",
    "probe": "the implementation's checks"}
_HOLE_W.versions["v2"] = dict(HOLE_V2)

# ---- 5.4 primitives -----------------------------------------------------------------------------------------------
_PRIM_DIMS = {"at": POINTS, "scale": SCALE}
W("box", "5.4", "E", "gf1", "size, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), tag=None",
  dims=dict(_PRIM_DIMS, size=SIZE), angles=("rotation",),
  v0="bevel=(w, n): MC island on the canonical primitive", verify="VA",
  replaces=("pf.shape.box", "part('cube')"),
  deprecated_kw={"bevel": _dk("gf2", "a row BV cannot lift keeps gf.v0.box(..., bevel=) in the K bridge, spec 11.1)"),
                 "vertices_x": _dk("gf1", "row kept as gf.v0.box"), "vertices_y": _dk("gf1", "row kept as gf.v0.box"),
                 "vertices_z": _dk("gf1", "row kept as gf.v0.box")},
  pf_alias="same", delegate=_D("pf.shape.box"), features={"tag": TAG_FEATURE})
W("cylinder", "5.4", "E", "gf1", "r, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, "
  "segments=64, tag=None", dims=dict(_PRIM_DIMS, r=SIZE, h=SIZE, segments=COUNT, along=POINTS),
  angles=("rotation",),
  v0="GN Mesh Cylinder centred on Z;",
  
  verify="VA", replaces=("pf.shape.cylinder(vertices=)", "pf.shape.tube(start, end, r)", "part('cylinder')"),
  deprecated_kw={"bevel": _dk("gf2", "K: gf.v0.<word>(..., bevel=))"), "side_segments": _dk("gf1", "row kept as gf.v0.cylinder")},
  pf_alias="rename", modes={"h": ["h"], "along": ["along"]},
  delegate=_D("pf.shape.cylinder", r="radius", h="depth", segments="vertices", at="at", rotation="rotation",
              scale="scale"), features={"along": ("N", "gf1"), "tag": TAG_FEATURE})
W("cone", "5.4", "E", "gf1", "r1, r2, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), "
  "along=None, segments=64, tag=None", dims=dict(_PRIM_DIMS, r1=SIZE, r2=SIZE, h=SIZE, segments=COUNT,
                                                along=POINTS), angles=("rotation",),
  v0="GN Cone, base at `at`",
  verify="VA",
  replaces=("pf.shape.cone(vertices=)",), deprecated_kw={"bevel": _dk("gf2", "K: gf.v0.<word>(..., bevel=))")},
  pf_alias="rename", delegate=_D("pf.shape.cone", r1="radius_bottom", r2="radius_top", h="depth",
                                 segments="vertices", at="at", rotation="rotation", scale="scale"),
  features={"along": ("N", "gf2"), "tag": TAG_FEATURE})
W("sphere", "5.4", "E", "gf1", "r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=32, rings=16, "
  "tag=None", dims=dict(_PRIM_DIMS, r=SIZE, segments=COUNT, rings=COUNT), angles=("rotation",),
  v0="GN UV Sphere (face order stable across evaluations)", verify="VA", replaces=("pf.shape.sphere", "part('uv_sphere')"),
  deprecated_kw={"bevel": _dk("gf2", "K: gf.v0.<word>(..., bevel=))")}, pf_alias="same", delegate=_D("pf.shape.sphere"),
  features={"tag": TAG_FEATURE})
W("icosphere", "5.4", "N", "gf2", "r, *, subdivisions=2, at=(0, 0, 0), tag=None", dims={"r": LENGTH,
  "subdivisions": COUNT, "at": POINTS}, v1="GN Ico Sphere", 
  verify="VB", replaces=("part('ico_sphere')", "ops ico_sphere"), milestone=M12, features={"tag": TAG_FEATURE})
W("torus", "5.4", "E", "gf1", "R, r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=48, rings=12, "
  "tag=None", dims=dict(_PRIM_DIMS, R=SIZE, r=SIZE, segments=COUNT, rings=COUNT), angles=("rotation",),
  v0="two circles -> Curve to Mesh; absorbs pf.shape.ring (segments=32, rings=10)",
  verify="VA",
  replaces=("pf.shape.torus(major_segments=, minor_segments=)", "pf.shape.ring"), pf_alias="rename",
  delegate=_D("pf.shape.torus", R="major_radius", r="minor_radius", segments="major_segments",
              rings="minor_segments", at="at", rotation="rotation", scale="scale"), features={"tag": TAG_FEATURE})
W("grid", "5.4", "N", "gf2", "size, nu, nv, *, at=(0, 0, 0), rotation=(0, 0, 0), tag=None", dims={"size": SIZE,
  "nu": COUNT, "nv": COUNT, "at": POINTS}, angles=("rotation",), v1="GN Mesh Grid",
  verify="VB", replaces=("part('grid')",), milestone=M12,
  features={"tag": TAG_FEATURE})
W("mesh", "5.4", "E", "gf1", "V, F, *, edges=None, tag=None", dims={"V": POINTS, "F": COUNT, "edges": COUNT},
  v0="explicit mesh: from_pydata, no merge;",
  verify="VA",
  replaces=("pf.shape.mesh", "pb mesh_object(V, F) wrapper", "from_pydata(V, E, [])"),
  pf_alias="rename", delegate=_D("pf.shape.mesh"), features={"tag": TAG_FEATURE, "edges": ("N", "gf2")})

W("circle_ring", "5.4", "N", "gf3", "r, *, segments=32, at=(0, 0, 0)",
  dims={"r": LENGTH, "segments": COUNT, "at": POINTS}, returns="Mesh",
  v1="the bpy circle ring (fill NOTHING): bmesh.ops.create_circle(cap_ends=False, segments, radius r, matrix "
     "Translation(at)) -> mesh -> value; vertex 0 at at + (0, r, 0), counter-clockwise, edges (1, 0) ... (0, n - 1), "
     "no face; an edge-only intermediate (words/points.py; the versions['v1'] record is the module's)",
  verify="VA",
  replaces=("bpy.ops.mesh.primitive_circle_add(vertices=n, radius=r, fill_type='NOTHING', location=at) "
            "(+ transform_apply)", "pf.x / gf.ops.primitives.mesh.mesh_circle(fill_type='NOTHING')"),
  milestone="registry ")

# ---- 5.5 placement, combination, repetition ----------------------------------------------------------------------
W("place", "5.5", "E", "gf1", "x, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), matrix=None",
  dims={"x": VALUE, "at": POINTS, "scale": RATIO}, angles=("rotation",),
  v0="scale, then rotate (XYZ Euler), then translate; exact quarter turns. Placing a FRESH 2-D Profile (gf.circle "
     "without at, gf.ngon) yields a MC Spec in v0: gf_ns replays the MC 3-D constructor (spec 3, 11.1 "
     "place(circle) rewrite), which a later MC consumer realises on the island route; any other MC Spec raises.",
  
  verify="VA", replaces=("pf.shape.place(translation=)",), pf_alias="rename",
  delegate=_D("pf.shape.place", x="geom", at="translation", rotation="rotation", scale="scale"),
  features={"matrix": ("N", "gf2")})
W("assembly", "5.5", "E", "gf1", "parts", dims={"parts": VALUE},
  v0="GN Join", verify="VA", replaces=("pf.shape.assembly",), pf_alias="same",
  delegate=_D("pf.shape.assembly"))
W("union", "5.5", "E", "gf1", "parts, *, self_intersection=False, hole_tolerant=False", dims={"parts": VALUE},
  v0="GN Mesh Boolean UNION, EXACT",
  v1="EXACT + directed / open-edge retries + deterministic MANIFOLD fallback + operand snapping",
  verify="VA",
  replaces=("pf.shape.union",), pf_alias="same", delegate=_D("pf.shape.union"),
  features={"self_intersection": ("N", "gf3"), "hole_tolerant": ("N", "gf3")})
W("cut", "5.5", "E", "gf1", "body, tools, *, self_intersection=False, hole_tolerant=False",
  dims={"body": VALUE, "tools": VALUE},
  v0="GN Mesh Boolean DIFFERENCE, each tool on the multi-input socket; solver='FLOAT' (MC) stays v0 (gf.v0.cut, "
     "non-deterministic, spec 8.1)", verify="VA", replaces=("pf.shape.cut",),
  deprecated_kw={"solver": _dk("gf1", "kept as gf.v0.cut(..., solver='FLOAT')")}, pf_alias="same", delegate=_D("pf.shape.cut"),
  features={"self_intersection": ("N", "gf3"), "hole_tolerant": ("N", "gf3")})
W("intersect", "5.5", "E", "gf1", "parts, *, self_intersection=False, hole_tolerant=False", dims={"parts": VALUE},
  v0="GN Mesh Boolean INTERSECT, EXACT",
  verify="VA",
  replaces=("pf.shape.intersect",), pf_alias="same", delegate=_D("pf.shape.intersect"),
  features={"self_intersection": ("N", "gf3"), "hole_tolerant": ("N", "gf3")})
W("hull", "5.5", "E", "gf1", "parts", dims={"parts": VALUE}, v0="GN Convex Hull of the joined parts",
  verify="VA", replaces=("pf.shape.hull",),
  pf_alias="same", delegate=_D("pf.shape.hull"))
W("weld", "5.5", "E", "gf1", "x, distance=1e-6", dims={"x": VALUE, "distance": LENGTH},
  v0="Merge by Distance, default 1e-6", v1="relative to the bbox diagonal (profile round)",
  verify="VA",
  replaces=("pf.shape.weld",), pf_alias="same", delegate=_D("pf.shape.weld"))
W("flip", "5.5", "E", "gf1", "x", dims={"x": VALUE}, v0="GN Flip Faces",
  verify="VA", replaces=("pf.shape.flip",),
  pf_alias="same", delegate=_D("pf.shape.flip"))
W("mirror", "5.5", "N", "gf2", "x, *, plane='X', keep=True, merge=None", dims={"x": VALUE, "merge": LENGTH},
  v0="runtime.mirror_v0 evaluates the namespace's own gf.flip(gf.place(...))); keep=True: the MIRROR modifier "
     "island (rows lifted from the modifier; spec 8.3 merged-word exception; spec 12 Q29 / Q32)",
  v1="true reflection: Transform(-1) -> Flip Faces (-> Join); merge = seam Merge by Distance",
  verify="VB",
  replaces=("flip(place(x, scale=(-1, 1, 1)))", "MIRROR modifier"), milestone=M12)
W("array", "5.5", "E", "gf1", "x, count, step", dims={"x": VALUE, "count": COUNT, "step": POINTS},
  v0="linear array: copy i translated by i * step",
  verify="VA",
  replaces=("pf.shape.array(x, n, delta=)",), pf_alias="rename",
  delegate=_D("pf.shape.array", x="instance", count="count", step="delta"))
W("polar", "5.5", "N", "gf3", "x, count, *, axis='Z', angle=2 * math.pi, center=(0, 0, 0)",
  dims={"x": VALUE, "count": COUNT, "center": POINTS}, angles=("angle",), returns="Group",
  v1="equal-angle copies about an axis; axis = 'X' / 'Y' / 'Z' (optionally signed, '-Z') or a direction (x, y, z) "
     "(not scaled by canon1); a list in = the flat list of copies out (a Profile stays a Profile: runtime._vtype), "
     "a single value = their Join",
  verify="VC",
  milestone=M14 + " -- done")
W("instances", "5.5", "E", "gf1", "item, *, at=None, path=None, rotation=(0, 0, 0), scale=(1, 1, 1)",
  dims={"item": VALUE, "at": POINTS, "scale": RATIO}, angles=("rotation",),
  v0="GN Instance on Points + Realize (.instances(points, instance));",
  verify="VA", replaces=("pf.shape.instances(points, inst)",),
  pf_alias="rename", delegate=_D("pf.shape.instances", item="instance", at="points", rotation="rotation",
                                 scale="scale"), features={"path": ("N", "gf2")})
# wired (geofunc_rt/words/points.py).  seed is KEYWORD-ONLY and required (was a 4th
# positional: G17 and gf_lint read `seed=`, like gf.noise(seed=)); the word had no implementation and no row
W("scatter", "5.5", "N", "gf3", "surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal'",
  dims={"surface": VALUE, "item": VALUE, "density": INV_AREA, "seed": COUNT, "scale": RATIO},
  angles=("rotation",),
  v1="Distribute Points on Faces (RANDOM) -> Instance on Points -> Realize, every input written; seed= required "
     "(G17); align='normal' = the distribution's Rotation, align='none' = rotation=; scale=(lo, hi) a uniform draw "
     "(Random Value FLOAT, Seed = seed, ID = Input ID) or lo == hi a constant. Verified so far by a LOWERING "
     "SELF-CHECK only (a probe: the word == the same GN node chain written out with gf.gn, 4 routes), not against "
     "a source construct: verify VC = the first backend that writes gf.scatter gates its rows against the source's "
     "own route",
  verify="VC", milestone=M14 + " -- done")
W("aim", "5.5", "N", "gf2", "direction, *, track='Z', up='Y'", dims={"direction": RATIO, "track": STR, "up": STR},
  returns="Euler",
  v1="mathutils Vector(direction).to_track_quat(track, up).to_euler() exactly (Blender 5.0.1 vec_to_quat + "
     "quat_to_eul, float32, the degenerate +-track / zero directions included; mathutils' own errors): an immediate "
     "value -- a mathutils Euler, order XYZ -- for rotation= / wherever an Euler is accepted; direction not a length "
     "(canon1 never scales it) but not scale-invariant (absolute 1e-4 band, float32); words/aim.py",
  verify="VB",
  replaces=("<Vector>.to_track_quat(track, up).to_euler()",), milestone="registry ")
W("fillet", "5.6", "N", "gf2", "x, r=None, *, edges=None, segments=8, pct=None, group=None, invert=False",
  dims={"x": VALUE, "r": LENGTH, "segments": COUNT, "pct": RATIO, "group": STR, "invert": FLAG},
  v0="MC / pb bevel island (canonical voxel, Bevel modifier defaults pinned); edges=None = ANGLE 30 deg, "
     "edges=gf.sel.sharp(a) = ANGLE a; other Sel unsupported; segments = the modifier's absolute segment count",
  v1={"semantics": "edges=None = feature edges: manifold & not soft (FACE smooth groups gf_sg / gf_sga / gf_sgt, "
     "prism rule, SOFT_INFER_MAX for unlabelled faces) & FEATURE_EPS < dihedral < pi - DEGENERATE_EPS. "
     "EDGE_OPS_VERSION 13e): Sel -> per-edge setback weight gf_w = tan(phi / 2) (normalised, width = r * max "
     "weight) -> Bevel island (BEVEL_V1 + BEVEL_V1_APPLY: limit WEIGHT on gf_w, OFFSET, profile 0.5, clamp_overlap "
     "False, loop_slide True, miters SHARP, vmesh ADJ, material -1) -> rolling-ball ARC SNAP (profile vertices "
     "moved onto the true cylinder / miter plane / ball within their old face, uniform in angle between the "
     "tangent points) -> smooth groups of the new faces -> clamp check. segments = per 90 deg of turn: "
     "fillet_segments(segments, turn) = max(1, ceil(segments * max(0, turn - TURN_TOL) / 90 deg)), TURN_TOL = 1e-6 "
     "rad (float32 normals: a 90 deg edge measures up to 1.75e-7 rad over pi / 2 and must stay at `segments`), "
     "turn = pi - interior dihedral of the call's steepest selected edge. Events clamp / fillet_corner / "
     "degenerate_edge / empty_sel: since v0.3 `clamp` is a REFUSAL for P-track rows and new translations "
     "(P1_REFUSE; 61 of the 72 pilot rows that pass dropped and fail restored carry it), the others stay "
     "statistics; a selector on a value without construction metadata is refused. Admission: only through the P "
     "track's per-row gate. Spec 12 Q19 (b): box_all accepted (the equal-radius trihedral ball corner's line 6e-4 "
     "of the diagonal), so fillet@v1 is admitted through the P track's per-row gate. the version hold is released "
     "(held_versions no longer lists fillet@v1)"},
  node_inputs={"v0": {"BEVEL modifier": "BEVEL_V0_DEFAULTS (+ width = w, segments = n)"},
               "v1": {"BEVEL modifier": "BEVEL_V1 (+ width = r * max weight, segments = fillet_segments)"}},
  verify="VP",
  replaces=("pf.shape.bevel(mesh)", "bevel= keyword", "pb bevel helper"), milestone=PR,
  features={"pct": ("N", "gf3"), "group": ("N", "gf3"), "invert": ("N", "gf3")})
W("bevel", "5.6", "E", "gf1", "x, w=None, *, edges=None, segments=8, pct=None, group=None, invert=False",
  dims={"x": VALUE, "w": LENGTH, "segments": COUNT, "pct": RATIO, "group": STR, "invert": FLAG},
  v0="= fillet@v0 = pf.shape.bevel(mesh): Bevel modifier on the MC island, BEVEL_V0_DEFAULTS (limit ANGLE 30 deg), "
     "segments 8; edges=gf.sel.sharp(a) = ANGLE a; the earlier profiles run gf_ns.bevel(x, w, *, segments))", verify="VA",
  replaces=("pf.shape.bevel(mesh, w, n)", "gf.fillet@v0"),
  pf_alias="none", kind="transitional", formal_from="gf4",
  exception="gf4: the formal Bevel word",
  features={"edges": ("N", "gf4"), "pct": ("N", "gf4"), "group": ("N", "gf4"), "invert": ("N", "gf4")},
  delegate=_D("pf.shape.bevel", form="mesh", x="x", w="width", segments="segments"))
W("chamfer", "5.6", "N", "gf2", "x, d, *, edges=None, d2=None, face=None",
  dims={"x": VALUE, "d": LENGTH, "d2": LENGTH},
  v1="Bevel, segments 1, OFFSET width d (CadQuery's symmetric chamfer length), no snap, BEVEL_V1 + "
     "BEVEL_V1_CHAMFER (loop_slide False); corners = OCC 7.9.3's corner rule (edge_ops 17a-18a, CHAMFER_CORNER): "
     "three-edge corners -> pivot -> triangle or planar quad (post-bevel repair, deterministic element order since "
     "17c); chamfer_corner = the refused classes CHAMFER_CORNER['refuse'] (n-sided fillings, biseau / mixed / "
     "reflex two-edge corners, reflex / nba > 3 one-edge ends, strip ends that continue tangentially into an "
     "unselected edge (OCC propagates along the G1 chain: one_tangent, 18a), non-planar quads, curved faces at "
     "corners, order-dependent pivots, failed repairs). OCC probe 96 / 96 within spec 10 rule 3, held-out 36 / 36; "
     "Geometry EDGE_OPS_OP_GEOM['chamfer'] (17c), refusal rule EDGE_OPS_OP_RULE['chamfer'] (18a). d2=: d along the "
     "first face, d2 along the second, straight edges between two planes only (checked prism cut), else refused. "
     "face= is required when d2 is given and differs from d and forbidden otherwise; lowering "
     "edge_ops.chamfer_asym (CHAMFER_ASYM: the chip (solid ^ cutter, EXACT INTERSECT) = the planned wedge within "
     "ASYM_VOL_REL x wedge + ASYM_VOL_F32 x max|x| x area(chip), the result vertex by vertex within ASYM_PLANE_TOL "
     "x diag, retried at ASYM_EXT_TRY x ASYM_EXT, else AsymRefused: a refusal, never an approximation)",
  node_inputs={"v1": {"BEVEL modifier": "BEVEL_V1 + BEVEL_V1_CHAMFER (+ width = d, segments = 1)"}},
  verify="VP", milestone=PR,
  features={"d2": ("N", "gf3"), "face": ("N", "gf3")},
  doc="admission: the earlier hold released, as for fillet; every chamfer row passes CHAMFER_ROW_GATE; d2= / face= "
      "since edge_ops.chamfer_asym (CHAMFER_ASYM)")
_SHELL_W = W("shell", "5.6", "N", "gf3", "x, t, *, open=None", dims={"x": VALUE, "t": LENGTH},
  v1="CAD shell: delete open faces -> Solidify island (parameters pinned); refuse when the probe fails",
  verify="VP", milestone=M14 + " -- done")
SHELL_V2 = {
    "semantics": ("CAD shell with OCC's ARC joins built. v1 runs first and its result is v2's wherever v1 accepts "
     "(identical, events included). Where v1 refuses arc / fold / thick / apex / offset (the limits of a miter "
     "construction), the shell is the EXACT Boolean of closed operands inside the |t|-neighbourhood of the kept "
     "surface: a slab per smooth region (its faces and their exact offsets; inward rims extended in the tangent "
     "plane to the open face's plane, as OCC extends the offset face), a circular sector of radius |t| per parting "
     "edge (the arc join, 64 segments per turn = the gf circle; chains along smooth feature curves form one tube) "
     "and a ball sector per all-parting vertex (the normal cone of the region offsets; apex: the facets'); t > 0: "
     "x INTERSECT their union, t < 0: their union DIFFERENCE x. The result is checked (closed 2-manifold, every "
     "offset / pipe / ball vertex |t| from the kept faces within SHELL_TOL x diag plus the arc chord and a smooth "
     "region's facet allowance, operand faces exposed only in open faces' planes, an offset surface left; float32 "
     "cracks of the Boolean merged / zipped / filled only where the fill is a crack or lies in its plane) and "
     "refused otherwise: corner (pipes and miters meeting at a vertex leave an operand face exposed or a vertex "
     "closer than |t|), seam (a region's offset runs backwards along a boundary polyline finer than the wall), rim "
     "(an outward shell with an open face its walls do not meet square; an extension beyond EXT_MAX |t|), boolean "
     "(the Boolean result is not a closed 2-manifold), thick (no offset surface left), fold (an empty slab), arc "
     "(a knife edge, a parting edge inside one region). v1's other refusals stand. Attributes: original faces keep "
     "x's, offset faces keep their source face's construction facts in fresh smooth groups, pipe / ball faces are "
     "new (gf_crv 0, no tag / role), rims known flat, gf_seam on the outer edges lying along x's seam edges "
     "(rebuilt by position after the Boolean)."),
    "node_inputs": {'BOOLEAN modifier (union of the operands = self union; t > 0: x INTERSECT U; t < 0: U DIFFERENCE x)': {'solver': 'EXACT',
                                                                                                            'use_hole_tolerant': False,
                                                                                                            'use_self': True},
     'check': "closed 2-manifold; operand faces exposed only in open faces' planes; every offset / pipe / ball "
              "vertex |t| from the kept faces within SHELL_TOL x diag + the arc chord + a smooth region's facet "
              'allowance; some offset surface left',
     'constants': {'ARC_RES_SNAP': 0.0001,
                   'ARC_SEGS': 64,
                   'CLEAN_REL': 2e-07,
                   'EXT_MARGIN': 0.25,
                   'EXT_MAX': 20.0,
                   'FIT_TOL': 0.001,
                   'FLOAT_REL': 4e-07,
                   'SHELL_TOL': 0.0001,
                   'SLIVER_AREA': 1.0},
     'fallback reasons': ['arc', 'fold', 'thick', 'apex', 'offset'],
     'normals': 'region normal = corner-angle weighted facet normal at the vertex; a labelled smooth region '
                "(gf_crv 1 + one gf_cax: its axis line fitted to the faces' normal lines, each normal projected "
                "into its meridian plane; gf_crv 2: the fitted centre, radial) gets its surface's normal",
     'operands': {'ball': 'sector of the radius-|t| ball over the cyclic region-offset polygon (all-parting '
                          'vertices; apex: facet directions), cap grid at 2x the arc density, glued to dangling '
                          'pipe ends',
                  'pipe': 'circular sector radius |t| about each parting edge, _nseg(angle) segments, ends in '
                          'the planes of the two offsets; chains along smooth feature curves glued',
                  'slab': 'region faces + exact offsets o = -t n (region normal; apex overlap: facet planes) + '
                          "side walls; inward rims: tangent-plane strip to the open face's plane (+ EXT_MARGIN)"},
     'v1 first': "shell@v1 exactly (events buffered); its result is v2's wherever it accepts"},
    "module": RUNTIME_PKG + ".words.cad_shell", "module_version": "gf_cad_shell-2026-11-08a",
    #                                                                                     (shell code unchanged since 23b)
    "since": "", "verify": "VP",
    "probe": "probe vs OCC BRepOffsetAPI_MakeThickSolid, arc joins"}
_SHELL_W.versions["v2"] = dict(SHELL_V2)
W("thicken", "5.6", "E", "gf1", "x, t, *, offset=-1, even=False, rim=True", dims={"x": VALUE, "t": LENGTH,
  "offset": RATIO}, v0="Solidify island = MC shell. On a fresh MC sweep value the v0 lowering replays MC's own "
  "order (solidify before the weld), identical to pf.shape.sweep(..., thickness=t) (plain Solidify is not exact "
  "there: 192 vs 128 vertices); implemented by the gf runtime. The lowering is chosen by PROVENANCE: only the "
  "direct result of a gf.sweep with a MeshCoder path and profile, not yet passed through another gf word, is "
  "replayed (record thicken@v0[replay]); any other input -- including gf.place(sweep, at=(0, 0, 0)) -- is the "
  "Solidify island (probe: 6,144 vs 8,192 vertices)",
  verify="VA", replaces=("pf.shape.shell (MC)",
  "sweep / loft / revolve / fill thickness="), pf_alias="none",
  delegate=_D("pf.shape.shell", x="x", t="thickness", offset="offset"),
  features={"even": ("N", "gf2"), "rim": ("N", "gf2")})

# ---- 5.7 modifiers as functions -----------------------------------------------------------------------------
W("subsurf", "5.7", "E", "gf1", "x, levels, *, simple=False", dims={"x": VALUE, "levels": COUNT},
  v0="MC island SUBSURF", 
  verify="VA", replaces=("pf.shape.subsurf", "SUBSURF modifier", "GN subdivision_surface"), pf_alias="same",
  delegate=_D("pf.shape.subsurf"))
W("bend", "5.7", "E", "gf1", "x, angle, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0)", dims={"x": VALUE,
  "at": POINTS}, angles=("angle", "rotation"), v0="Simple Deform BEND island",
  verify="VA", replaces=("pf.shape.bend(origin=)",), pf_alias="rename",
  delegate=_D("pf.shape.bend", x="x", angle="angle", axis="axis", at="origin", rotation="rotation"))
W("taper", "5.7", "E", "gf1", "x, factor, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0)", dims={"x": VALUE,
  "factor": RATIO, "at": POINTS}, angles=("rotation",), v0="Simple Deform TAPER island",
  verify="VA", replaces=("pf.shape.taper(origin=)",), pf_alias="rename",
  delegate=_D("pf.shape.taper", x="x", factor="factor", axis="axis", at="origin", rotation="rotation"))
W("twist", "5.7", "N", "gf2", "x, angle, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0)", dims={"x": VALUE,
  "at": POINTS}, angles=("angle", "rotation"), v1="Simple Deform TWIST island", 
  verify="VB", exception="single source if the second-source check fails", milestone=M12)
W("curve_deform", "5.7", "X", "gf1", "x, path, *, axis='POS_X', at=(0, 0, 0), rotation=(0, 0, 0)",
  dims={"x": VALUE, "path": VALUE, "at": POINTS}, angles=("rotation",), v0="Curve modifier island", verify="VA",
  replaces=("pf.shape.curve_deform(origin=)",), pf_alias="rename", exception="kept",
  delegate=_D("pf.shape.curve_deform", x="x", path="curve", axis="axis", at="origin", rotation="rotation"))
W("remesh", "5.7", "N", "gf2", "x, voxel=None, *, mode='voxel', adaptivity=0, depth=4, remove_disconnected=True, "
  "preserve_volume=False",
  dims={"x": VALUE, "voxel": LENGTH, "adaptivity": RATIO, "depth": COUNT, "remove_disconnected": FLAG,
        "preserve_volume": FLAG},
  v0="REMESH modifier island (runtime.py remesh_v0; rows lifted from the modifier, spec 8.3 merged-word "
  "exception). words/modifier.remesh_octree). voxel mode only; False = the modifier island above",
  v1="voxel: Mesh to SDF Grid -> Grid to Mesh (threshold 0); others MOD island (profile round for lifted rows)",
  verify="VB", milestone=M12,
  features={"depth": ("N", "gf3"), "remove_disconnected": ("N", "gf3"), "octree modes": ("N", "gf3"),
            "preserve_volume": ("N", "gf4")})
W("smooth", "5.7", "N", "gf2", "x, *, factor=0.5, iterations=1", dims={"x": VALUE, "factor": RATIO,
  "iterations": COUNT}, v0="SMOOTH modifier island, all axes (runtime.py smooth_v0; rows lifted from the "
  "modifier, spec 8.3 merged-word exception)",
  v1="n x Set Position, offset = factor * (EvalOnDomain(POINT, EvalOnDomain(EDGE, pos)) - pos) (profile round "
     "for lifted rows)",
  verify="VB", milestone=M12)
W("displace", "5.7", "N", "gf2", "x, tex, strength, *, direction='normal', midlevel=0.5, coords='local'",
  dims={"x": VALUE, "strength": LENGTH, "midlevel": RATIO},
  v1="gf.noise -> GN Noise -> Set Position; gf.tex.<kind> -> legacy DISPLACE island (exact)",
  verify="VB", milestone=M12)
W("ripple", "5.7", "X", "gf3", "x, height, width, *, speed=0.25, narrowness=1.5, time=1",
  dims={"x": VALUE, "height": LENGTH, "width": LENGTH, "speed": LENGTH, "narrowness": INV_LENGTH, "time": RATIO},
  v1="Blender 5.0.1's WAVE modifier island at frame `time` (time_offset = scene frame - time): radial, cyclic, along "
     "+Z, every input written (RIPPLE_PINNED); words/modifier.py",
  verify="VP", exception="single source",
  replaces=("WAVE modifier (gf.x.modifier / gf.modify / bpy.ops.object.modifier_add(type='WAVE'))",),
  milestone="registry ")
W("blend", "5.7", "N", "gf3", "parts, *, voxel, radius", dims={"parts": VALUE, "voxel": LENGTH, "radius": LENGTH},
  v1="SDF smooth union: Realize Instances -> Mesh to SDF Grid (voxel, band 3 + ceil(radius / voxel)) per part -> "
     "SDF Grid Boolean UNION -> the closing Grid to Mesh(+radius) -> Mesh to SDF Grid -> Grid to Mesh(-radius) "
     "(Blender 5.0.1's SDF Grid Fillet has no radius); radius > 0 (a voxel union is remesh(assembly)); parts "
     "closed bodies (refuse:blend(open)); <= 2e6 estimated narrow-band voxels (refuse:blend(voxels); "
     "words/organic.py",
  verify="VP",
  milestone=M14 + " -- done")
W("triangulate", "5.7", "N", "gf2", "x, *, quad='shortest_diagonal'", dims={"x": VALUE},
  v1="GN Triangulate; 'shortest_diagonal'",
  verify="VB", milestone=M12)

# ---- 5.8 selector-driven mesh edits ---------------------------------------------------------------------------
for _n, _sig, _v1, _st in (
        ("tag", "x, name, sel=None", "Store Named Attribute: ONE face INT per face (gf_tag, program string table, "
         "last writer wins); sel=None tags the whole value (only for values that are not construct calls: those "
         "write tag=); the write side of gf.sel.tag", "N"),
        ("attr", "x, name, value, *, domain='point'", "Store Named Attribute (numeric); crease_edge / crease_vert",
         "N"),
        ("delete", "x, sel, *, domain=None, mode='all'", "GN Delete Geometry; domain=; mode= 'all' | 'edge_face' | "
         "'only_face' = the node's Mode ALL / EDGE_FACE / ONLY_FACE", "N"),
        ("extrude", "x, sel, offset, *, direction='normal', individual=False, domain=None",
         "GN Extrude Mesh (Individual explicit); domain=", "N"),
        ("bisect", "x, plane_at, normal, *, keep='+', fill=False", "BM island bisect_plane (+ edgenet_fill)", "N"),
        ("subdivide", "x, cuts, *, edges=None", "BM subdivide_edges(use_grid_fill=True, smooth=0, STRAIGHT_CUT)", "N"),
        ("bridge", "a, b, *, segments=1, twist=0, merge=False", "BM bridge_loops (+ subdivide_edgering)", "N"),
        ("parts", "x", "GN Mesh Island -> Separate; immediate; sorted by bbox min corner", "N"),
        ("largest", "x", "the largest part by volume (area when open); immediate", "N"),
        ("scale_elements", "x, sel, factor, *, center=None, domain=None", "GN Scale Elements; domain=",
         "N"),
        ("fill_holes", "x", "BM holes_fill", "N"),
        ("orient", "x", "BM recalc_face_normals", "N")):
    _dims = {"x": VALUE} if _n != "bridge" else {"a": VALUE, "b": VALUE}
    if _n == "extrude":
        _dims["offset"] = LENGTH
    if _n == "bisect":
        _dims["plane_at"] = POINTS
    if _n == "subdivide":
        _dims["cuts"] = COUNT
    W(_n, "5.8", _st, "gf2", _sig, dims=_dims, v1=_v1, 
      verify="VB", milestone=PR if _n == "tag" else M12, returns="list" if _n == "parts" else "Mesh",
      exception="single source" if _n == "scale_elements" else None)
W("inset", "5.8", "D", None, "x, sel, t, *, depth=0", dims={"x": VALUE, "t": LENGTH, "depth": LENGTH},
  v1="BM inset_region", verify="VB", milestone=DEFER)

# ---- 5.9 queries and fitting (immediate) -----------------------------------------------------------------------
W("bounds", "5.9", "N", "gf2", "x", dims={"x": VALUE}, returns="(lo, hi)", v1="GN Bounding Box (immediate)",
  verify="VB", milestone=M12)
W("count", "5.9", "N", "gf2", "x, *, domain='point'", dims={"x": VALUE}, returns="int", v1="GN Domain Size",
  verify="VB", milestone=M12)
W("align", "5.9", "N", "gf2", "x, *, center=None, floor=False", dims={"x": VALUE},
  v1="replaces origin_set + translate (intermediate parts only, never the result: G21)",
  verify="VB", milestone=M12)
W("fit", "5.9", "N", "gf2", "x, size", dims={"x": VALUE, "size": LENGTH},
  v1="scale to a bbox size (intermediate parts only, never the result: G21)",
  verify="VB", milestone=M12)

W("isosurface", "5.4", "N", "gf4", "grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None",
  dims={"grid": VALUE, "level": RATIO, "spacing": POINTS, "origin": POINTS}, features={"tag": TAG_FEATURE},
  v1="marching cubes of a 3-D scalar grid (numpy, no skimage): inside = grid > level, one vertex per crossing lattice "
     "edge at the linear interpolation (skimage's vertex set), ambiguous faces by the asymptotic decider, triangles "
     "counter-clockwise seen from lower values (outward), closed where the inside does not touch the border; grid[i, j, k] at "
     "origin + (i, j, k) * spacing (words/isosurface.py)", verify="VC",
  milestone="registry ")
_R2D = ("a region = a Profile (closed loops in z = 0, holes even-odd, arcs at their GN points, [] empty); the result in "
        "normal form (outer CCW, holes CW, collinear / repeated points dropped at 1e-6 x extent) as one flat "
        "gf.polygon piece list, [] when empty; Blender delaunay_2d_cdt arrangement, no shapely "
        "(words/region2d.py)")
W("union2d", "5.1", "N", "gf4", "a, b", dims={"a": VALUE, "b": VALUE}, returns="Profile",
  v1="the union of two regions (shapely union); " + _R2D, verify="VC",
  milestone="registry ")
W("cut2d", "5.1", "N", "gf4", "a, b", dims={"a": VALUE, "b": VALUE}, returns="Profile",
  v1="region a minus region b (shapely difference); " + _R2D, verify="VC",
  milestone="registry ")
W("intersect2d", "5.1", "N", "gf4", "a, b", dims={"a": VALUE, "b": VALUE}, returns="Profile",
  v1="the intersection of two regions (shapely intersection); " + _R2D, verify="VC",
  milestone="registry ")
W("buffer2d", "5.1", "N", "gf4", "region, d", dims={"region": VALUE, "d": LENGTH}, returns="Profile",
  v1="the exact mitre buffer of a region (shapely's buffer(d, join_style='mitre'), mitre_limit 5, without GEOS's input "
     "simplification of concavities shallower than 0.01 |d|): edges moved d outward (d < 0 inward), the "
     "positive winding of the moved loops -- merges, closing holes and vanishing parts resolved (gf.offset2d refuses a "
     "topology change); d = 0 = the region normalised; closing = buffer2d(buffer2d(r, d), -d); " + _R2D,
  verify="VC", milestone="registry ")
W("distance2d", "5.9", "N", "gf4", "a, b", dims={"a": VALUE, "b": VALUE}, returns="float",
  v1="shapely's distance between two regions: 0 when their areas meet, else the smallest boundary distance (immediate); "
     + _R2D, verify="VC", milestone="registry ")
W("loops2d", "5.9", "N", "gf4", "region", dims={"region": VALUE}, returns="list",
  v1="the normalised region as data [[outer, hole, ...], ...] (one entry per connected part, (x, y) float loops, outer "
     "CCW, holes CW, each from its smallest (x, y); [] when empty; immediate); " + _R2D, 
  verify="VC", milestone="registry ")

# ---- 5.10 fields and GN (L1) ----------------------------------------------------------------------------------
W("deform", "5.10", "N", "gf2", "x, fn", layer="L1", dims={"x": VALUE}, v1="compiled to Set Position",
  verify="VB", milestone=M12, kind="l1")
W("noise", "5.10", "N", "gf2", "*, scale=5, detail=2, roughness=0.5, lacunarity=2, distortion=0, dims=3, w=None, "
  "type='fbm', normalize=True, seed=None", layer="L1", dims={"scale": INV_LENGTH, "detail": RATIO,
  "roughness": RATIO, "lacunarity": RATIO, "distortion": RATIO, "dims": COUNT}, returns="Tex",
  v1="GN Noise Texture; W wired only for dims 1 / 4; seed=k (new rows only) = dims 4 in OBJECT units: Vector = "
     "position x scale, node Scale 1, W = k (Blender scales W by Scale)", verify="VB", milestone=M12, kind="l1")
W("tex", "5.10", "N", "gf2", "*kind_args", layer="L1", returns="Tex",
  v1="gf.tex.<kind>: legacy textures for displace islands only (blend clouds distorted_noise magic marble "
     "musgrave stucci voronoi wood); not scaled by canon1 (c2.state = native)", 
  verify="VB", exception="legacy textures do not scale with canon1", milestone=M12, kind="namespace")
W("gn", "5.10", "E", "gf1", None, layer="L1", returns="ProcNode",
  v0="gf.gn.<mod>.<node> = pf.nodes.<mod>.<node>; @gf.gn.fn = pf.nodes.node_function. Generated bindings gn_v0/ "
     "(Blender 5.0.1: 316 of 321 creatable node types, 232 with procfunc 0.35.1's signature, 450 functions; 4.2 "
     "semantics as v0): STRICT menu values = the v0 contract (extended spellings only as a later v1 op version); "
     "gf-only mode-complete names take a '_node' suffix when any procfunc module already uses the name "
     "(func.compare_node, math.math_node, geo.extrude_mesh_node...); primary structure inputs are required. Wired "
     "into the runtime; spelling gf.gn kept although `.gn` is one token longer than `.nodes`",
  verify="VA",
  replaces=("pf.nodes.*", "@pf.nodes.node_function", "pf.t.*", "pf.ProcNode / MeshObject / CurveObject / "
            "VolumeObject / PointCloudObject"), pf_alias="same", kind="namespace",
  features={"generated bindings": ("E", "gf2")})

# ---- 5.11 escapes (L2a / L2b) ---------------------------------------------------------------------------------
for _n, _sig, _lay, _v1, _ret in (
        ("vertices", "x", "L2a", "read vertices in the value's native deterministic order (immediate)", "ndarray"),
        ("with_vertices", "x, V", "L2a", "same topology, new vertices (same native order)", "Mesh"),
        ("raycast", "x, origins, dirs, *, length=100", "L2a", "GN Raycast, immediate; Ray Length explicit",
         "(hit, loc, normal)"),
        ("nearest", "x, points", "L2a", "GN Sample Nearest Surface / Geometry Proximity, immediate", "(loc, normal)"),
        ("island", "x, fn, *, read=False", "L2b", "bmesh on a copy of x; element order canonical at the exit; no "
         "bpy inside fn; read=True = the READ flavour (fn's value, x unchanged, no exit), fn(bm, me) = the entry "
         "mesh copy", "Mesh"),
        ("modify", "x, TYPE, **params", "L2b", "exact island of a wordless Blender modifier type", "Mesh")):
    # the escapes' point / direction / length dims -- origins / points / V
    # are positions (canon1 scales them), dirs are directions (never scaled), length a length
    _edims = {"x": VALUE}
    _edims.update({"raycast": {"origins": POINTS, "dirs": RATIO, "length": LENGTH}, "nearest": {"points": POINTS},
                   "with_vertices": {"V": POINTS}}.get(_n, {}))
    W(_n, "5.11", "N", "gf2", _sig, layer=_lay, dims=_edims, returns=_ret, v1=_v1,
      v0=("the modifier island: one Blender modifier of type TYPE with params on a world-frame copy of x, applied "
          "(runtime.modify_v0 = what gf.x.modifier / gf.ops.modifier did)") if _n == "modify"
      else None,
      verify="VB", milestone=M12, kind="escape",
      features={"read": ("N", "gf3")} if _n == "island" else None,
      doc=("admitted run in the gf / edge flavours (ISLAND_FLAVOURS); bmesh only inside the island fn itself, not "
           "in helpers it calls, and no gf.x / gf.ops / object maker / bpy anywhere in the text -- otherwise the "
           "entry is 'call' and the program is refused, the message naming the trigger; history "
           "ISLAND_HOLD_HISTORY; the read flavour read=True and fn(bm, me) (ISLAND_READ)" if _n == "island" else ""))
del _edims

# ---- 5.13 deferred names (reserved; never in training text) ----------------------------------------------------
W("offset", "5.13", "D", None, "x, d", dims={"x": VALUE, "d": LENGTH}, v1="SDF Grid Offset (no 0.35.1 binding)",
  verify="VP", milestone=DEFER, kind="deferred")
W("skin", "5.13", "D", None, "x, r", dims={"x": VALUE, "r": LENGTH}, v1="edge graph -> tube(gf.curves(x), r)",
  verify="VP", milestone=DEFER, kind="deferred")
W("minkowski", "5.13", "D", None, "a, b", dims={"a": VALUE, "b": VALUE}, v1="Minkowski sum with a convex b",
  verify="VP", milestone=DEFER, kind="deferred")

WORDS = {w.name: w for w in _W}
GF4["kw_current"] = {w.name: {k: d["note"] for k, d in sorted(w.deprecated_kw.items()) if d.get("current_in") == DEFAULT_PROFILE}
                     for w in _W if any(d.get("current_in") == DEFAULT_PROFILE for d in w.deprecated_kw.values())}


# ---------------------------------------------------------------------------------------------------------------
# op-version resolution, the word modules' v1 records, the implemented features
# ---------------------------------------------------------------------------------------------------------------
def birth_version(word):
    """the op version a word has from birth: its lowest registry version ('v0' for the E words, 'v1' for a new word
    that is native from birth); None for a word without versions"""
    w = WORDS.get(word)
    vs = sorted(getattr(w, "versions", {}) or {})
    return vs[0] if vs else None


def resolve_version(profile, word):
    """the op version `profile` (a PROFILES row: op -> version + 'default') runs for `word`: the profile's own entry, else its `default` when the word has that version (or no registry versions at all), else the word's birth version (spec 8.3: the frozen profile tables never list a new word"""
    v = profile.get(word)
    if v is not None:
        return v
    d = profile["default"]
    w = WORDS.get(word)
    if w is None or not w.versions or d in w.versions:
        return d
    return birth_version(word)


# the word modules wired into the runtime (geofunc_rt/runtime.py implementations(); module geofunc_rt/words/<m>.py
# exports IMPLEMENTATIONS {word: {'v1': fn}}, SEMANTICS, NODE_INPUTS, VERSION)
WORD_MODULES = ("seledit", "query", "field", "escape", "cad_curve", "cad_sweep", "cad_shell", "cad_loft",
                "points",       # points = scatter + circle_ring
                "organic",      # organic = blend + coil (+ loft spine= helpers)
                "modifier",     # modifier = ripple (+ the remesh octree / fillet@v0 islands)
                "isosurface",   # gf.isosurface (marching cubes of a scalar grid), gf4 only
                "region2d")     # 2-D region algebra (union2d / cut2d / intersect2d /
#                                 buffer2d / distance2d / loops2d), gf4 only
# the cad_* modules joined.  The runtime MERGES the modules' tables per word and per version
# (runtime.implementations / served_words: loft@v0 / solid@v0 / sweep@v0 stay); a
# (word, version) two modules both export is built by its V1_COMPOSITION rule, never by "the later module wins"

V1_COMPOSITION = {
    "sweep": {"modules": ("cad_sweep",),
              "v0_when": "frame and corner unset, tilt unset or 0: gf.sweep@v0",
              "rule": "else cad_sweep.sweep_v1 (the bmesh island over Blender's frame law on exact tangents) with "
                      "frame None -> 'min_twist', corner None -> 'miter' and tilt None not passed; a MeshCoder Spec "
                      "path / profile is a TypeError there (v0 refuses frame= / tilt= too)"},
    "solid": {"modules": ("cad_loft", "cad_sweep"),
              "v0_when": "draft == 0, twist_angle == 0 and join 'round': gf.solid@v0 itself = pf.shape.solid with "
                         "every other argument exactly as written (v0's positional base / at / rotation and mode= "
                         "included; runtime.solid_v1, record solid@v1[v0])",
              "rule": "twist_angle != 0 -> cad_sweep.solid_v1 (draft must be 0; a join other than 'round' "
                      "refused); draft != 0 -> cad_loft.solid_v1 (the exact drafted extrude, join 'round' | "
                      "'miter'); both != 0 -> NotImplementedError (refused: no source writes both); a join other "
                      "than 'round' without either -> cad_loft.solid_v1's TypeError;"},
    "loft": {"modules": ("cad_loft",),
             "v0_when": "every input v0 accepts (cad_loft.v0_occ_sections; the bridge mode): runtime.loft_v0",
             "rule": "the OCC modes ruled=True / smooth=True on the sections v0 refuses: cad_loft.loft_v1's "
                     "section resampling; spine=: the sections placed on the spine first (organic.spine_sections: "
                     "closed 3-D point lists; a start within 1e-3 of the switch |T_0."},
}

# what the runtime adds to a module word's v1 (geofunc_rt/runtime.py _OWN_V1), copied into versions['v1']['runtime']
V1_RUNTIME_NOTES = {
    "ellipse": "runtime.py ellipse_v1: the plain call -- a whole numeric ellipse centred on "
               "the origin, or with its -x extreme on it -- also records the MeshCoder Spec('oval', a=rx, b=ry, "
               "angle=, center=) of cad_curve.mc_oval_dual (a dual value): a MeshCoder island consumer (a sweep "
               "along a MeshCoder path, a MeshCoder loft) realises pf.shape.oval; every GN consumer the GN curve",
}

# Solidify island of thicken(even= / rim=) (FEATURE_LOWERINGS thicken): every SOLIDIFY input written; the values are
# Blender 5.0.1's own defaults (probed) except thickness / offset / use_even_offset / use_rim, which the call
# sets -- so even=False / rim=True through this table is MeshCoder's solidify (a development test checks it)
SOLIDIFY_PINNED = dict(
    solidify_mode="EXTRUDE", thickness_clamp=0.0, use_thickness_angle_clamp=False, thickness_vertex_group=0.0,
    edge_crease_inner=0.0, edge_crease_outer=0.0, edge_crease_rim=0.0, material_offset=0, material_offset_rim=0,
    vertex_group="", shell_vertex_group="", rim_vertex_group="", use_quality_normals=False, invert_vertex_group=False,
    use_flat_faces=False, use_flip_normals=False, use_rim_only=False, nonmanifold_thickness_mode="CONSTRAINTS",
    nonmanifold_boundary_mode="NONE", nonmanifold_merge_threshold=0.0001, bevel_convex=0.0)
# the WAVE modifier inputs gf.ripple writes besides height / width / narrowness / speed /
# time_offset (= Blender 5.0.1's defaults, measured) -- geofunc_rt/words/modifier.ripple
RIPPLE_PINNED = dict(
    use_x=True, use_y=True, use_cyclic=True, use_normal=False, use_normal_x=True, use_normal_y=True, use_normal_z=True,
    falloff_radius=0.0, start_position_x=0.0, start_position_y=0.0, start_position_object=None, vertex_group="",
    invert_vertex_group=False, lifetime=0.0, damping_time=10.0, texture=None, texture_coords="LOCAL")
# the REMESH modifier inputs the octree modes of gf.remesh write besides mode / octree_depth / use_remove_disconnected
# (Blender 5.0.1's defaults, measured: scale 0.9 is float32 0.8999999761581421) -- geofunc_rt/words/modifier.remesh_octree
REMESH_OCTREE_PINNED = dict(scale=0.9, sharpness=1.0, threshold=1.0, use_smooth_shade=False)
# lathe(axis=): the exact cyclic permutation (rows of the 3 x 3 linear part) taking the lathe built about Z to the
# axis: 'X': local x, y, z -> world Y, Z, X; 'Y': local x, y, z -> world Z, X, Y (det +1: orientation kept)
AXIS_PERMUTATION = {"X": ((0, 0, 1), (1, 0, 0), (0, 1, 0)), "Y": ((0, 1, 0), (0, 0, 1), (1, 0, 0))}
DECOMPOSE_TOL = 1e-9     # spec 5.5: a literal matrix is at / rotation / scale only when linear = R diag(S) within this
#                          (relative to max(1, max |linear entry|); no longer inflated by the translation)
CONE_TIP_MERGE = 1e-6    # cone(along=) with a literal 0 radius: Merge by Distance of that end's (exactly coincident) ring
STATUS_EVENTS = {
    # edge ops (geofunc_rt/edge_ops.py: fillet / chamfer / tag and the construct twins)
    "*:empty_sel": "noop",                  # fillet / chamfer / tag / delete / shell / subdivide / attr
    "*:clamp": "degraded",                  # fillet / chamfer: the unclamped bevel overlaps itself (edge_ops 883-889)
    "fillet:fillet_corner": "degraded", "chamfer:chamfer_corner": "degraded",
    "*:degenerate_edge": "degraded",
    "*:face_strength_dropped": "labels",
    "*:attr_skip": "labels", "*:attr_fail": "labels",
    "*:seg_skip": "labels", "*:seg_fail": "labels", "*:seg_welded": "labels",
    # the word modules
    "spline:resolution_cap": "degraded",
    "*:canon_skipped": "labels", "*:attr_dropped": "labels", "*:meta_dropped": "labels",
    "*:vertex_groups_dropped": "labels",
    "attr:empty_value": "noop", "*:empty_mesh": "noop", "*:empty_input": "noop", "*:empty_result": "noop",
    "bisect:fill_no_cut": "noop", "fill_holes:no_holes": "noop", "*:caps_on_closed_path": "noop",
    "*:cap_unused_profile_points": "info",
    "largest:reoriented": "info", "largest:nonorientable": "info", "largest:by_area": "info",
    "shell:fold_below_line": "info", "shell:arc_join": "info",
    "loft:spine": "info", "loft:resample_*": "info", "solid:draft": "info",
    "*:refuse": "info", "*:refuse*": "info",
    # the runtime front end (geofunc_rt/runtime.py) and the recorder (values.py)
    "modify:prop_skipped": "degraded", "modify:disabled": "noop",
    "*:dual": "info", "place:identity_dual": "info", "place:composed_dual": "info", "*:no_mc_points": "info",
    "thicken:replay_mc_sweep": "info", "thicken:replay_default_written": "info",
    "*:payload_mutated": "info", "*:record_failed": "info", "*:opaque_input": "info",
    "profile:restored": "info", "namespace:restored": "info", "builtin:rebound": "info",
    "reset:purge_skip": "info",             # a datablock the reset could not remove directly (shape keys)
    "reset:restored": "info",               # process state an earlier program of the worker had changed
    "torus:at_list": "info",                # a torus built at a list of positions (one torus each)
    # the verdicts of the boolean audit (tools/exec_worker.py mode audit only; geofunc_rt/
    # bool_audit.py): the call changed no geometry of its body operand (noop: volume and area kept; identity: it
    # returned the operand itself; body_empty: the operand had no face), built nothing (empty), changed too little
    # to say (tiny); a union of parts that do not meet (disjoint: an assembly), whose other parts lie inside the
    # largest (absorbed) or that lost volume against its largest part (shrunk)
    "cut:noop": "noop", "hole:noop": "noop", "intersect:noop": "noop",
    "cut:identity": "noop", "hole:identity": "noop", "intersect:identity": "noop", "union:identity": "noop",
    "cut:body_empty": "noop", "hole:body_empty": "noop", "intersect:body_empty": "noop",
    "cut:empty": "noop", "hole:empty": "noop", "intersect:empty": "noop", "union:empty": "noop",
    "union:absorbed": "noop", "union:shrunk": "degraded",
    "cut:tiny": "info", "hole:tiny": "info", "intersect:tiny": "info", "union:disjoint": "info",
}


def event_class(key):
    """the class (STATUS_EVENT_CLASSES) of a status event "<op>:<kind>"; "unclassified" when STATUS_EVENTS has none"""
    if key in STATUS_EVENTS:
        return STATUS_EVENTS[key]
    op, _, kind = str(key).partition(":")
    if "*:" + kind in STATUS_EVENTS:
        return STATUS_EVENTS["*:" + kind]
    best, cls = -1, "unclassified"
    for pat, c in STATUS_EVENTS.items():
        if not pat.endswith("*"):
            continue
        pop, _, pkind = pat[:-1].partition(":")
        if pop in ("*", op) and kind.startswith(pkind) and len(pkind) > best:
            best, cls = len(pkind), c
    return cls


# the CAD layer's weld distance, in program units (canon1: the longest side ~ 1): profile
# pieces whose ends are this close share a vertex, the merge of every solid / fill / point-list and piece lathe, the
# segment-tag transfer, the sweep's piece junctions.  ONE definition: geofunc_rt/cad.py, edge_ops.py and
# words/cad_loft.py / cad_sweep.py read it (they held the same literal 2.0e-4 each; words/cad_shell.py reads cad.WELD)
WELD = 2.0e-4


# no modifier-backed word inherits a Blender default.  Every modifier the runtime makes (the
# MeshCoder islands of bevel / thicken / subsurf / bend / taper / curve_deform / array / the island boolean / weld,
# gf.modify, smooth, remesh, mirror, fill_grid's weld, fillet@v0's angle bevel, fillet@v1 / chamfer@v1's bevel, the
# asymmetric chamfer's boolean, shell's solidify / boolean, displace, twist, ripple, remesh's octree modes) is pinned
# right after it is made: every writable BOOLEAN / INT / FLOAT / ENUM / STRING property set to the value a fresh
# modifier of that type has in the official Blender 5.0.1 (build a3db93c5b259; probed), then
# the word writes its own values (geofunc_rt/modpin.py).
# Left out: aliases of one DNA field (BEVEL width_pct = width,
# SIMPLE_DEFORM factor = angle: the word writes the other view), SUBSURF's three UI properties
# (show_only_control_edges, open_adaptive_subdivision_panel, open_advanced_panel), BOOLEAN's debug_options (debug
# builds), pointers (object, texture, ...: None on a fresh modifier; the word sets the ones it uses).  The older
# per-word tables (SOLIDIFY_PINNED, RIPPLE_PINNED, REMESH_OCTREE_PINNED, words/field.py DISPLACE_PINNED /
# SIMPLE_DEFORM_PINNED, edge_ops.BEVEL_V1, words/cad_shell.py SOLIDIFY_V1 / BOOL_V2) stay: the word writes them after the
# pin, as before.  The values are float32 as Blender stores them (0.1 is 0.10000000149011612).
MODIFIER_PINNED = {
    'BEVEL': {'width': 0.10000000149011612, 'segments': 1, 'affect': 'EDGES', 'limit_method': 'ANGLE',
        'edge_weight': 'bevel_weight_edge', 'vertex_weight': 'bevel_weight_vert', 'angle_limit': 0.5235987901687622,
        'vertex_group': '', 'invert_vertex_group': False, 'use_clamp_overlap': True, 'offset_type': 'OFFSET',
        'profile_type': 'SUPERELLIPSE', 'profile': 0.5, 'material': -1, 'loop_slide': True, 'mark_seam': False,
        'mark_sharp': False, 'harden_normals': False, 'face_strength_mode': 'FSTR_NONE', 'miter_outer': 'MITER_SHARP',
        'miter_inner': 'MITER_SHARP', 'spread': 0.10000000149011612, 'vmesh_method': 'ADJ'},
    'SUBSURF': {'uv_smooth': 'PRESERVE_BOUNDARIES', 'quality': 3, 'boundary_smooth': 'ALL',
        'subdivision_type': 'CATMULL_CLARK', 'levels': 1, 'render_levels': 2, 'use_creases': True,
        'use_custom_normals': False, 'use_limit_surface': True, 'use_adaptive_subdivision': False,
        'adaptive_space': 'PIXEL', 'adaptive_pixel_size': 1.0, 'adaptive_object_edge_length': 0.009999999776482582},
    'SOLIDIFY': {'solidify_mode': 'EXTRUDE', 'thickness': 0.009999999776482582, 'thickness_clamp': 0.0,
        'use_thickness_angle_clamp': False, 'thickness_vertex_group': 0.0, 'offset': -1.0, 'edge_crease_inner': 0.0,
        'edge_crease_outer': 0.0, 'edge_crease_rim': 0.0, 'material_offset': 0, 'material_offset_rim': 0,
        'vertex_group': '', 'shell_vertex_group': '', 'rim_vertex_group': '', 'use_rim': True,
        'use_even_offset': False, 'use_quality_normals': False, 'invert_vertex_group': False, 'use_flat_faces': False,
        'use_flip_normals': False, 'use_rim_only': False, 'nonmanifold_thickness_mode': 'CONSTRAINTS',
        'nonmanifold_boundary_mode': 'NONE', 'nonmanifold_merge_threshold': 9.999999747378752e-05,
        'bevel_convex': 0.0},
    'SIMPLE_DEFORM': {'deform_method': 'TWIST', 'vertex_group': '', 'deform_axis': 'X', 'angle': 0.7853981852531433,
        'limits': (0.0, 1.0), 'lock_x': False, 'lock_y': False, 'lock_z': False, 'invert_vertex_group': False},
    'CURVE': {'vertex_group': '', 'invert_vertex_group': False, 'deform_axis': 'POS_X'},
    'MIRROR': {'use_axis': (True, False, False), 'use_bisect_axis': (False, False, False),
        'use_bisect_flip_axis': (False, False, False), 'use_clip': False, 'use_mirror_vertex_groups': True,
        'use_mirror_merge': True, 'use_mirror_u': False, 'use_mirror_v': False, 'use_mirror_udim': False,
        'mirror_offset_u': 0.0, 'mirror_offset_v': 0.0, 'offset_u': 0.0, 'offset_v': 0.0,
        'merge_threshold': 0.0010000000474974513, 'bisect_threshold': 0.0010000000474974513},
    'SMOOTH': {'use_x': True, 'use_y': True, 'use_z': True, 'factor': 0.5, 'iterations': 1, 'vertex_group': '',
        'invert_vertex_group': False},
    'REMESH': {'mode': 'VOXEL', 'scale': 0.8999999761581421, 'threshold': 1.0, 'octree_depth': 4, 'sharpness': 1.0,
        'voxel_size': 0.10000000149011612, 'adaptivity': 0.0, 'use_remove_disconnected': True,
        'use_smooth_shade': False},
    'WELD': {'mode': 'ALL', 'merge_threshold': 0.0010000000474974513, 'vertex_group': '',
        'invert_vertex_group': False, 'loose_edges': False},
    'CORRECTIVE_SMOOTH': {'factor': 0.5, 'iterations': 5, 'scale': 1.0, 'rest_source': 'ORCO',
        'smooth_type': 'SIMPLE', 'invert_vertex_group': False, 'vertex_group': '', 'use_only_smooth': False,
        'use_pin_boundary': False},
    'SCREW': {'steps': 16, 'render_steps': 16, 'iterations': 1, 'axis': 'Z', 'angle': 6.2831854820251465,
        'screw_offset': 0.0, 'merge_threshold': 0.009999999776482582, 'use_normal_flip': False,
        'use_normal_calculate': False, 'use_object_screw_offset': False, 'use_merge_vertices': False,
        'use_smooth_shade': True, 'use_stretch_u': False, 'use_stretch_v': False},
    'WIREFRAME': {'thickness': 0.019999999552965164, 'thickness_vertex_group': 0.0, 'offset': 0.0,
        'use_replace': True, 'use_boundary': False, 'use_even_offset': True, 'use_relative_offset': False,
        'use_crease': False, 'crease_weight': 1.0, 'material_offset': 0, 'vertex_group': '',
        'invert_vertex_group': False},
    'ARRAY': {'fit_type': 'FIXED_COUNT', 'count': 2, 'fit_length': 0.0, 'use_constant_offset': False,
        'constant_offset_displace': (1.0, 0.0, 0.0), 'use_relative_offset': True,
        'relative_offset_displace': (1.0, 0.0, 0.0), 'use_merge_vertices': False, 'use_merge_vertices_cap': False,
        'merge_threshold': 0.009999999776482582, 'use_object_offset': False, 'offset_u': 0.0, 'offset_v': 0.0},
    'BOOLEAN': {'operation': 'DIFFERENCE', 'operand_type': 'OBJECT', 'double_threshold': 9.999999974752427e-07,
        'solver': 'EXACT', 'use_self': False, 'use_hole_tolerant': False, 'material_mode': 'INDEX'},
    'DISPLACE': {'vertex_group': '', 'mid_level': 0.5, 'strength': 1.0, 'direction': 'NORMAL', 'space': 'LOCAL',
        'invert_vertex_group': False, 'texture_coords': 'LOCAL', 'uv_layer': '', 'texture_coords_bone': ''},
    'WAVE': {'use_x': True, 'use_y': True, 'use_cyclic': True, 'use_normal': False, 'use_normal_x': True,
        'use_normal_y': True, 'use_normal_z': True, 'time_offset': 0.0, 'lifetime': 0.0, 'damping_time': 10.0,
        'falloff_radius': 0.0, 'start_position_x': 0.0, 'start_position_y': 0.0, 'vertex_group': '',
        'invert_vertex_group': False, 'speed': 0.25, 'height': 0.5, 'width': 1.5, 'narrowness': 1.5,
        'texture_coords': 'LOCAL', 'uv_layer': '', 'texture_coords_bone': ''},
}


MODIFY_TYPES = {
    "CORRECTIVE_SMOOTH": ("factor", "iterations", "scale"),
    "BEVEL": ("width", "segments", "limit_method"),
    "SOLIDIFY": ("thickness", "offset", "solidify_mode", "nonmanifold_boundary_mode"),
    "SCREW": ("angle", "steps", "render_steps", "screw_offset", "iterations"),
    "WIREFRAME": ("thickness", "use_boundary", "use_replace"),
    "SIMPLE_DEFORM": ("angle", "deform_method", "deform_axis", "origin"),
}
MODIFY_NONE_ONLY = {("SIMPLE_DEFORM", "origin")}        # keywords whose only value is None (no origin object)


# the words whose implementation used to DROP a keyword it did not know (the primitives'
# catch-all **kw, asm.prim keeps the names it knows): the runtime's front end (geofunc_rt/runtime._front) checks a call's
# keywords against the registry instead -- the signature's parameters plus the word's deprecated_kw (allowed as before);
# an unknown keyword raises TypeError.  Every other word's implementation has an explicit signature (Python raises).
KW_CHECKED_WORDS = ("box", "cylinder", "cone", "sphere")


def checked_keywords(word):
    """the keywords a call of `word` may write when the front end checks them (KW_CHECKED_WORDS), else None"""
    if word not in KW_CHECKED_WORDS or word not in WORDS:
        return None
    w = WORDS[word]
    return frozenset(p.name for p in w.params if p.kind in ("pos", "kw")) | frozenset(w.deprecated_kw)


def event_classes(events):
    """{class: count} of a program's events ({"<op>:<kind>": count}, the status line's gf_rt.events); only the classes
    that occur, "unclassified" included"""
    out = {}
    for key, n in (events or {}).items():
        c = event_class(key)
        out[c] = out.get(c, 0) + int(n)
    return out
_SR = {"props": {}, "inputs": {"Curve": "<link: the curve>", "Selection": True, "Radius": "<the radius: see semantics>"}}
_CTM = {"props": {}, "inputs": {"Curve": "<link: Set Curve Radius>", "Profile Curve": "<link: the profile>",
                                "Scale": "<link: Radius>", "Fill Caps": "<caps (bool)>"}}
_MTX = {"props": {}, "inputs": {f"Column {j} Row {i}": f"<M[{i - 1}][{j - 1}]>" for j in range(1, 5)
                                for i in range(1, 5)}}
_TFM = {"props": {}, "inputs": {"Geometry": "<link: the value>", "Mode": "Matrix", "Transform": "<link: Combine Matrix>"}}
# feature -> its lowering, per word (versions["v0"]["features"]; spec 5 "every node / modifier input explicit").  Keys of
# "inputs": socket names, `Name[k]` = the k-th ENABLED socket of that name (procfunc's binding rule: Blender enables
# only the sockets of the node's data type, e.g. Compare INT's A / B); values: a literal = pinned, "<...>" = set by
# the call (a link or a parameter).  A development test's explicit-input probe compares each built node with them: the
# code writes exactly the listed inputs and properties, every literal matches, and every input Blender 5.0.1 reads on
# that node (enabled, not is_inactive) is listed.
FEATURE_LOWERINGS = {
    ("sweep", "radius"): {
        "semantics": "Every form is evaluated on the path's CONTROL points (Set Curve Radius's point domain; Curve "
                     "to Mesh reads its Scale field on the same domain) and Curve to Mesh interpolates the radius "
                     "to the evaluated points with the spline's own basis: POLY (curve_line, qbezier, "
                     "curve_circle, a resampled curve) = the control points themselves, every ring gets fn(t) of "
                     "its own point; Bezier (curve_bezier_segment) linear per segment, so a ring between two "
                     "control points gets the linear blend of their values, NOT fn at its own t; Catmull-Rom cubic "
                     "(it can under / overshoot the control values, even below 0); NURBS by its basis (interior "
                     "values are not reached) -- to sample fn at every evaluated point resample the path first "
                     "(gf.gn.geo.resample_curve_evaluated(path): the POLY curve of the evaluated points) or use "
                     "tube(r=fn). The two fn(t) contracts: sweep's fn gets a GN FIELD and builds field math (+ - * "
                     "/, gf.gn.math.*: minimum / maximum / less_than / mix / sin...); Python truth tests on it (if "
                     "/ and / or / not / min / max / bool) and math.* / float raise TypeError while fn runs "
                     "(gf_ns._call_on_field: they would pick one branch for every point; t and every value derived "
                     "from it or handed out by gf.gn are _Guarded proxies, procfunc is never mutated; so are the "
                     "values fn and the program helpers it calls read from their globals / closure cells / "
                     "defaults -- ProcNodes, procfunc / runtime-package modules and functions, tuples / lists / "
                     "dicts holding them -- fn and each helper being called as a new function over the same code; "
                     "known gaps, not guarded: values reached through attributes of the program's own objects and "
                     "functools-wrapped callables (partial / lru_cache); every write fn makes keeps Python's "
                     "meaning or raises TypeError, none is lost -- a closure cell is the program's own unless its "
                     "value holds gf.gn values, so `nonlocal` writes to it land; a function (fn, a helper it "
                     "calls, or code nested in them) that assigns / deletes a `global`, or a `nonlocal` whose "
                     "value holds gf.gn values, raises when called; changing a stored list / dict that holds gf.gn "
                     "values (append, item set,...) raises; a guarded value a kept write stores behaves as the "
                     "real one once fn has returned); tube's fn gets a Python float per centreline point. Every "
                     "form must be >= 0 at every control point: a number / list value as written, a field or fn(t) "
                     "result by an immediate probe (Attribute Statistic Min on the path's control points, read "
                     "through words/query._probe; a separate evaluation, the word's graph is unchanged), else "
                     "ValueError (the interpolation between control points is the spline's: Catmull-Rom can still "
                     "dip below a control value). path and profile are single GN curve values: a MeshCoder curve "
                     "(gf.bezier, gf.spiral, gf.ngon, a dual rect / arc taking the MeshCoder route) or a CAD piece "
                     "list raises TypeError, as do one-sided caps ('start' / 'end'). A list needs one value per "
                     "control point of the path (counted by an immediate probe, else ValueError) and is the field "
                     "sum_i (Index == i) * r_i. radius unset = v0",
        "node_inputs": {
            "GeometryNodeSetCurveRadius": _SR, "GeometryNodeInputRadius": {"props": {}, "inputs": {}},
            "GeometryNodeCurveToMesh": _CTM,
            "GeometryNodeSplineParameter (fn form)": {"props": {}, "inputs": {}},
            "GeometryNodeInputIndex (list form)": {"props": {}, "inputs": {}},
            "FunctionNodeCompare (list form, one per value)": {
                "props": {"data_type": "INT", "operation": "EQUAL", "mode": "ELEMENT"},
                "inputs": {"A[0]": "<link: Index>", "B[0]": "<i>"}},
            "ShaderNodeMath (list form: MULTIPLY then ADD per value)": {
                "props": {"operation": "<MULTIPLY | ADD>", "use_clamp": False},
                "inputs": {"Value[0]": "<link | 0.0>", "Value[1]": "<link | r_i>", "Value[2]": 0.0}}}},
    ("tube", "r=fn / list"): {
        "semantics": "r = a per-POINT list (interp catmull_rom / linear: one value per path point; bezier: one per "
                     "anchor P0, P3,...), linear along each span's parameter, a rounded corner's arc at its "
                     "point's value; or fn(t), a Python callable called with t = the arc-length fraction of the "
                     "evaluated centreline (0 at the start, 1 at the end) as a Python FLOAT, returning a number >= "
                     "0 (sweep's fn(t) gets a GN field instead: FEATURE_LOWERINGS sweep.radius). profile= with a "
                     "list / fn r: TypeError; a scalar r = v0",
        "node_inputs": {"PY island": {"props": {}, "inputs": {
            "rings": "<the unit rings scaled by r_i>", "closed": "<closed>", "caps": "<caps and not closed>"}}}},
    ("place", "matrix"): {
        "semantics": "matrix = a 4 x 4 affine matrix (rows: nested sequences, mathutils Matrix or numpy (4, 4); "
                     "last row (0, 0, 0, 1), else ValueError) or a GN matrix socket, applied as written: Transform "
                     "Geometry in Matrix mode with all 16 entries through Combine Matrix. Exclusive with at / "
                     "rotation / scale (TypeError); a list of profile pieces is placed piece by piece; a MeshCoder "
                     "curve Spec raises TypeError (no GN form); a dual value placed by a matrix is GN-only. L1 "
                     "(G6). runtime.decompose_place(M) gives (at, rotation XYZ, scale) or None (sheared / "
                     "projective; DECOMPOSE_TOL relative to max(1, the largest entry of the LINEAR part), never to "
                     "the translation). Signs: the fewest negative scales -- none when det > 0 (a half turn is "
                     "rotation (0, 0, pi), never two mirrors), exactly one when det < 0 -- then the rotation "
                     "closest to the identity (largest trace), ties to the earlier axis; a signed-permutation "
                     "linear part (diagonal, quarter / half turns, axis mirrors) is snapped exact first (Z mirror: "
                     "rotation 0, scale (s, s, -s); Rz(a) diag(1, 1, -1): rotation (0, 0, a), scale (1, 1, -1)); "
                     "no -0.0",
        "node_inputs": {"FunctionNodeCombineMatrix": _MTX, "GeometryNodeTransform": _TFM}},
    ("cone", "along"): {
        "semantics": "cone(r1, r2, along=(a, b), segments=64): the axis from a (radius r1) to b (radius r2) -- Curve "
                     "Line a -> b, Set Curve Radius = Mix(r1, r2, Spline Parameter Factor) (r1 at a, r2 at b exactly), "
                     "Curve to Mesh of a unit Curve Circle of `segments` points with Scale <- Radius and Fill Caps on "
                     "(cylinder(along=)'s chain with the radius varying).  A literal 0 radius (a pointed cone): that "
                     "end's ring is `segments` coincident points (Curve to Mesh's vertices are ring-major: the ring at "
                     "a is Index < segments, the ring at b Index >= segments), merged into ONE apex by Merge by "
                     "Distance restricted to that ring (Distance CONE_TIP_MERGE; the selected points coincide exactly, "
                     "so any positive distance gives the same mesh: Blender 5.0.1 does not merge at distance 0), which "
                     "also drops that end's zero-area cap: the primitive cone's counts (segments + 1 vertices, segments "
                     "triangles + one cap).  r1 == r2 == 0: ValueError (a line); a radius given as a GN socket is not "
                     "inspected.  h / at / rotation / scale / bevel with along: TypeError",
        "node_inputs": {
            "GeometryNodeCurvePrimitiveLine": {"props": {"mode": "POINTS"}, "inputs": {"Start": "<a>", "End": "<b>"}},
            "GeometryNodeSplineParameter": {"props": {}, "inputs": {}},
            "ShaderNodeMix": {"props": {"data_type": "FLOAT", "factor_mode": "UNIFORM", "blend_type": "MIX",
                                        "clamp_factor": True, "clamp_result": False},
                              "inputs": {"Factor[0]": "<link: Factor>", "A[0]": "<r1>", "B[0]": "<r2>"}},
            "GeometryNodeSetCurveRadius": _SR, "GeometryNodeInputRadius": {"props": {}, "inputs": {}},
            "GeometryNodeCurvePrimitiveCircle": {"props": {"mode": "RADIUS"},
                                                 "inputs": {"Resolution": "<segments>", "Radius": 1.0}},
            "GeometryNodeCurveToMesh": dict(_CTM, inputs=dict(_CTM["inputs"], **{"Fill Caps": True})),
            "GeometryNodeInputIndex (zero-radius end)": {"props": {}, "inputs": {}},
            "FunctionNodeCompare (zero-radius end)": {
                "props": {"data_type": "INT", "operation": "<LESS_THAN (r1 == 0) | GREATER_EQUAL (r2 == 0)>",
                          "mode": "ELEMENT"},
                "inputs": {"A[0]": "<link: Index>", "B[0]": "<segments>"}},
            "GeometryNodeMergeByDistance (zero-radius end)": {"props": {}, "inputs": {
                "Geometry": "<link: Curve to Mesh>", "Selection": "<link: Compare>", "Mode": "All",
                "Distance": CONE_TIP_MERGE}}}},
    ("lathe", "axis"): {
        "semantics": "axis 'X' / 'Y': the lathe built about Z (v0, either route), then the exact cyclic "
                     "permutation AXIS_PERMUTATION (Transform Geometry, Matrix mode: no float sin / cos) -- 'X': "
                     "local x, y, z -> world Y, Z, X; 'Y': -> Z, X, Y -- and only then rotation= / at=. axis 'Z' "
                     "(written or not) = v0",
        "node_inputs": {"FunctionNodeCombineMatrix": _MTX, "GeometryNodeTransform": _TFM}},
    ("lathe", "at / rotation"): {
        "semantics": "on the (r, z) point-profile route: gf.place(<lathe>, at=, rotation=) exactly, after an axis "
                     "permutation; zero values = v0 (G5). On a MeshCoder curve profile at= / rotation= are v0 "
                     "(MeshCoder's own placement) unless axis= is given (then: revolve unplaced, permutation, "
                     "gf.place)",
        "node_inputs": {"GeometryNodeTransform": {"props": {}, "inputs": {
            "Geometry": "<link>", "Translation": "<at>", "Rotation": "<rotation>", "Scale": (1.0, 1.0, 1.0)}}}},
    ("lathe", "pieces"): {
        "semantics": "radius= R is REQUIRED (the v0 revolve's path radius: a full turn's float32 surface depends "
                     "on it; TypeError without it or for a non-number; ValueError unless finite and > 0 -- R <= 0 "
                     "moved the profile by -2R / made no faces). a profile with any other piece (placed / "
                     "computed) takes the TRANSFORM route: one Transform Geometry of the joined pieces (scale (1, "
                     "-1, 1), translation (-R, 0, 0)) + Reverse Curve on cyclic splines (float32: (r + R) - R can "
                     "move a point by 1 ulp of R); there every piece must be a CURVE value -- a curve source node "
                     "(Curve Line / Arc / Circle / Bezier Segment / Quadratic Bezier / Quadrilateral / Spiral / "
                     "Star, Mesh to Curve, Points to Curves) or a curve / geometry op whose geometry input is one "
                     "(Transform, Set Position, Join, Reverse / Resample / Fillet / Subdivide / Trim Curve, Spline "
                     "Type, Set Handles, Set Spline Cyclic / Resolution, Set Curve Radius / Tilt / Normal / Handle "
                     "Positions, Merge by Distance, Delete Geometry): gf_ns._LATHE_CURVE_SOURCES / "
                     "_LATHE_CURVE_OPS -- else TypeError naming the piece (a mesh piece's edges would be revolved "
                     "through Mesh to Curve). A piece point with r < 0 (the profile crossing the axis) is not "
                     "checked: as on the point route it turns at |r| on the far side of the axis, faces reversed "
                     "-- the writer's error, not a second meaning. axis= / at= / rotation= as on the point route "
                     "(after the revolve). A MeshCoder curve profile and a list of (r, z) points keep their "
                     "routes. An empty profile raises ValueError on every route (the point route made a 0-face "
                     "ring); a list mixing CAD pieces and (r, z) points, or a point holding a GN value, raises "
                     "TypeError naming the item.",
        "node_inputs": {
            "GeometryNodeCurvePrimitiveLine": {
                "props": {"mode": "POINTS"}, "inputs": {"Start": "<(r0 - R, -z0, 0)>", "End": "<(r1 - R, -z1, 0)>"}},
            "GeometryNodeCurveArc": {
                "props": {"mode": "RADIUS"}, "inputs": {"Resolution": "<the piece's>", "Radius": "<r>",
                                                        "Start Angle": "<-start>", "Sweep Angle": "<-sweep>",
                                                        "Connect Center": False, "Invert Arc": False}},
            "GeometryNodeCurvePrimitiveCircle": {
                "props": {"mode": "RADIUS"}, "inputs": {"Resolution": "<the piece's>", "Radius": "<r>"}},
            "GeometryNodeTransform": {
                "props": {}, "inputs": {"Geometry": "<link: the piece>", "Translation": "<(cx - R, -cz, 0)>"}},
            "GeometryNodeTransform (transform route, the joined pieces)": {
                "props": {}, "inputs": {"Geometry": "<link: Join Geometry>", "Translation": "<(-R, 0, 0)>",
                                        "Scale": (1.0, -1.0, 1.0)}},
            "GeometryNodeReverseCurve (transform route)": {
                "props": {}, "inputs": {"Curve": "<link: Transform Geometry>",
                                        "Selection": "<link: Is Spline Cyclic>"}}}},
    ("rect", "angle"): {
        "semantics": "angle with radius 0: the polygon of the four corners turned about the centre, then moved to "
                     "at (v0); a turned rect is never a MeshCoder dual value unless plain (radius 0, at default)",
        "node_inputs": {"GeometryNodeTransform": {"props": {}, "inputs": {
            "Geometry": "<link: a piece>", "Translation": "<(at, 0)>", "Rotation": "<(0, 0, angle)>",
            "Scale": (1.0, 1.0, 1.0)}}}},
    ("ngon", "at / angle"): {
        "semantics": "ngon(n, r, at=(x, y), angle=a) = the MeshCoder Spec placed in the sketch plane, Spec('ngon', "
                     "at=(x, y, 0), rotation=(0, 0, a)): the curve gf.place(gf.ngon(n, r), at=(x, y, 0), rotation=(0, "
                     "0, a)) makes, realised in the world by a MeshCoder island (loft section, fill_grid, sweep path); "
                     "as a sweep / lathe PROFILE (MeshCoder draws a profile in the path's frame and ignores its "
                     "placement) it raises TypeError, and it is not placed again (gf.place of a MeshCoder Spec: "
                     "TypeError); zero at / angle = the v0 ngon (G5)",
        "node_inputs": {"MeshCoder Spec": {"props": {}, "inputs": {"kind": "ngon", "at": "<(x, y, 0)>",
                                                                   "rotation": "<(0, 0, angle)>",
                                                                   "scale": (1, 1, 1)}}}},
    ("loft", "ruled"): {
        "semantics": "ruled=True: sections = closed lists of 3-D points with the same number of points (as smooth="
                     "True); consecutive sections joined point by point by straight quads (OpenCASCADE's ruled "
                     "ThruSections between polylines), no intermediate rings; caps / flip as the bridge and smooth "
                     "lofts (n-gon end caps, outward by signed volume, flip reverses); a bridge keyword (cuts / "
                     "smoothness / shape / twist / interp / profile_shape) or smooth / samples with ruled: TypeError; "
                     "ruled=False = v0",
        "node_inputs": {"PY island": {"props": {}, "inputs": {
            "rings": "<the sections' own points>", "closed": False, "caps": "<caps>", "flip": "<flip>"}}}},
    ("instances", "path"): {
        "semantics": "instances(item, path=p): one copy of item at every EVALUATED point of the GN curve p (Curve to "
                     "Points, mode EVALUATED: the curve's own resolution), Instance on Points with rotation= / scale= "
                     "as written (NOT aligned to the curve; a per-instance field may be given), Realize Instances.  p "
                     "is a GN curve value (a point list is at=; a MeshCoder curve has no GN form; a CAD piece list: "
                     "TypeError); at= and path= together: TypeError",
        "node_inputs": {
            "GeometryNodeCurveToPoints": {"props": {"mode": "EVALUATED"}, "inputs": {"Curve": "<link: p>"}},
            "GeometryNodeInstanceOnPoints": {"props": {}, "inputs": {
                "Points": "<link: Points>", "Selection": True, "Instance": "<link: item>", "Pick Instance": False,
                "Instance Index": 0, "Rotation": "<rotation>", "Scale": "<scale>"}},
            "GeometryNodeRealizeInstances": {"props": {}, "inputs": {
                "Geometry": "<link: Instances>", "Selection": True, "Realize All": True, "Depth": 0}}}},
    ("thicken", "even / rim"): {
        "semantics": "even= / rim= off their defaults (even False, rim True; by value, G5): v0's Solidify island "
                     "with EVERY SOLIDIFY input written (SOLIDIFY_PINNED + thickness, offset, use_even_offset = "
                     "even, use_rim = rim); never the replay of a fresh MeshCoder sweep (off-default flags are "
                     "'anything else')",
        "node_inputs": {"SOLIDIFY modifier": {"props": dict(SOLIDIFY_PINNED, thickness="<t>", offset="<offset>",
                                                            use_even_offset="<even>", use_rim="<rim>"),
                                              "inputs": {}}}},
    ("fill_grid", "span"): {
        "semantics": "span=k: MeshCoder's grid fill with span=k, offset=0 and use_interp_simple=True written "
                     "(MeshCoder's own call writes only use_interp_simple, so Blender computes the span); span "
                     "unset = v0",
        "node_inputs": {"bpy.ops.mesh.fill_grid": {"props": {}, "inputs": {"span": "<k>", "offset": 0,
                                                                          "use_interp_simple": True}}}},
    ("round_corners", "mode='radius'"): {
        "semantics": "mode='radius' (the registry default): GN Fillet Curve in POLY mode on a GN curve value -- Radius r, "
                     "Count = segments points per corner, Limit Radius off (all written); a MeshCoder curve rounds with "
                     "mode='offset', a CAD piece list has no corners between its pieces: TypeError",
        "node_inputs": {"GeometryNodeFilletCurve": {"props": {}, "inputs": {
            "Curve": "<link: the curve>", "Radius": "<r>", "Limit Radius": False, "Mode": "Poly",
            "Count": "<segments>"}}}},
    ("fill", "3-D loop"): {
        "semantics": "<seledit.fill3d: WORD_MODULES_V1['seledit']['helpers']['fill3d']>",
        "node_inputs": {}},
    ("mesh", "edges"): {
        "semantics": "vertex / edge identical to a bpy object made by from_pydata(V, E, []), measured). F not "
                     "empty with edges= -> ValueError (a mesh with faces gets its edges from its faces: one "
                     "spelling), edges=[] -> ValueError (that is gf.mesh(V, [])), a malformed edge (not a pair of "
                     "ints, out of range, a loop i == i) -> ValueError / TypeError; edges=None (or unset) = v0, "
                     "the pf.shape.mesh(V, F) call itself. an edge-only mesh is an INTERMEDIATE (mesh to curve, "
                     "extrude_mesh mode='EDGES',...), never a program's final result -- glTF export writes no "
                     "loose edge, so the GLB would be empty with status ok: the shared entry (gf_ns._run_entry, "
                     "both modes) refuses a program in which gf.mesh(edges=) ran and whose final result is a "
                     "faceless mesh object (_EdgeOnlyResultRefused)",
        "node_inputs": {"bpy.types.Mesh.from_pydata": {"props": {}, "inputs": {
            "vertices": "<V as float tuples>", "edges": "<E as int pairs>", "faces": "<[]: no face>",
            "shade_flat": True}},
            "bpy.types.Mesh.update": {"props": {}, "inputs": {}}}},
}

def _read_words_v1():
    path = __import__("os").path.join(__import__("os").path.dirname(__file__), "registry_data", "words_v1.literal")
    try:
        with open(path, encoding="utf-8") as f:
            return _ast.literal_eval(f.read())
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"registry: the generated block {path} is missing or not a Python literal "
                           f"({type(e).__name__}: {e}): the payload is incomplete; reinstall geofunc") from e


WORD_MODULES_V1 = _read_words_v1()
del _read_words_v1


def _apply_word_modules():
    """versions['v1'] of the wired words from WORD_MODULES_V1 (the modules' own tables), the feature lowerings into
    versions['v0']['features'] (fill's 3-D loop: seledit.fill3d), tex's kind table.  a module table keyed by
    version ({'v1': ...}: cad_sweep / cad_shell) is read at its 'v1'; a word of V1_COMPOSITION gets the composed
    record (the rule + every contributing module's semantics / node_inputs under `parts`)"""
    def _v1_of(x):
        return x["v1"] if isinstance(x, dict) and set(x) == {"v1"} else x
    parts = {}
    for mod, d in WORD_MODULES_V1.items():
        for name, rec in d.get("words", {}).items():
            v1 = {"semantics": _v1_of(rec["semantics"]), "node_inputs": _v1_of(rec["node_inputs"]),
                  "module": f"{RUNTIME_PKG}.words.{mod}", "module_version": d.get("version")}
            if d.get("entry"):
                v1["island_entry_node_inputs"] = d["entry"]
            if name == "tex" and d.get("tex_kinds"):
                v1["kinds"] = d["tex_kinds"]
            parts.setdefault(name, []).append((mod, v1))
    for name, got in parts.items():
        comp = V1_COMPOSITION.get(name)
        if len(got) > 1 and comp is None:
            raise ValueError(f"registry: gf.{name}@v1 is exported by {[m for m, _ in got]}: a V1_COMPOSITION rule is "
                             "required (never 'the later module wins')")
        if comp is None:
            v1 = got[0][1]
        else:
            assert sorted(m for m, _ in got) == sorted(comp["modules"]), (name, got, comp)
            v1 = {"semantics": f"composed (V1_COMPOSITION, runtime): v0 when {comp['v0_when']}; {comp['rule']}",
                  "node_inputs": {f"{RUNTIME_PKG}.words.{m}": r["node_inputs"] for m, r in got},
                  "module": " + ".join(f"{RUNTIME_PKG}.words.{m}" for m, _ in got),
                  # a string (readers hash it); per module under `parts`
                  "module_version": " + ".join(r["module_version"] for m, r in got),
                  "parts": {m: {"semantics": r["semantics"], "module_version": r["module_version"]} for m, r in got},
                  "composition": dict(comp)}
        if name in V1_RUNTIME_NOTES:
            v1["runtime"] = V1_RUNTIME_NOTES[name]
        old = WORDS[name].versions.get("v1", {})
        if old.get("hold"):
            v1["hold"] = old["hold"]
        WORDS[name].versions["v1"] = v1
    for (word, feat), rec in FEATURE_LOWERINGS.items():
        rec = dict(rec)
        if (word, feat) == ("fill", "3-D loop"):
            h = WORD_MODULES_V1.get("seledit", {}).get("helpers", {}).get("fill3d")
            if h:
                rec = {"semantics": h["semantics"], "node_inputs": h["node_inputs"],
                       "module": f"{RUNTIME_PKG}.words.seledit (fill3d)"}
        WORDS[word].versions.setdefault("v0", {}).setdefault("features", {})[feat] = rec


_apply_word_modules()


GF3_UNWIRED = {}
GF3_WIRED = {
    "ripple": "words/modifier.py",
    "blend": "words/organic.py",
    "coil": "words/organic.py",
    "scatter": "words/points.py",
    "ellipse": "words/cad_curve.py", "spline": "words/cad_curve.py",
    "text": "words/cad_curve.py", "offset2d": "words/cad_shell.py",
    "hole": "words/cad_shell.py", "shell": "words/cad_shell.py",
    "helix": "words/cad_sweep.py", "polar": "words/cad_sweep.py",
}
FEATURE_HOLDS = {}
FEATURE_HOLDS_RELEASED = {
    ("sweep", "frame"): "words/cad_sweep.py",
    ("sweep", "tilt"): "words/cad_sweep.py",
    ("sweep", "corner"): "words/cad_sweep.py",
    ("solid", "draft"): "words/cad_sweep.py / cad_loft.py",
    ("solid", "twist_angle"): "words/cad_sweep.py",
    ("solid", "join"): "words/cad_loft.py",
    ("loft", "resampling"): "words/cad_loft.py",
    ("offset2d", "open profile"): "words/cad_shell.py",
    ("chamfer", "d2"): "edge_ops.py chamfer_asym",
    ("chamfer", "face"): "edge_ops.py chamfer_asym",
}


FEATURE_HOLDS_DOC_ONLY = frozenset()


def _hold_text(word, where):
    if where is None:
        return (f"gf3 word with no implementation (milestone {WORDS[word].milestone}): not served by the runtime, "
                "held until implemented and wired")
    return (f"gf3 word implemented in {where} but not wired into runtime.py: not "
            "served, so held until its module joins WORD_MODULES")


for _n, _where in GF3_UNWIRED.items():
    assert WORDS[_n].stage == "gf3" and not WORDS[_n].hold, _n
    WORDS[_n].hold = _hold_text(_n, _where)
for (_w, _f) in list(FEATURE_HOLDS) + list(FEATURE_HOLDS_RELEASED):
    assert _f in WORDS[_w].features and WORDS[_w].features[_f][1] == "gf3", (_w, _f)
assert FEATURE_HOLDS_DOC_ONLY <= set(FEATURE_HOLDS)
assert not set(GF3_UNWIRED) & set(GF3_WIRED) and not set(FEATURE_HOLDS) & set(FEATURE_HOLDS_RELEASED)


# ---------------------------------------------------------------------------------------------------------------
# 5.12 selectors
# ---------------------------------------------------------------------------------------------------------------
class Selector:
    def __init__(self, name, signature, form, lowering, since="0.1", decision=None, layer="L0", layer_rule=None):
        self.name, self.signature, self.form, self.lowering = name, signature, form, lowering
        self.params = parse_signature(signature)
        self.stage, self.status = "gf2", "N"
        self.since, self.decision = since, decision        # spec version that added it; its decision id (v0.2)
        self.layer = layer      # lowest layer whose texts may use it (v0.2: where = L1; L0)
        self.layer_rule = layer_rule    # when a use of the selector needs a higher layer (gf_lint infers it)

    def to_dict(self):
        return {"name": self.name, "signature": self.signature, "form": self.form, "lowering": self.lowering,
                "stage": self.stage, "status": self.status, "since": self.since, "decision": self.decision,
                "layer": self.layer, "layer_rule": self.layer_rule}


SELECTORS = {s.name: s for s in (
    Selector("all", "", "combine", "all elements of the consuming op's domain"),
    Selector("tag", "name", "source", "read gf_tag (name -> program string table integer)"),
    Selector("role", "name", "source", "read gf_role (solid top/bottom/side, lathe side/cap, sweep side/start/end, "
                                       "box +X..-Z)"),
    Selector("seam", "a=None, b=None", "source", "read gf_seam (Mesh Boolean intersecting edges)"),
    Selector("between", "a, b", "source", "common edges of two tagged faces (segment provenance, spec 6.1)"),
    Selector("parallel", "axis", "geometry", "STRAIGHT edges parallel to axis (CadQuery |Z, LINE edges only: circular "
             "edges excluded); faces: PLANAR faces (is_planar) with the normal parallel"),
    Selector("perpendicular", "axis", "geometry", "edges perpendicular to axis (CadQuery #Z); faces: normal "
             "perpendicular to the axis; straight edges / planar faces only (is_planar); ANG_TOL", since="0.2",
             decision="CadQuery-style selection"),
    Selector("normal", "axis", "geometry", "PLANAR faces (is_planar) whose normal is the signed axis (>Z face "
             "form)"),
    Selector("extreme", "axis", "geometry", "farthest along the signed axis (>Z); ties within SEL_TOL (absolute, "
             "program units); facet centres on curved faces and edge MIDPOINTS (CadQuery: Center(), spec 12 Q5 / "
             "Q21)"),
    Selector("sharp", "angle", "geometry", "edge angle > angle + 1e-6 rad"),
    Selector("circular", "", "metadata", "edges from a circle / arc profile segment or on a cylinder / cone / lathe "
             "circumference (CadQuery %CIRCLE): read from construction metadata (face attributes gf_crv / gf_cax / "
             "gf_cax2 written by the constructs and edge ops), never guessed by fitting: an edge of a gf_crv = 1 face "
             "perpendicular (CIRC_TOL) to its gf_cax or gf_cax2, or an edge between a sphere face and a known-flat "
             "face (sphere_plane_circular)", since="0.2", decision="CadQuery-style selection"),
    Selector("boundary", "", "geometry", "boundary (non-manifold open) edges"),
    Selector("loose", "", "geometry", "loose elements"),
    Selector("grow", "sel, n=1", "combine", "grow a selection by n rings"),
    Selector("edges_of", "face_sel", "domain", "face -> edge: every boundary edge of the selected faces (GN face -> "
             "edge boolean domain adaptation; CadQuery faces('>Z').edges()); a FACE Sel given to an edge op is never "
             "converted implicitly", since="0.2", decision="CadQuery-style selection"),
    Selector("where", "fn", "geometry", "per-element predicate: fn(p) gets numpy columns of the consumer's domain "
             "and returns a bool array (or a scalar): p.x / p.y / p.z / p.center = element positions (vertices, "
             "edge midpoints, face centres); EDGE also p.length (edge lengths), FACE also p.area (sel.py _Pos; "
             "nothing else: no direction / dihedral / normal field). Layer: L0 when the predicate reads only these "
             "numpy columns (Python operators / comparisons / abs / & | ~ on them); a predicate that reads a gf.gn "
             "field is L1",
             layer="L0", layer_rule="L0 when fn reads only p.x / p.y / p.z / p.center / p.length / p.area (numpy); "
                                    "L1 when fn reads a gf.gn / gf.tex value (gf_lint: the gf.gn namespace makes the "
                                    "row L1 wherever it is used; np.* calls keep G2's L2a)"),
)}

# ---------------------------------------------------------------------------------------------------------------
# retired / rejected (spec 5.13): never in a gf training target
# ---------------------------------------------------------------------------------------------------------------
RETIRED = {
    "prim": None, "lower": None, "B": None, "rounded_rect_points": None, "superellipse_points": None,
    "spline_points": None, "part": "box / cylinder / cone / sphere / torus / icosphere / grid / ngon",
    "face": "fill", "prism": "solid", "revolve": "lathe", "rounded_rect": "rect", "oval": "ellipse",
    "legs_grid": "loop / array (literal values)", "stack_line": "array (literal values)",
    "ring": "torus(R, r, segments=32, rings=10)", "tube_bezier": "sweep(qbezier(...), circle(r, segments=12))",
    "hollow_box": "cut(box(size), [box(inner, at=shift)])",
    "WELD": None, "CIRCLE_RES": None, "ARC_RES_FULL": None, "MIN_ARC_RES": None,
}

# bridge namespaces, not part of the language (spec 4.3): the procfunc objects pf.x / pf.ops / pf.shape
BRIDGES = {"x": "pf.x", "ops": "pf.ops", "v0": "pf.shape"}
GN_EXTRA = ("fn", "Vector", "Euler", "Color", "Node", "Value", "Mesh", "Curve", "Volume", "PointCloud", "Instances")
GN_PROCFUNC = ()
#                           scan: n2_other_roots = {}); a later source that does adds it here
# exact Blender node OPTIONS of gf.gn bindings that procfunc
# 0.35.1's signature has no parameter for, "<mod>.<binding>" -> {keyword: record}.  The default is the v0 node (every
# existing row; the keyword written at its default is the same call, G5).  geofunc_rt/gf_ns._GN_OPTION_IMPLS
# implements them over BOTH gf.gn backends (procfunc / geofunc_rt/gn_v0: the facade's gf.gn.geo is a module whose
# other names are the backend's own objects); the generated bindings (geofunc_rt/gn_v0) are unchanged.
GN_NODE_OPTIONS = {
    "geo.input_normal": {
        "legacy_corner_normals": {
            "default": True, "values": [True, False], "node": "GeometryNodeInputNormal",
            "property": "legacy_corner_normals", "keyword_only": True,
            "semantics": "Blender 5.0's Input Normal property 'Legacy Corner Normals'. False = the node with the "
                         "flag False (Blender 5.0's corner normals, which follow the smooth / sharp shading), the "
                         "semantics of a Blender 5.0 script's own Input Normal. Only the face-corner value "
                         "differs; point / face values are the same.",
            "lowering_true": "the backend binding itself (Class A: the v0 graph)",
            "lowering_false": "words/field.input_normal_50: a Group node calling the bpy node group "
                              "'gf_input_normal_5_0' = Input Normal (legacy_corner_normals False) -> Group Output "
                              "'Normal' (vector), built with bpy when the core constructs the Group node; vertex-identical to "
                              "the direct node (measured)",
            "node_inputs": {"GeometryNodeInputNormal": {"props": {"legacy_corner_normals": "<legacy_corner_normals>"},
                                                        "inputs": {}},
                            "GeometryNodeGroup (False)": {"props": {"node_tree": "<gf_input_normal_5_0>"},
                                                          "inputs": {}}}}}}
