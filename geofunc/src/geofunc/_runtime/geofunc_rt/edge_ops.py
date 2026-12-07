"""GeoFunc native edge operations: fillet / chamfer / tag on today's pf values (spec sections 5.6, 5.8 `tag`,
6.1, 6.2, 6.3, 8.3, 8.4).

What this module adds, and where it plugs in
--------------------------------------------
Bound ONLY by the executor (never through the pf prelude):

Attributes (spec section 3 / 6.1)
    gf_tag   FACE INT    construct name tag (program-level string table, ids 1.. in order of first use; 0 = none)
    gf_seg   FACE INT    profile-SEGMENT tag of a swept side face (spec 6.1.1; written by the `solid`, `revolve` and
                         `sweep` twins (19a), natively by loft@v1 / sweep@v1 / solid(draft=); its own attribute so a
                         body tag never erases it); on profile curves `tag` writes gf_seg CURVE INT
    gf_role  FACE INT    construct role (sel.ROLES: top / bottom / side / cap / start / end / +X ... -Z)
    gf_sg    FACE INT    SMOOTH GROUP: > 0 a group id (program-level counter), -1 known and in no group, 0 unknown
    gf_sga   FACE FLOAT  the group's measured largest dihedral between two of its faces (rad)
    gf_sgt   FACE FLOAT  the group's measured largest TANGENT dihedral to a face outside it (rad; fillet strips)
    gf_seam  EDGE BOOL   THIS boolean's Intersecting Edges (EXACT; the last boolean's only)
    gf_crv   FACE INT    2 = the face lies on a sphere (uniform-scale `sphere`: a plane cuts it in a circle);
                         1 = the face is swept by a circle / arc (solid sides of co-circular segments, cylinder / cone /
                         straight tube sides, lathe / revolve sides, fillet strips, chamfer strips along a circular
                         edge): construction metadata for sel.circular(); -1 = KNOWN FLAT (solid caps and
                         straight-segment sides, box faces, primitive caps, prism sides, lathe / revolve faces normal
                         to the axis, partial-sweep caps, chamfer strips between two known-flat faces: sel's PLANAR
                         RULE); 0 = no construction fact
    gf_cax   FACE FLOAT_VECTOR  that circle's axis (extrusion direction, primitive / revolve axis, the filleted edge)
    gf_cax2  FACE FLOAT_VECTOR  a second circle axis (a fillet strip along a CIRCULAR edge is a torus patch: its rails
                         are circles about the rim's axis); zero = none (written only where a strip needs it)
    gf_eop   FACE INT    the edge op that made the face: 1 fillet strip, 2 fillet corner patch, 3 chamfer, 0 none
    gf_w     EDGE FLOAT  the Bevel weight (transient, removed after the island)

SOFT MODEL (spec 6.1 (4), 6.2).  Softness lives on FACES, never on edges: GN Mesh
Boolean EXACT copies an output edge's attributes from its original edge only when it has one and leaves the rest
uninitialised (garbage that changes from one process to the next: 7 of 51 measured CAD rows had a
default-scope fillet that differed across processes), while every output FACE has an original face and copies its
attributes exactly.  An edge with two faces f0, f1 and dihedral phi (angle between the face normals) is soft when
    same group  (gf_sg0 == gf_sg1 > 0):  phi <= GROUP_SLACK * gf_sga + GROUP_TOL      (subdivision of one surface)
    other known (gf_sg0 or gf_sg1 != 0): phi <= GROUP_SLACK * max(gf_sgt) + GROUP_TOL (tangent junction)
    both unknown (gf_sg0 == gf_sg1 == 0): phi <= SOFT_INFER_MAX (profile 'infer'; never under 'attr')
and never when the edge is a boolean seam (gf_seam).  Constructs mark their smooth surfaces when the program uses
an edge word (per-program twins): solid (arc / circle chains, G1 junctions), cylinder /
cone / tube sides (>= SMOOTH_MIN_SIDES sides), sphere, torus, lathe / revolve (rotational subdivision + smooth
profile points), and every fillet / chamfer strip (rails, smooth cross edges, corner patches; tangent rails).
The budget check (gf_sga) rejects creases a group happens to contain (a closed profile with one sharp corner,
two copies of one value meeting at an old seam).
    Feature edges (spec 6.2) = manifold & ~soft & FEATURE_EPS < phi < pi - DEGENERATE_EPS.

Error semantics (spec 8.4): empty selection -> input returned unchanged + `empty_sel`; an edge whose faces are back
to back (phi > pi - DEGENERATE_EPS: zero-thickness fin, slit) is never a feature and is dropped from explicit
selections + `degenerate_edge`; corners Blender builds differently from OCC -> `fillet_corner` / `chamfer_corner`;
clamping (Blender would clamp, OCC fails) -> `clamp` event, result unclamped (a
statistic until it is calibrated against OCC); r <= 0 / segments < 1 -> raise.

Module level: stdlib + numpy (+ geofunc_rt.sel); bpy / mathutils / procfunc / pf modules are imported lazily, so
`import geofunc_rt.edge_ops` works in a conda interpreter for static use (constants, profiles, chord_segments).
"""
from __future__ import annotations

import math
import numbers
import sys as _sys

import numpy as np

from . import registry as _R
from . import sel as S
from . import _names


def layer(name):
    """the pf-layer module `name` ('cad' | 'asm' | 'mc' | 'mc_bpylib' | 'shape'): geofunc_rt/{cad,asm,mc, mc_bpylib}.py and the geofunc dispatch table (geofunc_rt/gf_ns._GF_SHAPE)."""
    import importlib
    if name == "shape":
        return importlib.import_module(_names.GF_NS)._GF_SHAPE
    return importlib.import_module(_names.mod(name))

VERSION = "gf_edge-2026-10-19b"
GEOM = "gf_edge_geom-2026-10-17c"
_G17A = "gf_edge_geom-2026-10-17a"
GEOM_OF = {"gf_edge-2026-10-13d": "gf_edge_geom-2026-10-13d", "gf_edge-2026-10-13e": "gf_edge_geom-2026-10-13d",
           "gf_edge-2026-10-17a": _G17A, "gf_edge-2026-10-17b": _G17A, "gf_edge-2026-10-17c": GEOM,
           "gf_edge-2026-10-18a": GEOM, "gf_edge-2026-10-19a": GEOM, "gf_edge-2026-10-19b": GEOM}
# per edge op: the geometry of each op under each label.  17a / 17c changed the CHAMFER only, so a
# record whose program used fillet / tag / twins (no chamfer) under 13d / 13e is as current as a 17c one: compare
# op_geom(label, op) for the ops a record used instead of GEOM.
_G13D = "gf_edge_geom-2026-10-13d"
OP_GEOM_OF = {"gf_edge-2026-10-13d": {"fillet": _G13D, "chamfer": _G13D, "other": _G13D},
              "gf_edge-2026-10-13e": {"fillet": _G13D, "chamfer": _G13D, "other": _G13D},
              "gf_edge-2026-10-17a": {"fillet": _G13D, "chamfer": _G17A, "other": _G13D},
              "gf_edge-2026-10-17b": {"fillet": _G13D, "chamfer": _G17A, "other": _G13D},
              "gf_edge-2026-10-17c": {"fillet": _G13D, "chamfer": GEOM, "other": _G13D},
              "gf_edge-2026-10-18a": {"fillet": _G13D, "chamfer": GEOM, "other": _G13D},
              "gf_edge-2026-10-19a": {"fillet": _G13D, "chamfer": GEOM, "other": _G13D},
              "gf_edge-2026-10-19b": {"fillet": _G13D, "chamfer": GEOM, "other": _G13D}}


def op_geom(label, op):
    """the geometry tag of edge op `op` ('fillet' / 'chamfer' / anything else = 'other') under edge_ops label `label`
    (an unknown label is its own geometry)"""
    m = OP_GEOM_OF.get(label)
    if m is None:
        return label
    return m.get(op, m["other"])


# per edge op: the version of the op's REFUSAL rule (which calls fire a refusal
# event such as chamfer_corner) under each label.  A label-only bump that moves refusals keeps the geometry (GEOM /
# op_geom) but makes the op's older records stale for any consumer that reads their events: 18a refuses one_tangent,
# so a 17c chamfer record (same GLB) lacks a refusal it would carry now.  Compare op_rule as well as op_geom.
_R13D = "edge_rule-2026-10-13d"                  # fillet / tag / twins: unchanged since 13d (fillet_corner statistic)
_RC13 = "edge_corners-13d"                       # chamfer 13d / 13e: chamfer_corner = edge_corners (a statistic)
_RC17A = "occ-7.9.3-chfi3d"                      # 17a
_RC17B = "occ-7.9.3-chfi3d+reflex"               # 17b / 17c: + one_reflex / two_reflex refused, two_near accepted
_RC18A = "occ-7.9.3-chfi3d+reflex+tangent"
OP_RULE_OF = {"gf_edge-2026-10-13d": {"chamfer": _RC13, "other": _R13D},
              "gf_edge-2026-10-13e": {"chamfer": _RC13, "other": _R13D},
              "gf_edge-2026-10-17a": {"chamfer": _RC17A, "other": _R13D},
              "gf_edge-2026-10-17b": {"chamfer": _RC17B, "other": _R13D},
              "gf_edge-2026-10-17c": {"chamfer": _RC17B, "other": _R13D},
              "gf_edge-2026-10-18a": {"chamfer": _RC18A, "other": _R13D},
              "gf_edge-2026-10-19a": {"chamfer": _RC18A, "other": _R13D},
              "gf_edge-2026-10-19b": {"chamfer": _RC18A, "other": _R13D}}
# 19a / 19b keep fillet / other at _R13D although their labels change what a selector reading a revolve's gf_seg or a
# GN sweep's roles selects: no stored record has such a selector under an older label (a count found 0 such
# rows), so no record is stale by it.  A
# record made under 19a with a multi-spline sweep path and role('start' / 'end') would be; none was made.


def op_rule(label, op):
    """the refusal-rule tag of edge op `op` under edge_ops label `label` (an unknown label is its own rule)"""
    m = OP_RULE_OF.get(label)
    if m is None:
        return label
    return m.get(op, m["other"])


def op_current(label, op):
    """True when a record of edge op `op` made under `label` has today's geometry AND today's refusal rule"""
    return op_geom(label, op) == op_geom(VERSION, op) and op_rule(label, op) == op_rule(VERSION, op)


FEATURE_EPS = S.FEATURE_EPS
SHARP_MARGIN = S.SHARP_MARGIN
# unknown faces: inferred soft up to the worst dihedral of pf's default UV sphere (32 x 16: the ring chords pull the
# facets in, so latitude dihedrals reach 2 pi / 32 / cos(pi / 32) = 11.30 deg) plus a margin
SOFT_INFER_MAX = 2.0 * math.pi / 32 / math.cos(math.pi / 32) + 1e-4
DEGENERATE_EPS = 1e-3         # rad: phi > pi - this = faces back to back (setback weight tan(phi / 2) > 2,000)
DEGENERATE_DIST = 1e-7        # x bbox diagonal: island exit collapses shorter edges / zero-area faces (_dissolve_degenerate)
GROUP_SLACK = 1.5             # smooth-group budgets: measured dihedral x this + GROUP_TOL (float noise, mild
GROUP_TOL = 1e-3              #   non-uniform scaling after the construct)
SMOOTH_MIN_SIDES = 8          # cylinder / cone / tube / revolve with fewer sides per turn: a prism (sharp sides)
WELD = _R.WELD
G1_TOL = 2e-3                 # rad: a profile junction is tangent (G1) when its turn <= half the arc step + this
SNAP_RADIUS_TOL = 1e-9        # relative: equal radii for junction / ball snapping
CHORD_TAU = 2e-4              # chord_segments: sagitta <= CHORD_TAU x diag (acceptance bound 5e-4)
CORNER_FACTOR = 2.3           # chord_segments: corner patches (>= 3 filleted edges at a vertex) err 2.3x the strip
CIRC_FIT_REL = 1e-6           # co-circular segment test: fit residual <= this x radius + FLOAT_POS x max |p|
FLOAT_POS = 2e-6              #   (positions come from float32 meshes: ~6e-8 x |p| rounding, 30x margin)
ATTR = dict(tag="gf_tag", role="gf_role", seg="gf_seg", group="gf_sg", group_max="gf_sga", tangent="gf_sgt",
            seam="gf_seam", w="gf_w", crv="gf_crv", cax="gf_cax", cax2="gf_cax2", eop="gf_eop")
# gf_eop (FACE INT) values: which edge op made a face (statistics / fillet-face metrics; not read by any selector)
EOP_FILLET, EOP_CORNER, EOP_CHAMFER = 1, 2, 3
SEGMENTS_PER = math.pi / 2    # fillet `segments` counts per 90 deg of turn

BEVEL_V1 = dict(
    affect="EDGES", offset_type="OFFSET", limit_method="WEIGHT", profile_type="SUPERELLIPSE", profile=0.5,
    use_clamp_overlap=False, loop_slide=True, mark_seam=False, mark_sharp=False, harden_normals=False,
    # FSTR_NEW only writes the WeightedNormal face-strength layer (the island's face-kind marker, removed after it):
    # no geometric effect (see _apply_bevel)
    face_strength_mode="FSTR_NEW", miter_outer="MITER_SHARP", miter_inner="MITER_SHARP", spread=0.1,
    vmesh_method="ADJ", angle_limit=math.radians(30.0), width_pct=0.0, use_clamp_overlap_check=True,
)
BEVEL_V0_DEFAULTS = dict(
    affect="EDGES", offset_type="OFFSET", limit_method="ANGLE", angle_limit=0.5235987901687622,
    profile_type="SUPERELLIPSE", profile=0.5, use_clamp_overlap=True, loop_slide=True, mark_seam=False,
    mark_sharp=False, material=-1, harden_normals=False, face_strength_mode="FSTR_NONE", miter_outer="MITER_SHARP",
    miter_inner="MITER_SHARP", spread=0.10000000149011612, vmesh_method="ADJ", segments=1, width=0.10000000149011612,
)
BEVEL_V1_CHAMFER = dict(loop_slide=False)
OP_DEFAULTS = {"fillet": dict(segments=8), "chamfer": dict(segments=1)}
SEGMENTS_MIN = {"fillet": 1, "chamfer": 1}       # per word (spec 8.4 says "< 3" generically: an open question)

PROFILES = {
    "native": {"fillet": "v1", "chamfer": "v1", "soft": "infer", "clamp_check": True},
    "fillet@v0": {"fillet": "v0", "chamfer": "v1", "soft": "infer", "clamp_check": True},
}
_STATE = {"profile": "native"}
_TAGS: dict = {}          # program-level string table: name -> id (1..)
_REG: dict = {}           # id(GN value) -> (value, bpy object): this module's island results
_GROUP = [0]              # program-level smooth-group counter
_N = [0]
EVENTS: list = []
STATS = {"islands": 0, "fillet": 0, "chamfer": 0, "tag": 0, "solid_tagged": 0, "prim_tagged": 0, "seg_tagged": 0,
         "snapped": 0, "groups": 0, "dissolved": 0}


# ===================================================================== state
def set_profile(name):
    if name not in PROFILES:
        raise ValueError(f"gf edge ops: unknown profile {name!r}; known {sorted(PROFILES)}")
    _STATE["profile"] = name


def profile():
    return dict(PROFILES[_STATE["profile"]], name=_STATE["profile"])


def reset():
    """Forget the previous program (the executor clears the scene before each program)."""
    _TAGS.clear()
    _REG.clear()
    _GROUP[0] = 0
    _N[0] = 0
    EVENTS.clear()
    _LAST_CALL.clear()
    for k in STATS:
        STATS[k] = 0


def tag_id(name, create=True):
    name = str(name)
    if name not in _TAGS and create:
        _TAGS[name] = len(_TAGS) + 1
    return _TAGS.get(name)


def _event(op, kind, **kw):
    """an edge-op event: this module's list (EVENTS) and -- -A2 -- the runtime's recorder, as the word modules' events are, so it reaches the status line (gf_rt.events "<op>:<kind>")"""
    EVENTS.append(dict(op=op, event=kind, **kw))
    rt = _sys.modules.get(_names.mod("runtime"))
    if rt is not None:
        try:
            rt.STATE.recorder.event(op, kind, dict(kw) or None)
        except Exception:  # noqa: BLE001  (an event never fails a program)
            pass


def _modpin():
    """geofunc_rt/modpin.py (every modifier pinned to Blender 5.0.1's defaults when it is made)"""
    from . import modpin
    return modpin


def _event_local(op, kind, **kw):
    """an event in EVENTS only: for a caller that records it in the runtime's recorder itself (cad_shell._event)"""
    EVENTS.append(dict(op=op, event=kind, **kw))


def _srepr(x):
    """a deterministic payload for events (selectors print without addresses: sel.Sel.__repr__)"""
    return repr(x) if isinstance(x, S.Sel) or x is None else type(x).__name__


def new_groups(n):
    """n fresh smooth-group ids (program order: deterministic)"""
    first = _GROUP[0] + 1
    _GROUP[0] += int(n)
    STATS["groups"] += int(n)
    return np.arange(first, first + int(n), dtype=np.int64)


# ===================================================================== mesh snapshot
class MeshData:
    """numpy snapshot of a bpy mesh in world coordinates (the object's matrix must be identity)."""

    def __init__(self, me):
        self.me = me
        nV, nE, nF, nC = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
        self.n_verts, self.n_edges, self.n_faces = nV, nE, nF
        V = np.empty(nV * 3, dtype=np.float64)
        me.vertices.foreach_get("co", V)
        self.V = V.reshape(nV, 3)
        E = np.empty(nE * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", E)
        self.E = E.reshape(nE, 2)
        ls = np.empty(nF, dtype=np.int64)
        lt = np.empty(nF, dtype=np.int64)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        self.loop_start, self.loop_total = ls, lt
        cv = np.empty(nC, dtype=np.int64)
        ce = np.empty(nC, dtype=np.int64)
        me.loops.foreach_get("vertex_index", cv)
        me.loops.foreach_get("edge_index", ce)
        self.corner_vert, self.corner_edge = cv, ce
        self.corner_face = np.repeat(np.arange(nF, dtype=np.int64), lt)
        fn = np.empty(nF * 3, dtype=np.float64)
        fc = np.empty(nF * 3, dtype=np.float64)
        me.polygons.foreach_get("normal", fn)
        me.polygons.foreach_get("center", fc)
        self.face_normal, self.face_center = fn.reshape(nF, 3), fc.reshape(nF, 3)
        # corner -> next corner of its face
        nxt = np.arange(nC, dtype=np.int64) + 1
        last = ls + lt - 1
        nxt[last] = ls
        self.corner_next = nxt
        # edge -> first two faces (and the corner of the first)
        cnt = np.bincount(ce, minlength=nE)
        order = np.argsort(ce, kind="stable")
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        self.edge_nfaces = cnt
        has1, has2 = cnt >= 1, cnt >= 2
        c0 = np.where(has1, order[np.minimum(start, max(nC - 1, 0))], -1) if nC else np.full(nE, -1)
        c1 = np.where(has2, order[np.minimum(start + 1, max(nC - 1, 0))], -1) if nC else np.full(nE, -1)
        self.ec0 = c0
        self.ef0 = np.where(has1, self.corner_face[np.maximum(c0, 0)], -1) if nC else c0
        self.ef1 = np.where(has2, self.corner_face[np.maximum(c1, 0)], -1) if nC else c1
        d = self.V[self.E[:, 1]] - self.V[self.E[:, 0]]
        ln = np.linalg.norm(d, axis=1)
        self.edge_len = ln
        self.edge_dir = d / np.maximum(ln, 1e-300)[:, None]
        self.edge_mid = 0.5 * (self.V[self.E[:, 1]] + self.V[self.E[:, 0]])
        # angle between the two face normals (0 = flat) and convexity (edge direction as f0's loop runs it)
        fnz = self.face_normal if nF else np.zeros((1, 3))      # a wire mesh (no faces): no angles
        n0 = fnz[np.maximum(self.ef0, 0)]
        n1 = fnz[np.maximum(self.ef1, 0)]
        cr = np.cross(n0, n1)
        ang = np.arctan2(np.linalg.norm(cr, axis=1), np.einsum("ij,ij->i", n0, n1))
        self.edge_angle = np.where(has2, ang, 0.0)
        if nC:
            a = cv[np.maximum(c0, 0)]
            b = cv[self.corner_next[np.maximum(c0, 0)]]
            t = self.V[b] - self.V[a]
            self.edge_convex = np.einsum("ij,ij->i", cr, t) > 0
        else:
            self.edge_convex = np.zeros(nE, dtype=bool)

    # attributes ------------------------------------------------------------
    def _attr(self, name, domain):
        a = self.me.attributes.get(name)
        if a is None or a.domain != domain:
            return None
        return a

    def face_int(self, name):
        a = self._attr(name, "FACE")
        if a is None or a.data_type not in ("INT", "INT8", "BOOLEAN"):
            return None
        if a.data_type == "BOOLEAN":
            b = [False] * self.n_faces
            a.data.foreach_get("value", b)
            return np.array(b, dtype=np.int64)
        out = np.empty(self.n_faces, dtype=np.int64)
        a.data.foreach_get("value", out)
        return out

    def face_float(self, name):
        a = self._attr(name, "FACE")
        if a is None or a.data_type not in ("FLOAT", "INT"):
            return None
        out = np.empty(self.n_faces, dtype=np.float64)
        a.data.foreach_get("value", out)
        return out

    def face_vec(self, name):
        a = self._attr(name, "FACE")
        if a is None or a.data_type != "FLOAT_VECTOR":
            return None
        out = np.empty(self.n_faces * 3, dtype=np.float64)
        a.data.foreach_get("vector", out)
        return out.reshape(-1, 3)

    def edge_bool(self, name):
        a = self._attr(name, "EDGE")
        if a is None:
            return None
        if a.data_type == "BOOLEAN":
            b = [False] * self.n_edges
            a.data.foreach_get("value", b)
            return np.array(b, dtype=bool)
        out = np.empty(self.n_edges, dtype=np.float64)
        a.data.foreach_get("value", out)
        return out != 0

    def point_float(self, name):
        a = self._attr(name, "POINT")
        if a is None:
            return None
        out = np.empty(self.n_verts, dtype=np.float64)
        a.data.foreach_get("value", out)
        return out

    def point_int(self, name):
        a = self._attr(name, "POINT")
        if a is None:
            return None
        out = np.empty(self.n_verts, dtype=np.int64)
        a.data.foreach_get("value", out)
        return out

    def diag(self):
        return float(np.linalg.norm(self.V.max(0) - self.V.min(0))) if self.n_verts else 0.0


def _write_attr(me, name, domain, dtype, values):
    a = me.attributes.get(name)
    if a is not None and (a.domain != domain or a.data_type != dtype):
        me.attributes.remove(a)
        a = None
    if a is None:
        a = me.attributes.new(name, dtype, domain)
    if dtype == "FLOAT_VECTOR":
        a.data.foreach_set("vector", np.asarray(values, dtype=np.float64).reshape(-1).tolist())
        return
    vals = values.tolist() if hasattr(values, "tolist") else list(values)
    a.data.foreach_set("value", vals)


def _unit_rows(axes, n):
    ax = np.broadcast_to(np.asarray(axes, dtype=np.float64), (n, 3)) if np.ndim(axes) == 1 else \
        np.asarray(axes, dtype=np.float64)
    nrm = np.linalg.norm(ax, axis=1, keepdims=True)
    return np.where(nrm > 1e-12, ax / np.maximum(nrm, 1e-300), 0.0)


def write_circles(me, md, mask, axes, flat=None, axes2=None):
    """construction metadata for sel.circular() and sel's PLANAR RULE: faces `mask` are swept by a circle with axis
    `axes` ((3,) or (n, 3)) and, where `axes2` ((n, 3); zero rows = none) is given, by a second one (gf_cax2: a
    fillet strip along a circular edge); faces `flat` (outside `mask`) are known planar (gf_crv = -1); the other
    faces keep their values (new attributes start at 0 = no fact)"""
    n = md.n_faces
    crv = md.face_int(ATTR["crv"])
    crv = np.zeros(n, dtype=np.int64) if crv is None else crv.copy()
    cax = md.face_vec(ATTR["cax"])
    cax = np.zeros((n, 3)) if cax is None else cax.copy()
    old2 = md.face_vec(ATTR["cax2"])
    cax2 = np.zeros((n, 3)) if old2 is None else old2.copy()
    mask = np.asarray(mask, dtype=bool)
    if flat is not None:
        fm = np.asarray(flat, dtype=bool) & ~mask
        crv[fm] = -1
        cax[fm] = 0.0
        cax2[fm] = 0.0
    crv[mask] = 1
    cax[mask] = _unit_rows(axes, n)[mask]
    cax2[mask] = 0.0 if axes2 is None else _unit_rows(axes2, n)[mask]
    _write_attr(me, ATTR["crv"], "FACE", "INT", crv)
    _write_attr(me, ATTR["cax"], "FACE", "FLOAT_VECTOR", cax)
    if old2 is not None or (axes2 is not None and np.any(cax2[mask] != 0.0)):
        _write_attr(me, ATTR["cax2"], "FACE", "FLOAT_VECTOR", cax2)


def write_spheres(me, md, mask):
    """faces `mask` lie on a sphere (gf_crv = 2; no axis): sel.circular() takes an edge between such a face and a
    known-flat face (a plane cuts a sphere in a circle; CadQuery's CIRCLE edge of a cut sphere)"""
    n = md.n_faces
    crv = md.face_int(ATTR["crv"])
    crv = np.zeros(n, dtype=np.int64) if crv is None else crv.copy()
    cax = md.face_vec(ATTR["cax"])
    cax = np.zeros((n, 3)) if cax is None else cax.copy()
    mask = np.asarray(mask, dtype=bool)
    crv[mask] = 2
    cax[mask] = 0.0
    _write_attr(me, ATTR["crv"], "FACE", "INT", crv)
    _write_attr(me, ATTR["cax"], "FACE", "FLOAT_VECTOR", cax)


def segment_kind(pts):
    """a profile segment's curve kind from its realised 2-D points: -1 straight (2 points, or collinear), 1 circle /
    arc (>= 3 points on one circle: algebraic fit, residual <= CIRC_FIT_REL x radius + FLOAT_POS x max |p|), 0 any
    other curve (Bezier, spline, polyline: no construction fact; `> 2 points` alone used to mark those
    circle-swept)"""
    P = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(P) < 3:
        return -1
    scale = max(float(np.abs(P).max()), 1e-12)
    tol = FLOAT_POS * scale
    c0 = P.mean(0)
    Q = P - c0
    _, sv, vt = np.linalg.svd(Q, full_matrices=False)
    u = vt[0]
    off = Q - np.outer(Q @ u, u)
    if float(np.linalg.norm(off, axis=1).max()) <= tol:
        return -1
    A = np.column_stack([2.0 * Q[:, 0], 2.0 * Q[:, 1], np.ones(len(Q))])
    b = (Q * Q).sum(1)
    try:
        (a0, a1, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return 0
    R2 = c + a0 * a0 + a1 * a1
    if not (R2 > 0 and math.isfinite(R2)):
        return 0
    R = math.sqrt(R2)
    res = np.abs(np.linalg.norm(Q - np.array([a0, a1]), axis=1) - R)
    return 1 if float(res.max()) <= CIRC_FIT_REL * R + tol else 0


def _remove_attr(me, name):
    a = me.attributes.get(name)
    if a is not None:
        me.attributes.remove(a)


# ===================================================================== soft model (face smooth groups)
def _groups(md):
    g = md.face_int(ATTR["group"])
    a = md.face_float(ATTR["group_max"])
    t = md.face_float(ATTR["tangent"])
    z = np.zeros(md.n_faces)
    return (np.zeros(md.n_faces, dtype=np.int64) if g is None else g), (z if a is None else a), \
        (z if t is None else t)


def soft_mask(md, policy=None):
    """Spec 6.1 (4) by the SOFT MODEL above (face smooth groups; inference only between two unknown faces)."""
    policy = policy or profile()["soft"]
    two = md.edge_nfaces == 2
    phi = md.edge_angle
    g, ga, gt = _groups(md)
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    g0, g1 = np.where(two, g[f0], 0), np.where(two, g[f1], 0)
    same = two & (g0 == g1) & (g0 > 0)
    known = two & ((g0 != 0) | (g1 != 0))
    soft = same & (phi <= GROUP_SLACK * np.maximum(ga[f0], ga[f1]) + GROUP_TOL)
    soft |= known & ~same & (phi <= GROUP_SLACK * np.maximum(gt[f0], gt[f1]) + GROUP_TOL)
    if policy != "attr":
        soft |= two & ~known & (phi <= SOFT_INFER_MAX)
    seam = md.edge_bool(ATTR["seam"])
    if seam is not None:
        soft &= ~seam                                    # a boolean seam is never a subdivision edge
    return soft


def degenerate_mask(md):
    """manifold edges whose two faces are back to back (zero-thickness fin, slit): no fillet / chamfer exists"""
    return (md.edge_nfaces == 2) & (md.edge_angle > math.pi - DEGENERATE_EPS)


def _candidates(md, policy=None):
    return (md.edge_nfaces == 2) & ~soft_mask(md, policy) & (md.edge_angle > FEATURE_EPS)


def feature_mask(md, policy=None):
    """Spec 6.2 default edge scope: manifold, ~soft, FEATURE_EPS < angle < pi - DEGENERATE_EPS."""
    return _candidates(md, policy) & ~degenerate_mask(md)


def _components(n, a, b):
    """union-find over n items joined by the pairs (a[i], b[i]) -> each item's root (the smallest member)"""
    parent = np.arange(n, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if not len(a):
        return parent
    while True:
        ra, rb = parent[a], parent[b]
        lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
        m = lo != hi
        if not m.any():
            return parent
        np.minimum.at(parent, hi[m], lo[m])
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp


def label_groups(me, md, join, scope=None, tangent_edges=None):
    """Write the smooth groups of the faces in `scope` (default: all): faces joined across the `join` edges form
    groups (>= 2 faces: a fresh id, gf_sga = the largest dihedral over its join edges); the other faces in scope
    are known and ungrouped (-1).  `tangent_edges`: edges from a scope face to a face outside its group that are
    tangent (fillet rails): gf_sgt = their largest dihedral per group.  Faces outside `scope` keep their values.
    Returns the number of groups."""
    nF = md.n_faces
    two = md.edge_nfaces == 2
    scope = np.ones(nF, dtype=bool) if scope is None else np.asarray(scope, dtype=bool)
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    j = np.asarray(join, dtype=bool) & two & scope[f0] & scope[f1]
    comp = _components(nF, f0[j], f1[j])
    size = np.bincount(comp, minlength=nF)
    gmax = np.zeros(nF)
    if j.any():
        np.maximum.at(gmax, comp[f0[j]], md.edge_angle[j])
    g, ga, gt = _groups(md)
    g, ga, gt = g.copy(), ga.copy(), gt.copy()
    grouped = scope & (size[comp] >= 2)
    roots = np.unique(comp[grouped])
    idmap = np.zeros(nF, dtype=np.int64)
    idmap[roots] = new_groups(len(roots))
    tmax = np.zeros(nF)
    if tangent_edges is not None:
        te = np.asarray(tangent_edges, dtype=bool) & two
        for fa, fb in ((f0, f1), (f1, f0)):
            m = te & scope[fa] & ~scope[fb]
            if m.any():
                np.maximum.at(tmax, comp[fa[m]], md.edge_angle[m])
    g[scope] = -1
    ga[scope] = 0.0
    gt[scope] = tmax[comp[scope]]
    g[grouped] = idmap[comp[grouped]]
    ga[grouped] = gmax[comp[grouped]]
    _write_attr(me, ATTR["group"], "FACE", "INT", g)
    _write_attr(me, ATTR["group_max"], "FACE", "FLOAT", ga)
    _write_attr(me, ATTR["tangent"], "FACE", "FLOAT", gt)
    return int(len(roots))


# ===================================================================== islands
def _pf():
    from . import _core as pf
    return pf


def _dt(name):
    from ._core.nodes.util.bpy_node_info import NodeDataType
    return NodeDataType(name)


def _nm(tag="o"):
    import bpy
    while True:
        _N[0] += 1
        n = f"gfe{_N[0]}{tag}"
        if bpy.data.objects.get(n) is None:
            return n


def _bake(ob):
    """Apply the object's matrix to its mesh data (world frame, identity matrix)."""
    from mathutils import Matrix
    if ob.matrix_world != Matrix.Identity(4):
        ob.data.transform(ob.matrix_world)
        ob.matrix_world = Matrix.Identity(4)
    return ob


def _copy_obj(src):
    import bpy
    ob = src.copy()
    ob.data = src.data.copy()
    ob.modifiers.clear()
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _drop_obj(ob):
    import bpy
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)


def realize(x):
    """A fresh bpy mesh object (world frame, identity matrix) holding value x.  Never mutates x."""
    import bpy
    from . import rt_base
    e = _REG.get(id(x))
    if e is not None and e[0] is x:
        ob = _copy_obj(e[1])
    else:
        mc_obj = None
        try:
            _mc = layer("mc")
            if _mc._is_island(x):
                mc_obj = _mc._REG[id(x)][1]
            elif _mc._spec_of(x) is not None:
                raise TypeError("gf edge ops need a mesh value, got a pf.shape curve spec")
        except ImportError:  # pragma: no cover
            pass
        if mc_obj is not None:
            ob = _copy_obj(mc_obj)
        elif isinstance(x, bpy.types.Object) or hasattr(x, "_item"):
            src = rt_base.item(x)
            if getattr(src, "type", "") != "MESH":
                raise TypeError(f"gf edge ops need a mesh, got a {getattr(src, 'type', type(src).__name__)} object")
            ob = _copy_obj(src)
        else:
            ob = rt_base.item(_pf().nodes.execute.execute.to_mesh_object(x))
    _bake(ob)
    ob.name = _nm()
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    STATS["islands"] += 1
    return ob


def handback(ob, like=None):
    """bpy object -> GN value (object_info, RELATIVE), registered so a later edge op copies the object."""
    from . import rt_base
    ob.name = _nm("r")
    g = _pf().nodes.geo.object_info(rt_base.wrap(ob), transform_space="RELATIVE").geometry
    _REG[id(g)] = (g, ob)
    if like is not None:
        try:
            _mc = layer("mc")
            rec = _mc._prov_of(like)
            if rec is not None:
                _mc._prov(g, rec)
        except ImportError:  # pragma: no cover
            pass
    return g


# ===================================================================== bevel core
def _set_mod(m, params):
    for k, v in params.items():
        if k == "use_clamp_overlap_check":
            continue
        setattr(m, k, v)


FACE_KIND_ATTR = "__mod_weightednormals_faceweight"     # Bevel's face-strength layer (Blender 5.0.1 name)
KIND_OLD, KIND_STRIP, KIND_VMESH = 7, 0, -16384           # FSTR_NEW: strips MEDIUM (0), corner patches WEAK


def _apply_bevel(ob, width, weights, segments, params):
    """Run the Bevel modifier with limit WEIGHT on attribute gf_w (weights in (0, 1]) and apply it.

    face_strength_mode is set to FSTR_NEW over a layer pre-filled with KIND_OLD: Bevel then writes the kind of
    every face it makes (edge strip / vertex patch) and leaves the old faces alone.  That layer only feeds the
    WeightedNormal modifier, so the geometry is the same as with FSTR_NONE; it is removed afterwards."""
    import bpy
    me = ob.data
    _write_attr(me, ATTR["w"], "EDGE", "FLOAT", np.asarray(weights, dtype=np.float64))
    _write_attr(me, FACE_KIND_ATTR, "FACE", "INT", np.full(len(me.polygons), KIND_OLD))
    m = ob.modifiers.new("gf_bevel", "BEVEL")
    _modpin().pin(m)                       # Blender 5.0.1's defaults first, then BEVEL_V1 / the call's
    _set_mod(m, params)
    m.edge_weight = ATTR["w"]
    m.width = float(width)
    m.segments = int(segments)
    m.material = -1
    if m.face_strength_mode != "FSTR_NEW":
        raise ValueError("gf edge ops: the bevel island needs face_strength_mode FSTR_NEW (its face-kind marker)")
    bpy.context.view_layer.objects.active = ob
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=m.name)
    _remove_attr(ob.data, ATTR["w"])
    kind = np.empty(len(ob.data.polygons), dtype=np.int64)
    ob.data.attributes[FACE_KIND_ATTR].data.foreach_get("value", kind)
    _remove_attr(ob.data, FACE_KIND_ATTR)
    return kind


def _positions(me):
    V = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", V)
    return V.reshape(-1, 3)


def bevel_edges(ob, radius, emask, segments, kind="fillet", params=None, snap=True, setback=True, md=None,
                clamp_check=None, dissolve=True):
    """Fillet (segments >= 2) or chamfer (segments == 1) the edges `emask` of a world-frame mesh object, in place.

    radius: fillet radius / chamfer setback.  Returns an info dict (selected, degenerate, new_faces, snapped,
    clamp, corners (edge_corners count), classes, dissolved).  Degenerate edges (faces back to back) are
    dropped from `emask`; degenerate output (zero-length edges / zero-area faces) is collapsed at the exit.
    `setback` (fillet only): per-edge weight tan(phi / 2) so the setback is the circular fillet's; False = every
    edge offset by `radius` (Blender's plain OFFSET).  `snap` (fillet only): move profile vertices onto the
    rolling-ball surface.  Used by the value-level words below and directly by the probes."""
    if params is None:
        params = BEVEL_V1 if kind == "fillet" else dict(BEVEL_V1, **BEVEL_V1_CHAMFER)
    params = dict(params)
    if clamp_check is None:
        clamp_check = bool(params.get("use_clamp_overlap_check", True)) and profile().get("clamp_check", True)
    me = ob.data
    md = md or MeshData(me)
    emask = np.asarray(emask, dtype=bool) & (md.edge_nfaces == 2)
    deg = emask & degenerate_mask(md)
    emask = emask & ~deg
    info = dict(selected=int(emask.sum()), degenerate=int(deg.sum()), new_faces=0, snapped=0, clamp=False,
                corners=0)
    if not emask.any():
        return info
    plan = None
    if kind == "fillet":
        info["corners"] = len(edge_corners(md, emask, kind))
    else:
        plan = chamfer_corner_plan(md, emask, float(radius))
        info["corners"] = plan["refused"]
        info["corner_classes"] = dict(plan["classes"])
    phi = md.edge_angle
    if kind == "fillet" and setback:
        w_edge = np.tan(np.clip(phi, 0.0, math.pi - DEGENERATE_EPS) / 2.0)
    else:
        w_edge = np.ones(md.n_edges)
    w_edge = np.where(emask, w_edge, 0.0)
    wmax = float(w_edge.max())
    width = radius * wmax
    weights = w_edge / wmax
    # pre-bevel facts the post-pass needs
    sel_idx = np.nonzero(emask)[0]
    feat_in = feature_mask(md)
    crease_v = np.zeros(md.n_verts, dtype=bool)          # an unbeveled feature edge meets the vertex
    crease_v[md.E[feat_in & ~emask].ravel()] = True
    strips = {}
    for e in sel_idx.tolist():
        va, vb = (int(v) for v in md.E[e])
        f0, f1 = int(md.ef0[e]), int(md.ef1[e])
        strips[e] = dict(e=e, va=va, vb=vb, pa=md.V[va].copy(), pb=md.V[vb].copy(), n0=md.face_normal[f0].copy(),
                         n1=md.face_normal[f1].copy(), c0=md.face_center[f0].copy(), c1=md.face_center[f1].copy(),
                         convex=bool(md.edge_convex[e]), r=float(radius))
    saved_fk = md.face_int(FACE_KIND_ATTR)
    # circle metadata of the input edges (pre-bevel): a strip along a circular edge is a torus patch (fillet) / cone
    # patch (chamfer) about the rim's axis; a chamfer strip between two known-flat faces is planar
    circ_e, circ_ax = S.circular_edge_axes(md)
    crv_in = md.face_int(ATTR["crv"])
    if crv_in is None:
        flat_e = np.zeros(md.n_edges, dtype=bool)
    else:
        flat_e = (md.edge_nfaces == 2) & (crv_in[np.maximum(md.ef0, 0)] == -1) & (crv_in[np.maximum(md.ef1, 0)] == -1)
    twin = _copy_obj(ob) if clamp_check else None
    fkind = _apply_bevel(ob, width, weights, segments, params)
    if twin is not None:
        _apply_bevel(twin, width, weights, segments, dict(params, use_clamp_overlap=True))
        a, b = _positions(ob.data), _positions(twin.data)
        info["clamp"] = bool(a.shape != b.shape or (len(a) and float(np.abs(a - b).max()) > 1e-9))
        _drop_obj(twin)
    if plan is not None and plan["repairs"]:
        fkind, rep, bad = _chamfer_corner_repair(ob, fkind, plan, md.diag())
        info["corner_repaired"] = rep
        info["corners"] += bad
        if bad:
            info["corner_classes"]["repair"] = info["corner_classes"].get("repair", 0) + bad
            info["corner_classes"]["quad"] -= bad
    if plan is not None:
        info["corner_plan"] = plan["corners"]
    me = ob.data
    # post-pass ---------------------------------------------------------------
    new_face = fkind != KIND_OLD
    info["new_faces"] = int(new_face.sum())
    pm = MeshData(me)
    face_strip, face_vm, origin = _bevel_structure(pm, md, fkind, strips, sel_idx)
    if kind == "fillet" and snap and segments >= 2:
        info["snapped"] = _arc_snap(me, pm, new_face, face_strip, face_vm, origin, strips, int(segments))
        pm = MeshData(me)
    info["classes"] = _mark_groups(me, pm, origin, new_face, segments, crease_v, smooth=(kind == "fillet"
                                                                                           and segments >= 2))
    # new faces carry no name tag / segment tag / role (Blender copied a neighbour's)
    for name in (ATTR["tag"], ATTR["seg"], ATTR["role"]):
        vals = pm.face_int(name)
        if vals is not None:
            _write_attr(me, name, "FACE", "INT", np.where(new_face, 0, vals))
    # which op made each new face (gf_eop) and circle metadata (gf_crv / gf_cax / gf_cax2): a fillet strip is swept
    # by its arc about the filleted edge, so its cross edges are circular (CadQuery: the strip's end arcs); along a
    # circular edge it is a torus patch whose rails are circles about the rim's axis too (gf_cax2); a
    # chamfer strip along a circular edge is a cone patch about the rim's axis, between two known-flat faces a plane
    # (gf_crv = -1); corner patches carry no fact
    pm2 = MeshData(me)
    strip_new = new_face & (face_strip >= 0)
    eop = pm2.face_int(ATTR["eop"])
    eop = np.zeros(pm2.n_faces, dtype=np.int64) if eop is None else eop
    if kind == "fillet":
        eop = np.where(strip_new, EOP_FILLET, np.where(new_face, EOP_CORNER, eop))
    else:
        eop = np.where(new_face, EOP_CHAMFER, eop)
    _write_attr(me, ATTR["eop"], "FACE", "INT", eop)
    axes = np.zeros((pm2.n_faces, 3))
    axes[strip_new] = md.edge_dir[face_strip[strip_new]]
    crv = pm2.face_int(ATTR["crv"])
    if crv is not None:                                  # Blender copied a neighbour's values onto the new faces
        _write_attr(me, ATTR["crv"], "FACE", "INT", np.where(new_face, 0, crv))
        pm2 = MeshData(me)
    fs = np.maximum(face_strip, 0)
    if kind == "fillet" and segments >= 2:
        axes2 = np.where((strip_new & circ_e[fs])[:, None], circ_ax[fs], 0.0)
        write_circles(me, pm2, strip_new, axes, axes2=axes2)
    elif kind != "fillet":
        cone = strip_new & circ_e[fs]
        write_circles(me, pm2, cone, circ_ax[fs], flat=strip_new & ~circ_e[fs] & flat_e[fs])
    if saved_fk is not None:                             # a WeightedNormal face-strength layer: not carried
        _event(kind, "face_strength_dropped")
    me.update()
    info["dissolved"] = _dissolve_degenerate(me) if dissolve else 0
    if info["dissolved"]:
        info["classes"] = None                           # indexed the pre-dissolve edges
    return info


def _dissolve_degenerate(me):
    """Collapse the zero-length edges / zero-area faces a bevel leaves where strips collapse (clamped widths, back-to-back faces): Blender's glTF export triangulates such polygons differently from one process to the next (a program, 438 zero-area polygons: three processes, three different GLBs"""
    md = MeshData(me)
    if not md.n_faces:
        return 0
    d = DEGENERATE_DIST * max(md.diag(), 1e-30)
    area = np.empty(md.n_faces)
    me.polygons.foreach_get("area", area)
    if not ((md.edge_len <= d).any() or (area <= d * d).any()):
        return 0
    import bmesh
    n0 = md.n_verts
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.dissolve_degenerate(bm, dist=d, edges=bm.edges[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    STATS["dissolved"] += n0 - len(me.vertices)
    return n0 - len(me.vertices)


def _seg_point_dist(P, A, B):
    """distance of each point to each segment (A[j], B[j]) -> (argmin j, min distance); chunked"""
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-300)
    best = np.zeros(len(P), dtype=np.int64)
    bd = np.full(len(P), np.inf)
    step = max(1, int(4e6 // max(1, len(A))))
    for c in range(0, len(P), step):
        Q = P[c:c + step]
        t = np.clip(((Q[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
        D = np.linalg.norm(Q[:, None, :] - (A[None] + t[:, :, None] * AB[None]), axis=2)
        j = D.argmin(1)
        best[c:c + step] = j
        bd[c:c + step] = D[np.arange(len(Q)), j]
    return best, bd


def _bevel_structure(pm, md, fkind, strips, sel_idx):
    """Which beveled edge made each strip face, which original vertex each corner patch / new vertex belongs to.

    Bevel's vertex attributes cannot answer it: it INTERPOLATES them for most new vertices (measured on a plate
    with a hole: 1,510 of 1,640 vertices carry mixed ids, not two-point mixes).  Geometry can: a strip face's
    centre projects inside its own edge's segment (nearest beveled segment), a patch face sits at its vertex
    (nearest bevel vertex), and a strip vertex belongs to the end of the strip it is nearer to along the edge."""
    nF = pm.n_faces
    face_strip = np.full(nF, -1, dtype=np.int64)
    face_vm = np.full(nF, -1, dtype=np.int64)
    origin = np.full(pm.n_verts, -1, dtype=np.int64)
    sf = np.nonzero(fkind == KIND_STRIP)[0]
    vf = np.nonzero(fkind == KIND_VMESH)[0]
    A = md.V[md.E[sel_idx, 0]]
    B = md.V[md.E[sel_idx, 1]]
    if len(sf):
        j, _ = _seg_point_dist(pm.face_center[sf], A, B)
        face_strip[sf] = sel_idx[j]
    if len(vf):
        bev_v = np.unique(md.E[sel_idx].ravel())
        P = pm.face_center[vf]
        D = np.linalg.norm(P[:, None, :] - md.V[bev_v][None], axis=2) if len(P) * len(bev_v) < 2e7 else None
        if D is None:
            j = np.array([int(np.argmin(np.linalg.norm(md.V[bev_v] - p, axis=1))) for p in P])
        else:
            j = D.argmin(1)
        face_vm[vf] = bev_v[j]
    # vertex origins: patch faces first, then strip ends
    cf, cv = pm.corner_face, pm.corner_vert
    m = face_vm[cf] >= 0
    origin[cv[m]] = face_vm[cf[m]]
    m = (face_strip[cf] >= 0) & (origin[cv] < 0)
    if m.any():
        e = face_strip[cf[m]]
        va, vb = md.E[e, 0], md.E[e, 1]
        pa, pb = md.V[va], md.V[vb]
        d = pb - pa
        L = np.linalg.norm(d, axis=1)
        s = np.einsum("ij,ij->i", pm.V[cv[m]] - pa, d) / np.maximum(L, 1e-300)
        origin[cv[m]] = np.where(s < 0.5 * L, va, vb)
    return face_strip, face_vm, origin


def _mark_groups(me, pm, origin, new_face, segments, crease_v, smooth):
    """Smooth groups of the faces the bevel made (Blender's Bevel copies the beveled edge's
    attributes to two rails per strip and defaults everything else, so a raw modifier leaves the strip edges as
    feature candidates).  Edge classes (diagnostics, returned): 1 rail (endpoints made at different original
    vertices), 2 smooth cross edge (both endpoints made at one original vertex v, two new faces, no unbeveled
    feature edge at v), 3 miter crease (the same with an unbeveled feature edge at v: two fillets meeting), 4 end
    cap (a new face and an old face, endpoints at one vertex).  The new faces are joined across class 2 edges and,
    for a fillet (`smooth`), across rails between two new faces; a fillet's rails to old faces are its tangent
    lines (gf_sgt).  A chamfer's rails are creases.  Also clears gf_seam on the consumed seam (Blender copied it
    onto two rails per strip)."""
    nE = pm.n_edges
    two = pm.edge_nfaces == 2
    nf0 = np.where(pm.ef0 >= 0, new_face[np.maximum(pm.ef0, 0)], False)
    nf1 = np.where(pm.ef1 >= 0, new_face[np.maximum(pm.ef1, 0)], False)
    touch = nf0 | nf1
    both_new = nf0 & nf1 & two
    oa, ob_ = origin[pm.E[:, 0]], origin[pm.E[:, 1]]
    same = (oa == ob_) & (oa >= 0)
    crease_here = crease_v[np.maximum(oa, 0)]
    cls = np.zeros(nE, dtype=np.int8)
    cls[touch & ~same] = 1
    cls[touch & same & both_new & ~crease_here] = 2
    cls[touch & same & both_new & crease_here] = 3
    cls[touch & same & ~both_new] = 4
    join = both_new & ((cls == 2) | ((cls == 1) & smooth))
    tangent = (two & touch & ~both_new & (cls == 1)) if smooth else None
    label_groups(me, pm, join, scope=new_face, tangent_edges=tangent)
    seam = pm.edge_bool(ATTR["seam"])
    if seam is not None:
        _write_attr(me, ATTR["seam"], "EDGE", "BOOLEAN", seam & ~touch)
    return cls


def edge_corners(md, emask, kind):
    """Original vertices where Blender's corner is not OCC's (measured with a bevel sweep probe):
        both words: >= 2 selected edges of MIXED convexity meet (a concave edge running into convex ones: L-block
                    end corner, fillet 4e-3 .. 1.6e-2 and chamfer 9e-3 .. 4.8e-2 of the diagonal, any segments);
        chamfer:    also >= 3 selected edges with unequal dihedrals (|delta phi| > 1e-6): Blender's segments = 1
                    corner is one polygon through the strip ends, OCC trims the strips square and closes the corner
                    with a planar quad on an outward-drafted frustum (1.0e-2); an inward draft and the all-90 deg
                    box agree to 1e-8, so this half of the test is deliberately broad (OCC's rule is not
                    reproduced).  A fillet's convex corners of unequal dihedrals snap onto the rolling ball and pass
                    (probe cases frustum_*_all)."""
    emask = np.asarray(emask, dtype=bool)
    cnt = np.bincount(md.E[emask].ravel(), minlength=md.n_verts)
    out = []
    for v in np.nonzero(cnt >= 2)[0].tolist():
        es = np.nonzero(emask & ((md.E[:, 0] == v) | (md.E[:, 1] == v)))[0]
        mixed = len(set(md.edge_convex[es].tolist())) > 1
        ph = md.edge_angle[es]
        unequal = len(es) >= 3 and float(ph.max() - ph.min()) > 1e-6
        if mixed or (kind == "chamfer" and unequal):
            out.append(int(v))
    return out


def chamfer_corners(md, emask, d):
    """the corners of a chamfer call with setback d that OCC builds differently from what this module can reproduce
    (the refused classes of chamfer_corner_plan) -> list of original vertex ids.  d is required: the
    nonplanar / miter / biseau tests compare offsets proportional to d with absolute tolerances x diag"""
    return [c["v"] for c in chamfer_corner_plan(md, emask, d)["corners"] if c["cls"] in CC_REFUSE]


# ---------------------------------------------------------------- chamfer corners (OCC's rule)
# OCC 7.9.3 (CadQuery 2.8's kernel) builds a chamfer's corners in ChFi3d_Builder::PerformFilletOnVertex by the number
# of chamfered edges at the vertex and its number of sharp edges nba:
#   1 edge                 PerformOneCorner (nba <= 3) / PerformIntersectionAtEnd (nba > 3): the strip ends on the
#                          faces at the vertex (Blender's Bevel end: equal, as probed)
#   2 edges, nba <= 3      PerformTwoCornerbyInter: the strips meet on their common face and end on the third edge
#                          (the "arc"); when both rails reach the arc at the same point the corner is the strips'
#                          intersection line (Blender's MITER_SHARP), else OCC intersects the big strip with the small
#                          one and the end face ("biseau")
#   3 edges, nba == 3      ChFi3d_ChBuilder::PerformThreeCorner (ChFi3d_ChBuilder_C3.cxx), reproduced below
#   >= 2 edges, nba > 3    PerformMoreThreeCorner: an n-sided filling surface (not reproduced: refused)
# PerformThreeCorner: P[k] = the point where the two rails on face k (the face shared by the stripes other than k)
# cross; p[i][j] = stripe i's spine parameter of the point it shares with stripe j.  Same convexity on all three
# edges: pivot = ChFi3d_SearchPivot = the first stripe (in the order of the Add calls) that both others cross no
# nearer to the vertex than they cross each other (tolerance tol2d = 1e-5); none -> stripe 0.  Mixed convexity: the
# pivot is the stripe whose convexity differs.  deb / fin = the others.  Q_deb = deb's rail on face[pivot] at
# deb's parameter of P[fin] (deb's SECTION through its point with the pivot), Q_fin likewise; DistMin = max(|Q_fin -
# P[fin]|, |Q_deb - P[deb]|) (the quad's diagonals), DistDebFin = |Q_deb - Q_fin|.  c1triangle = same convexity AND
# DistDebFin < 0.3 DistMin ("on elargit la notion de triangle ... attention ceci entraine un effet de seuil"): the
# corner is the triangle P[0] P[1] P[2] (= Blender's ADJ vertex mesh at segments 1).  Otherwise deb and fin end at
# those sections and the corner is the planar quad P[fin] Q_deb Q_fin P[deb] (GeomFill_ConstrainedFilling when
# the four points are not coplanar: refused beyond CC_NONPLANAR); face[pivot] loses the triangle Q_deb P[pivot]
# Q_fin.  The repair below turns Blender's triangle into that quad: the vertex at P[pivot] splits in two (Q_deb on
# deb's side, Q_fin on fin's side).
CC_RULE = _RC18A                 # the corner rule's version (17a "occ-7.9.3-chfi3d"; 17b +reflex; 18a +tangent)
CC_TRI_RATIO = 0.3               # OCC: c1triangle = DistDebFin < 0.3 * DistMin (CornerAllSame only)
CC_TRI_MARGIN = 1e-5             # relative to DistMin: closer to the threshold than this -> refused (`threshold`)
CC_TIE = 1e-8                    # x diag: spine-parameter comparisons within this are ties (strict pivot test)
CC_LENIENT = 1e-5                # x diag: ... and within this possibly ties (OCC's tol2d is 1e-5 MODEL units)
CC_SAME = 1e-6                   # x diag: two candidate corners (pivot choices) with the same points
CC_POS_TOL = 1e-5                # x diag: Blender's corner vertices found within this of the planned points
CC_PLANAR = 1e-6                 # x diag: a quad flatter than this is OCC's plane (CoPlanar: 1e-7 model units)
CC_NONPLANAR = 5e-5              # x diag: a non-planar quad (OCC: filling surface) is refused above this
CC_MITER = 1e-5                  # x diag: two-edge corner, both rails reach the third edge within this (miter)
CC_BISEAU_OK = 1e-4              # x diag: a "biseau" two-edge corner whose rails reach the third edge within this
#                                  of each other is accepted (`two_near`): Blender's miter differs from OCC's biseau
#                                  by at most the gap (probes ramp_top / ramp10_top: 0.40 x gap), i.e. within spec 10
#                                  rule 3's first line (max error <= 1e-4 of the diagonal)
CC_PAR = 1e-9                    # |sin| below which two edge directions are parallel
# corner classes; CC_REFUSE = the classes that fire `chamfer_corner` (a refusal): everything OCC
# builds with a surface this module does not reproduce, or where its choice depends on facts the mesh lacks
CC_OK = ("one", "cont", "two_miter", "two_near", "tri", "quad")
CC_REFUSE = ("one_more3", "one_reflex", "one_tangent", "more3", "two_biseau", "two_mixed", "two_reflex",
             "two_curved", "two_nocommon", "curved", "pivot", "threshold", "nonplanar", "open", "degenerate",
             "repair")


def _corner_prev(md):
    prev = np.empty_like(md.corner_next)
    prev[md.corner_next] = np.arange(len(md.corner_next), dtype=np.int64)
    return prev


def _newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.cross(a, b)
    ln = float(np.linalg.norm(n))
    return n / ln if ln > 0 else n


class _Umbrella:
    """the faces around one vertex in cyclic order, split into SECTORS (B-rep faces) at feature edges"""

    def __init__(self, md, v, vcorners, prev, feat):
        self.ok = False
        self.v = v
        fin = {}            # e_in -> (face, corner)
        items = []
        for c in vcorners:
            f = int(md.corner_face[c])
            e_out = int(md.corner_edge[c])
            e_in = int(md.corner_edge[prev[c]])
            items.append((f, c, e_in, e_out))
            if e_in in fin:
                return                                   # non-manifold fan
            fin[e_in] = len(items) - 1
        if not items:
            return
        order = [0]
        seen = {0}
        while True:
            nxt = fin.get(items[order[-1]][3])
            if nxt is None:
                return                                   # open fan (boundary vertex)
            if nxt == order[0]:
                break
            if nxt in seen:
                return
            order.append(nxt)
            seen.add(nxt)
        if len(order) != len(items):
            return                                       # two fans meet at v (non-manifold vertex)
        self.items = [items[i] for i in order]
        # rotate so that the walk starts right after a feature edge (the first face's e_in is a feature edge)
        starts = [i for i, it in enumerate(self.items) if feat[it[2]]]
        self.edges = [it[2] for it in self.items]        # the edge entering each face (cyclic)
        self.sectors = []
        if starts:
            k = starts[0]
            self.items = self.items[k:] + self.items[:k]
            cur = None
            for it in self.items:
                if feat[it[2]]:
                    cur = dict(e_in=it[2], faces=[], corners=[])
                    self.sectors.append(cur)
                cur["faces"].append(it[0])
                cur["corners"].append(it[1])
                cur["e_out"] = it[3]
        self.ok = True


def _rail(md, v, e, f, c, prev, normal, d):
    """the rail of edge e (at vertex v) inside face f (corner c of f at v): (point at v's section, direction u away
    from v, inward unit normal m in the face plane); rail(s) = v + s u + d m"""
    a, b = (int(x) for x in md.E[e])
    w = b if a == v else a
    u = md.V[w] - md.V[v]
    lu = float(np.linalg.norm(u))
    if lu <= 0:
        return None
    u = u / lu
    # the loop direction of e in f: leaving v (corner c's e_out) or entering v (the previous corner's edge)
    if int(md.corner_edge[c]) == e:
        t = u
    else:
        t = -u
    m = np.cross(normal, t)
    lm = float(np.linalg.norm(m))
    if lm <= 0:
        return None
    return md.V[v].copy(), u, m / lm


def _cross_rails(r1, r2, d):
    """the point where two rails (in one plane) cross -> (point, s1, s2) or None when parallel"""
    p, u1, m1 = r1
    _, u2, m2 = r2
    A = np.column_stack([u1, -u2])
    rhs = d * (m2 - m1)
    if float(np.linalg.norm(np.cross(u1, u2))) < CC_PAR:
        return None
    (s1, s2), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    P = p + s1 * u1 + d * m1
    return P, float(s1), float(s2)


def _sector_flat(md, sec, soft, crv, tol):
    """(flat, normal) of a sector (the faces between two feature edges at a vertex): its faces coplanar, none of
    them known curved (gf_crv 1 / 2), and a face without a construction fact (gf_crv 0) has no soft edge (a facet of
    a curved surface); a known-flat face (gf_crv -1) may have soft edges (tangent to a fillet elsewhere)"""
    P = []
    nrm = None
    for f in sec["faces"]:
        s, n = md.loop_start[f], md.loop_total[f]
        vs = md.corner_vert[s:s + n]
        es = md.corner_edge[s:s + n]
        cf = 0 if crv is None else int(crv[f])
        if cf > 0 or (cf == 0 and (soft[es] & (md.edge_angle[es] > FEATURE_EPS)).any()):   # coplanar splits are flat
            return False, None
        Pf = md.V[vs]
        nf = _newell(Pf)
        if nrm is None:
            nrm = nf
        elif float(np.linalg.norm(np.cross(nrm, nf))) > 1e-6 or float(nrm @ nf) < 0:
            return False, None
        P.append(Pf)
    allp = np.concatenate(P)
    if float(np.abs((allp - allp[0]) @ nrm).max()) > tol:
        return False, None
    return True, nrm


def chamfer_corner_plan(md, emask, d):
    """OCC's corner rule for one chamfer call (setback d) on the pre-bevel mesh -> dict(corners=[...], refused,
    classes {cls: n}, repairs [the quad corners]).  Each corner: v, cls (CC_OK / CC_REFUSE), and for a `quad` the
    points Blender makes (P[fin], P[deb], P[pivot]) and the points OCC makes instead (Q_deb, Q_fin).  d (the call's
    setback) is required: the nonplanar, miter / near / biseau and threshold tests compare offsets
    proportional to d with tolerances x diag, so a class depends on d"""
    if d is None or not float(d) > 0:
        raise ValueError(f"chamfer_corner_plan: the setback d must be a positive number, got {d!r}")
    emask = np.asarray(emask, dtype=bool)
    out = dict(corners=[], refused=0, classes={}, repairs=[])
    if not emask.any():
        return out
    dd = float(d)
    diag = max(md.diag(), 1e-30)
    feat = feature_mask(md) | emask
    soft = (soft_mask(md), md.face_int(ATTR["crv"]))    # read once per call (large meshes, many corners)
    cnt = np.bincount(md.E[emask].ravel(), minlength=md.n_verts)
    nfeat = np.bincount(md.E[feat].ravel(), minlength=md.n_verts)
    verts = np.nonzero(cnt >= 1)[0]
    vedge = np.full(md.n_verts, -1, dtype=np.int64)     # one chamfered edge per vertex (the one-edge corners')
    sel_e = np.nonzero(emask)[0]
    vedge[md.E[sel_e, 0]] = sel_e
    vedge[md.E[sel_e, 1]] = sel_e
    prev = _corner_prev(md)
    order = np.argsort(md.corner_vert, kind="stable")
    cstart = np.searchsorted(md.corner_vert[order], np.arange(md.n_verts + 1))
    for v in verts.tolist():
        k, nba = int(cnt[v]), int(nfeat[v])
        rec = dict(v=int(v), n=k, nba=nba)
        if k == 1:
            rec["cls"] = "one" if nba == 3 else ("one_tangent" if nba <= 2 else "one_more3")
            if nba == 3:
                um = _Umbrella(md, v, order[cstart[v]:cstart[v + 1]], prev, feat)
                if not um.ok or len(um.sectors) != nba:
                    rec["cls"] = "open"
                else:
                    e = int(vedge[v])
                    if any(_sector_reflex(md, v, s_) for s_ in um.sectors if e in (s_["e_in"], s_["e_out"])):
                        rec["cls"] = "one_reflex"
        elif nba > 3:
            rec["cls"] = "more3"
        elif k == 2 and nba == 2:
            rec["cls"] = "cont"                          # a tessellation vertex of one smooth edge chain
        else:
            um = _Umbrella(md, v, order[cstart[v]:cstart[v + 1]], prev, feat)
            if not um.ok or len(um.sectors) != nba:
                rec["cls"] = "open"
            elif k == 2:
                rec.update(_two_corner(md, v, um, emask, soft, dd, diag))
            else:
                rec.update(_three_corner(md, v, um, emask, soft, dd, diag))
        out["corners"].append(rec)
    for c in out["corners"]:
        out["classes"][c["cls"]] = out["classes"].get(c["cls"], 0) + 1
        if c["cls"] in CC_REFUSE:
            out["refused"] += 1
        elif c["cls"] == "quad":
            out["repairs"].append(c)
    return out


def _sector_rails(md, v, um, emask, soft, d, diag):
    """per sector: flat?, normal, the chamfered edges bounding it with their rails (`soft` = (soft mask, gf_crv))"""
    secs = []
    soft, crv = soft
    for s in um.sectors:
        flat, nrm = _sector_flat(md, s, soft, crv, 1e-6 * diag)
        s = dict(s, flat=flat, normal=nrm)
        if flat:
            s["rail_in"] = _rail(md, v, s["e_in"], s["faces"][0], s["corners"][0], None, nrm, d) \
                if emask[s["e_in"]] else None
            s["rail_out"] = _rail(md, v, s["e_out"], s["faces"][-1], s["corners"][-1], None, nrm, d) \
                if emask[s["e_out"]] else None
        secs.append(s)
    return secs


def _sector_reflex(md, v, sec, normal=None):
    """True when the sector's angle at v (from its e_out to its e_in, counter-clockwise about its normal) exceeds
    180 deg (a reflex face corner, e.g. the inner corner of an L-shaped face)"""
    if normal is None:
        f = sec["faces"][0]
        s, n = md.loop_start[f], md.loop_total[f]
        normal = _newell(md.V[md.corner_vert[s:s + n]])

    def away(e):
        a, b = (int(x) for x in md.E[e])
        w = b if a == v else a
        u = md.V[w] - md.V[v]
        return u / max(float(np.linalg.norm(u)), 1e-300)
    return float(np.cross(away(sec["e_out"]), away(sec["e_in"])) @ normal) < 0.0


def _two_corner(md, v, um, emask, soft, d, diag):
    secs = _sector_rails(md, v, um, emask, soft, d, diag)
    co = [s for s in secs if emask[s["e_in"]] and emask[s["e_out"]]]
    if len(co) != 1:
        return dict(cls="two_nocommon")
    if not all(s["flat"] for s in secs):
        return dict(cls="two_curved")
    co = co[0]
    if bool(md.edge_convex[co["e_in"]] != md.edge_convex[co["e_out"]]):
        return dict(cls="two_mixed", mixed=True)         # OCC: a filling surface (probe lblock_c2: BSPLINE corner)
    if any(_sector_reflex(md, v, s, s["normal"]) for s in secs if s is not co):
        return dict(cls="two_reflex")
    if co["rail_in"] is None or co["rail_out"] is None:
        return dict(cls="degenerate")
    # the two other sectors: each bounded by one chamfered edge and the third (unchamfered) edge `a`
    ends = []
    for s in secs:
        if s is co:
            continue
        if emask[s["e_in"]] and not emask[s["e_out"]]:
            r, a = s["rail_in"], s["e_out"]
        elif emask[s["e_out"]] and not emask[s["e_in"]]:
            r, a = s["rail_out"], s["e_in"]
        else:
            return dict(cls="two_nocommon")
        x, y = (int(t) for t in md.E[a])
        w = y if x == v else x
        ua = md.V[w] - md.V[v]
        ua = ua / max(float(np.linalg.norm(ua)), 1e-300)
        hit = _cross_rails(r, (md.V[v], ua, np.zeros(3)), d)
        if hit is None:
            return dict(cls="degenerate")
        ends.append(hit[0])
    if len(ends) != 2:
        return dict(cls="two_nocommon")
    gap = float(np.linalg.norm(ends[0] - ends[1]))
    cls = "two_miter" if gap <= CC_MITER * diag else ("two_near" if gap <= CC_BISEAU_OK * diag else "two_biseau")
    return dict(cls=cls, gap=gap / diag, mixed=False)


def _three_corner(md, v, um, emask, soft, d, diag):
    secs = _sector_rails(md, v, um, emask, soft, d, diag)
    if len(secs) != 3 or not all(emask[s["e_in"]] for s in secs):
        return dict(cls="open")
    if not all(s["flat"] for s in secs):
        return dict(cls="curved")
    # stripes = the three edges (sector j's e_in); face k = the sector NOT bounded by edge k
    E3 = [s["e_in"] for s in secs]
    P, rail = {}, {}
    for s in secs:
        if s["rail_in"] is None or s["rail_out"] is None:
            return dict(cls="degenerate")
        rail[(s["e_in"], id(s))] = s["rail_in"]
        rail[(s["e_out"], id(s))] = s["rail_out"]
        hit = _cross_rails(s["rail_in"], s["rail_out"], d)
        if hit is None:
            return dict(cls="degenerate")
        s["P"], s["s_in"], s["s_out"] = hit
    face_of = {}                                         # face k (sector) opposite edge k
    for k, e in enumerate(E3):
        f = [s for s in secs if s["e_in"] != e and s["e_out"] != e]
        if len(f) != 1:
            return dict(cls="open")
        face_of[k] = f[0]
    # p[i][j]: stripe i's spine parameter (distance from v along edge i) of the point shared with stripe j = the
    # rail crossing on the face opposite the third stripe
    p = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            kk = 3 - i - j
            s = face_of[kk]
            p[i][j] = s["s_in"] if s["e_in"] == E3[i] else s["s_out"]
    convex = [bool(md.edge_convex[e]) for e in E3]
    same = len(set(convex)) == 1

    def geometry(piv):
        deb, fin = (piv + 1) % 3, (piv + 2) % 3
        fp = face_of[piv]                                # shared by deb and fin
        P_fin = face_of[fin]["P"]                        # deb x pivot (on the face opposite fin)
        P_deb = face_of[deb]["P"]                        # fin x pivot
        P_piv = fp["P"]
        r_deb = fp["rail_in"] if fp["e_in"] == E3[deb] else fp["rail_out"]
        r_fin = fp["rail_in"] if fp["e_in"] == E3[fin] else fp["rail_out"]
        Q_deb = r_deb[0] + p[deb][piv] * r_deb[1] + d * r_deb[2]
        Q_fin = r_fin[0] + p[fin][piv] * r_fin[1] + d * r_fin[2]
        dmin = max(float(np.linalg.norm(Q_fin - P_fin)), float(np.linalg.norm(Q_deb - P_deb)))
        ddf = float(np.linalg.norm(Q_deb - Q_fin))
        g = dict(pivot=int(E3[piv]), deb=int(E3[deb]), fin=int(E3[fin]), P_fin=P_fin, P_deb=P_deb, P_piv=P_piv,
                 Q_deb=Q_deb, Q_fin=Q_fin, dist_min=dmin / diag, dist_debfin=ddf / diag)
        if same and dmin > 0 and abs(ddf - CC_TRI_RATIO * dmin) <= CC_TRI_MARGIN * dmin:
            g["cls"] = "threshold"
        elif same and ddf < CC_TRI_RATIO * dmin:
            g["cls"] = "tri"
        else:
            n = np.cross(Q_deb - P_fin, Q_fin - P_fin)
            ln = float(np.linalg.norm(n))
            off = abs(float((P_deb - P_fin) @ n)) / ln if ln > 0 else 0.0
            g["nonplanar"] = off / diag
            g["cls"] = "quad" if off <= CC_NONPLANAR * diag else "nonplanar"
        return g

    if same:
        def valid(i, t):
            a, b = (i + 1) % 3, (i + 2) % 3
            return p[a][i] - p[a][b] >= -t and p[b][i] - p[b][a] >= -t
        strict = [i for i in range(3) if valid(i, CC_TIE * diag)]
        lenient = [i for i in range(3) if valid(i, CC_LENIENT * diag)]
        cand = lenient if lenient else [0, 1, 2]
    else:
        odd = [i for i in range(3) if convex.count(convex[i]) == 1]
        cand = strict = lenient = odd
    gs = [geometry(i) for i in cand]

    def key(g):
        if g["cls"] == "tri":
            return ("tri",)
        if g["cls"] == "quad":
            return ("quad", np.vstack([g["P_fin"], g["Q_deb"], g["Q_fin"], g["P_deb"]]))
        return (g["cls"],)

    k0 = key(gs[0])
    agree = True
    for g in gs[1:]:
        k1 = key(g)
        if k1[0] != k0[0]:
            agree = False
        elif k0[0] == "quad":
            A, B = k0[1], k1[1]
            # the same quad up to the deb / fin naming: compare as point sets
            dm = max(float(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2).min(1).max()),
                     float(np.linalg.norm(B[:, None, :] - A[None, :, :], axis=2).min(1).max()))
            agree = agree and dm <= CC_SAME * diag
    g = dict(gs[0])
    g.update(mixed=not same, pivots=len(cand), strict=len(strict))
    if not agree:
        g["cls"] = "pivot"
    return g


def _find_vertex(V, p, tol):
    d = np.linalg.norm(V - p, axis=1)
    i = int(np.argmin(d))
    return i if float(d[i]) <= tol else -1


class _FanFace:
    def __init__(self, face, deb_nbr):
        self.face, self.deb_nbr = face, deb_nbr


def _fan_chain(w, x, y, deb, fin, rest):
    """the face[pivot] polygons around w, ordered from deb's strip to fin's strip (a planar B-rep face split into
    several polygons by in-face edges, e.g. an EXACT boolean's) -> [_FanFace] (first: its neighbour on deb's side)
    or None"""
    def other(f, v):
        vs = list(f.verts)
        i = vs.index(v)
        return [vs[i - 1], vs[(i + 1) % len(vs)]]

    def one_besides(f, v, u):
        c = [t for t in other(f, v) if t is not u]
        return c[0] if len(c) == 1 else None
    deb_nbr = one_besides(deb, w, x)
    fin_nbr = one_besides(fin, w, y)
    if deb_nbr is None or fin_nbr is None or not rest:
        return None
    left = list(rest)
    cur = [f for f in left if deb_nbr in other(f, w)]        # shares the EDGE (w, deb_nbr), not just the vertex
    if len(cur) != 1:
        return None
    chain, shared = [], deb_nbr
    cur = cur[0]
    while True:
        chain.append(_FanFace(cur, shared))
        left.remove(cur)
        shared = one_besides(cur, w, shared)
        if shared is None:
            return None
        if shared is fin_nbr:
            break
        cand = [f for f in left if shared in other(f, w)]
        if len(cand) != 1:
            return None
        cur = cand[0]
    return chain if not left else None


def _chamfer_corner_repair(ob, fkind, plan, diag):
    """Blender's triangle -> OCC's quad at every `quad` corner of `plan` (chamfer_corner_plan on the pre-bevel mesh):
    the vertex at P[pivot] splits into Q_deb (deb's strip, face[pivot], the corner) and Q_fin (fin's strip, face[pivot],
    the corner).  Faces are rebuilt with their own attributes (bmesh example faces); fkind is carried through a face
    layer.  -> (fkind, repaired, failed)"""
    import bmesh
    me = ob.data
    _write_attr(me, FACE_KIND_ATTR, "FACE", "INT", np.asarray(fkind, dtype=np.int64))
    V = _positions(me)
    tol = CC_POS_TOL * diag
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    repaired = failed = 0
    jobs = []
    for c in plan["repairs"]:
        iw = _find_vertex(V, c["P_piv"], tol)
        ix = _find_vertex(V, c["P_fin"], tol)
        iy = _find_vertex(V, c["P_deb"], tol)
        if min(iw, ix, iy) < 0 or len({iw, ix, iy}) < 3:
            c["cls"] = "repair"
            c["why"] = "corner points not found"
            failed += 1
            continue
        jobs.append((c, iw, ix, iy))
    vlist = list(bm.verts)                               # stable references (new vertices dirty the index table)
    for c, iw, ix, iy in jobs:
        w, x, y = vlist[iw], vlist[ix], vlist[iy]
        faces = list(w.link_faces)
        tri = [f for f in faces if len(f.verts) == 3 and x in f.verts and y in f.verts]
        deb = [f for f in faces if x in f.verts and f not in tri]
        fin = [f for f in faces if y in f.verts and f not in tri]
        rest = [f for f in faces if f not in tri and f not in deb and f not in fin]
        if len(tri) != 1 or len(deb) != 1 or len(fin) != 1 or not rest:
            c["cls"] = "repair"
            c["why"] = f"topology tri {len(tri)} deb {len(deb)} fin {len(fin)} face {len(rest)}"
            failed += 1
            continue
        tri, deb, fin = tri[0], deb[0], fin[0]
        chain = _fan_chain(w, x, y, deb, fin, rest)
        if chain is None:
            c["cls"] = "repair"
            c["why"] = "face[pivot] fan"
            failed += 1
            continue
        w.co = tuple(float(t) for t in c["Q_deb"])
        w3 = bm.verts.new(tuple(float(t) for t in c["Q_fin"]), w)
        old_edges = list(w.link_edges)
        new_faces = []
        # the corner triangle and the first face[pivot] polygon (next to deb's strip) take both vertices (w on deb's
        # side, w3 on fin's side); fin's strip and the other face[pivot] polygons of the fan take w3
        for f, mode, deb_side in ((tri, "split", x), (chain[0], "split", chain[0].deb_nbr), (fin, "swap", None)) + \
                tuple((p, "swap", None) for p in chain[1:]):
            f = getattr(f, "face", f)
            vs = list(f.verts)
            i = vs.index(w)
            if mode == "swap":
                vs[i] = w3
            else:
                vs[i:i + 1] = [w, w3] if vs[i - 1] is deb_side else [w3, w]
            new_faces.append((vs, f))
        for vs, f in new_faces:
            nf = bm.faces.new(vs, f)                     # the example face's attributes (BMFace.copy_from
            nf.normal_update()                           #   would invalidate the new face: Blender 5.0.1)
        for _, f in new_faces:
            bm.faces.remove(f)
        for e in old_edges:
            if e.is_valid and not e.link_faces:
                bm.edges.remove(e)
        repaired += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    fk = np.empty(len(me.polygons), dtype=np.int64)
    me.attributes[FACE_KIND_ATTR].data.foreach_get("value", fk)
    _remove_attr(me, FACE_KIND_ATTR)
    return fk, repaired, failed


# ---------------------------------------------------------------- arc snap
def _axis_of(st):
    """The rolling-ball axis of one strip: direction d, a point c0, radius r (center offset side by convexity).
    None for a degenerate strip (zero length, or faces back to back: n0 . n1 = -1)."""
    d = st["pb"] - st["pa"]
    nd = float(np.linalg.norm(d))
    if nd < 1e-15:
        return None
    d = d / nd
    n0, n1 = st["n0"], st["n1"]
    c = float(n0 @ n1)
    if 1.0 + c < 1e-9:
        return None
    s = -st["r"] if st["convex"] else st["r"]
    c0 = st["pa"] + (s / (1.0 + c)) * (n0 + n1)
    return d, c0, st["r"]


def _perp(v, d):
    return v - (v @ d) * d


def _onto_cylinder(p, u, d, c0, r):
    """p + t u (t nearest 0) at distance r from the axis (c0, d); None if the line misses the cylinder."""
    q = _perp(p - c0, d)
    w = _perp(u, d)
    A, B, C = float(w @ w), 2.0 * float(q @ w), float(q @ q) - r * r
    if A < 1e-18:
        return None
    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    ts = ((-B - sq) / (2 * A), (-B + sq) / (2 * A))
    t = min(ts, key=abs)
    return p + t * u


def _old_planes(pm, new_face, v_faces):
    """distinct planes (normal, offset) of the OLD faces around a vertex"""
    planes = []
    for f in v_faces:
        if new_face[f]:
            continue
        n = pm.face_normal[f]
        if not np.isfinite(n).all() or np.linalg.norm(n) < 0.5:
            continue
        off = float(n @ pm.face_center[f])
        if not any(abs(float(n @ m) - 1.0) < 1e-7 and abs(off - o) < 1e-7 for m, o in planes):
            planes.append((n, off))
    return planes


def _arc_snap(me, pm, new_face, face_strip, face_vm, origin, strips, segments):
    """Move each bevel-profile vertex onto the exact rolling-ball surface (see the module docstring).

    A strip END's profile (segments + 1 vertices made at one original vertex) is redistributed UNIFORMLY in angle
    between its two tangent points (Blender's affine profile crowds them: radial projection alone left 8.4e-4 of
    the diagonal on a 30 deg wedge at 16 segments), each vertex staying in the plane it must stay in: its
    old face (an end cap), the miter plane (two strips meeting), else its own cross-section.  Corner-patch vertices
    go onto the ball.  Strips without an axis (degenerate) are left as Blender made them.  Returns the number of
    vertices moved."""
    nV = pm.n_verts
    v_faces = [[] for _ in range(nV)]
    for f, v in zip(pm.corner_face.tolist(), pm.corner_vert.tolist()):
        v_faces[v].append(f)
    axes = {k: _axis_of(st) for k, st in strips.items()}
    radii = [a[2] for a in axes.values() if a is not None]
    if not radii:
        return 0
    rmax = max(radii)
    V = pm.V.copy()
    info = {}
    groups = {}
    for v in range(nV):
        fs = v_faces[v]
        nf = [f for f in fs if new_face[f]]
        if not nf:
            continue
        sts = sorted({int(face_strip[f]) for f in nf if face_strip[f] >= 0})
        in_vm = any(face_vm[f] >= 0 for f in nf)
        planes = _old_planes(pm, new_face, fs)
        info[v] = (sts, in_vm, planes)
        for e in sts:
            groups.setdefault((e, int(origin[v])), []).append(v)
    target = {}
    done = set()
    # A. uniform profiles per strip end
    for (e, end), vs in groups.items():
        if len(vs) != segments + 1 or axes.get(e) is None:
            continue
        d, c0, r = axes[e]
        Q = np.array([_perp(V[v] - c0, d) for v in vs])
        nq = np.linalg.norm(Q, axis=1)
        if (nq < 1e-12).any():
            continue
        m = (Q / nq[:, None]).sum(0)
        if np.linalg.norm(m) < 1e-9:
            continue
        u = m / np.linalg.norm(m)
        w = np.cross(d, u)
        phi = np.arctan2(Q @ w, Q @ u)
        order = np.argsort(phi)
        ends = (vs[order[0]], vs[order[-1]])
        if any(len(info[x][2]) < 1 and len(info[x][0]) < 2 for x in ends):
            continue                                     # the tangent points must sit on an old face / miter
        f0, f1 = phi[order[0]], phi[order[-1]]
        for k in range(1, segments):
            v = vs[order[k]]
            if v in done:
                continue
            sts, in_vm, planes = info[v]
            a = f0 + (f1 - f0) * k / segments
            base = c0 + r * (math.cos(a) * u + math.sin(a) * w)
            plane = None
            if len(sts) == 2 and not in_vm:
                mp = _miter_plane(sts, strips, axes, end)
                if mp is None:
                    continue
                plane = mp
            elif len(sts) == 1 and len(planes) == 1:
                plane = (planes[0][0], planes[0][1])
            elif len(sts) == 1 and not planes:
                plane = (d, float(d @ V[v]))             # its own cross-section
            else:
                continue
            n, off = plane
            nd = float(n @ d)
            if abs(nd) < 1e-9:
                continue
            q = base + ((off - float(n @ base)) / nd) * d
            if len(sts) == 2:
                ax2 = axes.get(sts[1] if sts[0] == e else sts[0])
                if ax2 is None:
                    continue
                d2, c2, r2 = ax2
                if abs(np.linalg.norm(_perp(q - c2, d2)) - r2) > 1e-6 * max(1.0, r2):
                    continue
            target[v] = q
            done.add(v)
    # B. what A did not place
    for v, (sts, in_vm, planes) in info.items():
        if v in target or len(planes) >= 2:
            continue
        p = V[v]
        q = None
        if len(sts) == 1:
            if axes.get(sts[0]) is None:
                continue
            d, c0, r = axes[sts[0]]
            if not planes:
                rad = _perp(p - c0, d)
                nr = np.linalg.norm(rad)
                if nr > 1e-12:
                    q = c0 + ((p - c0) @ d) * d + rad * (r / nr)
            else:
                n = planes[0][0]
                uu = _perp(_perp(p - c0, d), n)          # the radial direction, inside the old face's plane
                if np.linalg.norm(uu) > 1e-12:
                    q = _onto_cylinder(p, uu / np.linalg.norm(uu), d, c0, r)
        elif len(sts) == 2 and not in_vm:
            q = _junction(p, sts, strips, axes, int(origin[v]), planes)
        elif in_vm and not sts:
            q = _ball(p, int(origin[v]), strips, axes)
        if q is not None:
            target[v] = q
    moved = 0
    for v, q in target.items():
        if np.isfinite(q).all() and np.linalg.norm(q - V[v]) < 2.0 * rmax:
            V[v] = q
            moved += 1
    if moved:
        me.vertices.foreach_set("co", V.ravel().tolist())
        me.update()
    STATS["snapped"] += moved
    return moved


def _miter_plane(sts, strips, axes, v0):
    """(normal, offset) of the miter plane of two strips meeting at original vertex v0: through the axes' common
    point, normal = the difference of the two edge directions leaving v0 (equal radii only)."""
    if axes.get(sts[0]) is None or axes.get(sts[1]) is None:
        return None
    (d1, c1, r1), (d2, c2, r2) = axes[sts[0]], axes[sts[1]]
    if abs(r1 - r2) > SNAP_RADIUS_TOL * max(r1, r2):
        return None
    s1, s2 = strips[sts[0]], strips[sts[1]]
    if v0 not in (s1["va"], s1["vb"]) or v0 not in (s2["va"], s2["vb"]):
        return None

    def away(st):
        a, b = (st["pa"], st["pb"]) if st["va"] == v0 else (st["pb"], st["pa"])
        t = b - a
        return t / np.linalg.norm(t)
    nb = away(s1) - away(s2)
    if np.linalg.norm(nb) < 1e-9:
        return None
    nb = nb / np.linalg.norm(nb)
    w0 = c1 - c2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    dd, e = d1 @ w0, d2 @ w0
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None
    X1 = c1 + ((b * e - c * dd) / den) * d1
    X2 = c2 + ((a * e - b * dd) / den) * d2
    if np.linalg.norm(X1 - X2) > 1e-6 * max(1.0, r1):
        return None
    return nb, float(nb @ (0.5 * (X1 + X2)))


def _junction(p, sts, strips, axes, v0, planes):
    """A vertex shared by two strips that meet at original vertex v0 (equal radii), placed on its own: the miter
    plane, along the face line (one old face) or the projected radial direction."""
    mp = _miter_plane(sts, strips, axes, v0)
    if mp is None:
        return None
    nb, off = mp
    (d1, c1, r1), (d2, c2, r2) = axes[sts[0]], axes[sts[1]]
    p_in = p - (float(p @ nb) - off) * nb
    if not planes:
        u = _perp(_perp(p_in - c1, d1), nb)
    else:
        u = np.cross(planes[0][0], nb)
    if np.linalg.norm(u) < 1e-12:
        return None
    q = _onto_cylinder(p_in, u / np.linalg.norm(u), d1, c1, r1)
    if q is None or abs(np.linalg.norm(_perp(q - c2, d2)) - r2) > 1e-6 * max(1.0, r2):
        return None
    return q


def _ball(p, v0, strips, axes):
    """A corner-patch vertex at original vertex v0 where >= 3 strips of equal radius meet: the rolling ball through
    the common point of their axes."""
    ks = [k for k, st in strips.items() if v0 in (st["va"], st["vb"])]
    if len(ks) < 3 or any(axes.get(k) is None for k in ks):
        return None
    rs = [axes[k][2] for k in ks]
    if max(rs) - min(rs) > SNAP_RADIUS_TOL * max(rs):
        return None
    if len({strips[k]["convex"] for k in ks}) != 1:
        return None
    # least-squares common point of the axes
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for k in ks:
        d, c0, _ = axes[k]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c0
    try:
        C = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    for k in ks:
        d, c0, r = axes[k]
        if np.linalg.norm(_perp(C - c0, d)) > 1e-6 * max(1.0, r):
            return None
    r = rs[0]
    u = p - C
    nu = np.linalg.norm(u)
    if nu < 1e-12:
        return None
    return C + u * (r / nu)


# ===================================================================== segments rules
def segments_for_turn(per90, turn):
    """fillet@v1's `segments` counts per 90 deg of turn -> the Bevel segments of a call whose
    steepest selected edge turns by `turn` rad (angle between the face normals): the registry's rule
    max(1, ceil(per90 * max(0, turn - TURN_TOL) / 90 deg)) -- one rule, geofunc_rt/registry.py fillet_segments
    (TURN_TOL absorbs float32 normals: a 90 deg edge measures up to +1.75e-7 rad)."""
    from . import registry
    return int(registry.fillet_segments(int(per90), float(turn)))


_LAST_CALL: dict = {}      # the current edge-op call (op, r, segments = the Bevel count, segments_in = the argument,
#                            selected): set before CALL_HOOK runs, read by executor hooks
CALL_HOOK = None           # executor hook: fn(op, r, segments (= the ARGUMENT), md, emask, edges) after selection and
#                            the segments rule (no effect on geometry); the Bevel count is _LAST_CALL["segments"]


def chord_segments(r, diag, turn, tau=CHORD_TAU, corner=False, lo=2, hi=64):
    """`segments` a writes for a fillet of radius r on a part of bounding-box diagonal `diag`, whose edges turn by at most `turn` rad (= pi - the smallest interior angle): the fewest n with chord sagitta r * (1 - cos(turn / (2 n))) <= tau * diag (corner=True: a call that makes corner patches, tau / CORNER_FACTOR), clamped to [lo, hi]."""
    if not (r > 0 and diag > 0 and turn > 0):
        return lo
    t = tau / (CORNER_FACTOR if corner else 1.0)
    x = 1.0 - t * diag / r
    if x <= -1.0:
        return lo
    dmax = 2.0 * math.acos(max(-1.0, min(1.0, x)))
    if dmax <= 0:
        return hi
    return int(min(hi, max(lo, math.ceil(turn / dmax - 1e-9))))


# ===================================================================== value-level words
def _check_dims(op, r, segments):
    if not (isinstance(r, numbers.Real) and not isinstance(r, bool) and math.isfinite(float(r)) and r > 0):
        raise ValueError(f"gf.{op}: radius / distance must be a positive number, got {r!r}")
    if isinstance(segments, bool) or not isinstance(segments, numbers.Real) or int(segments) != segments \
            or int(segments) < SEGMENTS_MIN[op]:
        raise ValueError(f"gf.{op}: segments must be an integer >= {SEGMENTS_MIN[op]}, got {segments!r}")


def _select_edges(md, edges, op):
    """(selected edge mask, degenerate edges dropped from it).  Explicit selectors are evaluated over the feature
    candidates INCLUDING degenerate edges, so a selection that names one is reported, not silently emptied."""
    cand = _candidates(md)
    deg = cand & degenerate_mask(md)
    if edges is None:
        sel = cand
    else:
        if not isinstance(edges, S.Sel):
            raise TypeError(f"gf.{op}: edges= takes a gf.sel selector, got {type(edges).__name__}")
        sel = S.evaluate(edges, md, "EDGE", universe=cand, tag_ids=dict(_TAGS))
    drop = sel & deg
    return sel & ~deg, int(drop.sum())


def fillet(x, r, *, edges=None, segments=8):
    """Round the selected edges of a mesh value with radius r (spec 5.6).  edges=None: every feature edge (v1) /
    Bevel ANGLE 30 deg (v0)."""
    _check_dims("fillet", r, segments)
    STATS["fillet"] += 1
    if profile()["fillet"] == "v0":
        return _fillet_v0(x, float(r), edges, int(segments))
    return _edge_island("fillet", x, float(r), edges, int(segments))


def chamfer(x, d, *, edges=None, d2=None):
    """Bevel the selected edges flat, setback d along both faces (CadQuery's symmetric chamfer"""
    if d2 is not None and not (isinstance(d2, numbers.Real) and float(d2) == float(d)):
        raise NotImplementedError("gf.chamfer(d2=): the asymmetric chamfer is not served by this edge profile (spec 5.6)")
    _check_dims("chamfer", d, 1)
    STATS["chamfer"] += 1
    return _edge_island("chamfer", x, float(d), edges, 1)


def _edge_island(op, x, r, edges, segments):
    ob = realize(x)
    md = MeshData(ob.data)
    emask, n_deg = _select_edges(md, edges, op)
    seg_in = int(segments)
    if op == "fillet" and emask.any():
        segments = segments_for_turn(segments, float(md.edge_angle[emask].max()))
    # _LAST_CALL before the hook: `segments` = the Bevel count this call uses, `segments_in` = the word's
    # argument (per 90 deg for a fillet); empty selections are recorded too (selected 0)
    _LAST_CALL.clear()
    _LAST_CALL.update(op=op, r=float(r), segments=int(segments), segments_in=seg_in, selected=int(emask.sum()))
    if CALL_HOOK is not None:                            # executor-side statistics
        CALL_HOOK(op=op, r=float(r), segments=seg_in, md=md, emask=emask, edges=edges)
    if n_deg:
        _event(op, "degenerate_edge", n=n_deg, edges=_srepr(edges))
    if not emask.any():
        _event(op, "empty_sel", edges=_srepr(edges))
        _drop_obj(ob)
        return x
    params = BEVEL_V1 if op == "fillet" else dict(BEVEL_V1, **BEVEL_V1_CHAMFER)
    info = bevel_edges(ob, r, emask, segments, kind=op, params=params, md=md)
    if info["clamp"]:
        _event(op, "clamp", r=r, selected=info["selected"])
    if info["corners"]:
        kw = {}
        if op == "chamfer":
            kw["kinds"] = {k: n for k, n in sorted(info.get("corner_classes", {}).items()) if k in CC_REFUSE}
        _event(op, f"{op}_corner", corners=info["corners"], selected=info["selected"], **kw)
    return handback(ob)


ASYM_EXT = 0.05          # x bbox diagonal: the cutter's extension past the edge ends / outside the faces
ASYM_EXT_TRY = (1.0, 0.25, 0.0625, 0.015625)   # x ASYM_EXT: the extensions tried in turn (18a; 19a: + 1/64)
ASYM_VOL_REL = 1e-4      # the CHIP (the solid ^ the cutter) has the planned wedge's volume within this x the wedge ...
ASYM_VOL_F32 = 4e-7      #   ... + this x max|coordinate| x the chip's surface area (float32 rounding, see 19a)
ASYM_PLANE_TOL = 1e-5    # x diag: the positional tolerance (planes, surviving / new vertices, the planned strip)
ASYM_VERSION = "chamfer_d2-proto-2026-10-19a"


class AsymRefused(NotImplementedError):
    """the asymmetric chamfer's lowering does not cover this edge (spec 5.6: refused, and not approximated)"""


def _asym_plan(md, emask, fmask, d, d2):
    """per selected edge: the edge (p0, p1, t), the inward directions in the reference / other face (mr, mo), their
    normals, the end planes and the planned strip (19a), or raise AsymRefused"""
    diag = max(md.diag(), 1e-30)
    feat = feature_mask(md) | emask
    soft = soft_mask(md)
    crv = md.face_int(ATTR["crv"])
    cnt = np.bincount(md.E[emask].ravel(), minlength=md.n_verts)
    nfeat = np.bincount(md.E[feat].ravel(), minlength=md.n_verts)
    prev = _corner_prev(md)
    order = np.argsort(md.corner_vert, kind="stable")
    cstart = np.searchsorted(md.corner_vert[order], np.arange(md.n_verts + 1))
    plans = []
    for e in np.nonzero(emask)[0].tolist():
        f0, f1 = int(md.ef0[e]), int(md.ef1[e])
        in0, in1 = bool(fmask[f0]), bool(fmask[f1])
        if in0 == in1:
            raise AsymRefused(f"chamfer(d2=): the face= selector picks {'both' if in0 else 'neither'} face(s) of an "
                              "edge (it must pick exactly one: the face d is measured along)")
        if not md.edge_convex[e]:
            raise AsymRefused("chamfer(d2=): concave edge (prototype: convex edges only)")
        fr, fo = (f0, f1) if in0 else (f1, f0)
        for f in (fr, fo):
            s, n = md.loop_start[f], md.loop_total[f]
            es = md.corner_edge[s:s + n]
            cf = 0 if crv is None else int(crv[f])
            if cf > 0 or (cf == 0 and (soft[es] & (md.edge_angle[es] > FEATURE_EPS)).any()):
                raise AsymRefused("chamfer(d2=): an adjacent face is not a plane")
        va, vb = (int(v) for v in md.E[e])
        for v in (va, vb):
            if cnt[v] != 1 or nfeat[v] != 3:
                raise AsymRefused("chamfer(d2=): an edge end is not free (another chamfered edge, or not three sharp "
                                  "edges at the vertex)")
        p0, p1 = md.V[va].copy(), md.V[vb].copy()
        t = p1 - p0
        L = float(np.linalg.norm(t))
        if L <= 0:
            raise AsymRefused("chamfer(d2=): zero-length edge")
        t /= L
        # the end test: past each end the edge line leaves the solid (every face at the end vertex other than the two
        # edge faces is a plane the extension crosses outwards)
        ends = []
        for v, out in ((va, -t), (vb, t)):
            um = _Umbrella(md, v, order[cstart[v]:cstart[v + 1]], prev, feat)
            if not um.ok:
                raise AsymRefused("chamfer(d2=): non-manifold end vertex")
            n_end = None
            for it in um.items:
                f = it[0]
                if f in (fr, fo):
                    continue
                if float(md.face_normal[f] @ out) <= 1e-6:
                    raise AsymRefused("chamfer(d2=): the edge does not leave the solid past its end")
                if n_end is None:
                    n_end = md.face_normal[f].copy()
                elif float(np.linalg.norm(np.cross(n_end, md.face_normal[f]))) > 1e-6:
                    # the planned removal (asym_chamfer_object's volume check) needs ONE end plane
                    raise AsymRefused("chamfer(d2=): the end face at an edge end is not one plane")
            if n_end is None:
                raise AsymRefused("chamfer(d2=): no end face at an edge end")
            ends.append((n_end / np.linalg.norm(n_end), out, md.V[v].copy()))
        nr, no = md.face_normal[fr], md.face_normal[fo]
        # inward directions in each face, perpendicular to the edge
        mr = np.cross(nr, t)
        mr *= -1.0 if float(mr @ (md.face_center[fr] - p0)) < 0 else 1.0
        mo = np.cross(no, t)
        mo *= -1.0 if float(mo @ (md.face_center[fo] - p0)) < 0 else 1.0
        mr /= np.linalg.norm(mr)
        mo /= np.linalg.norm(mo)
        # the offset lines must stay inside their faces (OCC fails / Blender would cut through the next face)
        for f, m_, dd in ((fr, mr, d), (fo, mo, d2)):
            s, n = md.loop_start[f], md.loop_total[f]
            width = float(((md.V[md.corner_vert[s:s + n]] - p0) @ m_).max())
            if dd >= width * (1.0 - 1e-6):
                raise AsymRefused("chamfer(d2=): the distance reaches past the adjacent face (OCC fails: clamp)")
        # the planned removal: the wedge of triangle T = (edge point, + d mr, + d2 mo) along the
        # edge, ended by each end's plane n_end . (x - P_end) = 0: the wedge reaches s(q) = -(n_end . q) / (n_end .
        # out) past the end's normal section at the offset q, so its volume = area(T) x (L + s(centroid) at both ends)
        def reach(q, n_end, out):
            return -float(n_end @ q) / float(n_end @ out)
        q = (d * mr + d2 * mo) / 3.0
        area = 0.5 * float(np.linalg.norm(np.cross(d * mr, d2 * mo)))
        qb, qc = d * mr, d2 * mo
        nc = np.cross(qb - qc, t)
        nc /= np.linalg.norm(nc)
        u = (qb - qc) / np.linalg.norm(qb - qc)              # across the strip, from the C line to the B line
        Ba, Ca, Bb, Cb = (P + qq + reach(qq, n_end, out) * out for (n_end, out, P), qq in
                          ((ends[0], qb), (ends[0], qc), (ends[1], qb), (ends[1], qc)))
        quad = [Ba, Ca, Cb, Bb]
        strip = dict(n=nc, c=float(nc @ (p0 + qb)), u=u, w=float(np.linalg.norm(qb - qc)), c0=p0 + qc,
                     ends=[(n_end, float(n_end @ P)) for n_end, _, P in ends],
                     area=0.5 * float(np.linalg.norm(np.cross(Bb - Ca, Cb - Ba))),
                     perim=float(sum(np.linalg.norm(quad[i] - quad[i - 1]) for i in range(4))))
        plans.append(dict(e=e, v=(va, vb), p0=p0, p1=p1, t=t, mr=mr, mo=mo, nr=nr, no=no, ext=ASYM_EXT * diag,
                          removed=area * (L + sum(reach(q, n_end, out) for n_end, out, _ in ends)),
                          end_reach=[max(0.0, reach(qb, n_end, out), reach(qc, n_end, out))
                                     for n_end, out, _ in ends],
                          strip=strip))
    return plans


def _asym_cutter(pl, d, d2, ext=None):
    """the cutter prism (V, F) of one edge: triangle (A, B, C) with A on the edge, B = d along the reference face, C =
    d2 along the other, enlarged OUTSIDE the solid (A along the outward bisector, B / C along the chamfer line BC) by
    `ext` (default pl["ext"]) and extruded past each end by it + the end plane's reach at the offset lines (19a)"""
    p0, p1, t = pl["p0"], pl["p1"], pl["t"]
    ext = pl["ext"] if ext is None else ext
    B0 = d * pl["mr"]
    C0 = d2 * pl["mo"]
    u = (B0 - C0) / np.linalg.norm(B0 - C0)
    B = B0 + ext * u
    C = C0 - ext * u
    A = ext * (pl["nr"] + pl["no"]) / max(np.linalg.norm(pl["nr"] + pl["no"]), 1e-12)
    tri = [A, B, C]
    ra, rb = pl.get("end_reach", (0.0, 0.0))
    a, b = p0 - (ext + ra) * t, p1 + (ext + rb) * t
    V = [a + q for q in tri] + [b + q for q in tri]
    F = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
    return V, F


def chamfer_asym(x, d, d2, *, edges=None, face=None):
    """PROTOTYPE of chamfer(x, d, edges=..., d2=d2, face=F) (): d along the face of each selected edge that the FACE selector `face` picks, d2 along the other."""
    _check_dims("chamfer", d, 1)
    _check_dims("chamfer", d2, 1)
    if not isinstance(face, S.Sel):
        raise AsymRefused("chamfer(d2=): face= (a gf.sel face selector) names the face d is measured along")
    ob = realize(x)
    md = MeshData(ob.data)
    emask, n_deg = _select_edges(md, edges, "chamfer")
    if n_deg:
        _drop_obj(ob)
        raise AsymRefused("chamfer(d2=): degenerate edge selected")
    if not emask.any():
        _event("chamfer", "empty_sel", edges=_srepr(edges))
        _drop_obj(ob)
        return x
    fmask = S.evaluate(face, md, "FACE", tag_ids=dict(_TAGS))
    try:
        asym_chamfer_object(ob, float(d), float(d2), emask, fmask, md=md)
    except AsymRefused:
        _drop_obj(ob)
        raise
    STATS["chamfer"] += 1
    return handback(ob)


def asym_chamfer_object(ob, d, d2, emask, fmask, md=None):
    """the asymmetric chamfer on a world-frame mesh object, in place (the probes call it directly)."""
    import bpy
    md = md or MeshData(ob.data)
    plans = _asym_plan(md, np.asarray(emask, dtype=bool), np.asarray(fmask, dtype=bool), d, d2)
    diag = max(md.diag(), 1e-30)
    tol = ASYM_PLANE_TOL * diag
    want = sum(pl["removed"] for pl in plans)
    planes = _asym_planes(md, plans)
    keep = np.ones(md.n_verts, dtype=bool)
    for pl in plans:
        keep[list(pl["v"])] = False
    orig = ob.data
    why = []
    for k in ASYM_EXT_TRY:
        ob.data = orig.copy()
        chips = _asym_cut(ob, plans, d, d2, k * ASYM_EXT * diag)
        got = sum(c["vol"] for c in chips)
        vtol = ASYM_VOL_REL * want + ASYM_VOL_F32 * sum(c["R"] * c["area"] for c in chips)
        off = _asym_off_plane(ob.data, planes, tol)
        bad = _asym_check(ob.data, md, plans, keep, tol)
        if abs(got - want) <= vtol and not off and not bad:
            break
        why.append(dict(ext=k, removed=got, planned=want, vol_tol=vtol, off_plane_faces=off, **bad))
        tmp = ob.data
        ob.data = orig
        bpy.data.meshes.remove(tmp)
    else:
        raise AsymRefused(f"chamfer(d2=): the cut reaches other material of the solid (a wall / boss next to the "
                          f"edge) at every cutter extension: {why}")
    bpy.data.meshes.remove(orig)
    return _asym_label(ob, plans, d, d2, info=dict(ext=k, removed=got, planned=want, vol_tol=vtol))


def _mesh_volume(me):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    v = abs(float(bm.calc_volume(signed=True)))
    bm.free()
    return v


def _asym_planes(md, plans):
    """(normals (k, 3), offsets (k,)) of every original face's plane and every edge's chamfer plane"""
    N = [md.face_normal] + [pl["strip"]["n"][None] for pl in plans]
    C = [np.einsum("ij,ij->i", md.face_normal, md.face_center)] + [np.array([pl["strip"]["c"]]) for pl in plans]
    return np.concatenate(N).astype(np.float64), np.concatenate(C).astype(np.float64)


def _asym_off_plane(me, planes, tol):
    """the number of faces of `me` with a vertex off every candidate plane (each face tested against all planes)"""
    md = MeshData(me)
    N, C = planes
    bad = 0
    for f in range(md.n_faces):
        s, n = md.loop_start[f], md.loop_total[f]
        P = md.V[md.corner_vert[s:s + n]]
        dev = np.abs(P @ N.T - C[None, :]).max(axis=0)
        if not bool((dev <= tol).any()):
            bad += 1
    return bad


def _in_strip(st, P, tol):
    """(n,) bool: the points P (n, 3) lie in the planned strip `st` (on its chamfer plane, between its offset lines,
    inside both end planes), within tol"""
    P = np.atleast_2d(P)
    ok = np.abs(P @ st["n"] - st["c"]) <= tol
    s = (P - st["c0"]) @ st["u"]
    ok &= (s >= -tol) & (s <= st["w"] + tol)
    for n_end, c_end in st["ends"]:
        ok &= P @ n_end - c_end <= tol
    return ok


def _nearest_dist(src, qry):
    """distance from each point of qry (m, 3) to the nearest point of src (n, 3) (mathutils KD tree)"""
    from mathutils import kdtree
    if not len(src):
        return np.full(len(qry), np.inf)
    kd = kdtree.KDTree(len(src))
    for i, co in enumerate(src):
        kd.insert(tuple(map(float, co)), i)
    kd.balance()
    return np.array([kd.find(tuple(map(float, q)))[2] for q in qry], dtype=np.float64)


def _asym_check(me, md0, plans, keep, tol):
    """19a: the cut result `me` is the solid `md0` minus the planned wedges, position by position
    (tol = ASYM_PLANE_TOL x diag) -> {} or the failures: lost_vertices (an original vertex other than the chamfered
    edges' ends is gone: a notch), new_off_strip (a new vertex outside every planned strip), stray_chamfer_faces (a
    face on a chamfer plane outside its strip), strip_faces (a strip is not exactly one face), strip_area (a strip
    face's area differs from the planned strip by more than tol x its perimeter)"""
    m2 = MeshData(me)
    bad = {}
    lost = int((_nearest_dist(m2.V, md0.V[keep]) > tol).sum()) if keep.any() else 0
    if lost:
        bad["lost_vertices"] = lost
    new = _nearest_dist(md0.V, m2.V) > tol
    if new.any():
        ins = np.zeros(int(new.sum()), dtype=bool)
        for pl in plans:
            ins |= _in_strip(pl["strip"], m2.V[new], tol)
        if (~ins).any():
            bad["new_off_strip"] = int((~ins).sum())
    stray, counts, dev = 0, [0] * len(plans), [0.0] * len(plans)
    areas = [0.0] * len(plans)
    for f in range(m2.n_faces):
        s, n = m2.loop_start[f], m2.loop_total[f]
        P = m2.V[m2.corner_vert[s:s + n]]
        on = [k for k, pl in enumerate(plans) if float(np.abs(P @ pl["strip"]["n"] - pl["strip"]["c"]).max()) <= tol]
        if not on:
            continue
        home = [k for k in on if bool(_in_strip(plans[k]["strip"], P, tol).all())]
        if not home:
            stray += 1
            continue
        k = home[0]
        counts[k] += 1
        Q = P - P[0]
        areas[k] += 0.5 * float(np.linalg.norm(np.cross(Q, np.roll(Q, -1, axis=0)).sum(axis=0)))
    if stray:
        bad["stray_chamfer_faces"] = stray
    if any(c != 1 for c in counts):
        bad["strip_faces"] = counts
    for k, pl in enumerate(plans):
        dev[k] = abs(areas[k] - pl["strip"]["area"])
    if any(dev[k] > tol * pl["strip"]["perim"] for k, pl in enumerate(plans)):
        bad["strip_area"] = [(round(areas[k], 12), round(pl["strip"]["area"], 12)) for k, pl in enumerate(plans)]
    return bad


def _bool_apply(ob, cut, op):
    import bpy
    m = ob.modifiers.new("gf_asym", "BOOLEAN")
    _modpin().pin(m)
    m.operation = op
    m.solver = "EXACT"
    m.object = cut
    bpy.context.view_layer.objects.active = ob
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=m.name)


def _chip_measure(me, origin):
    """the chip's volume (double precision, about `origin`), surface area and max |coordinate| (19a)"""
    me.calc_loop_triangles()
    nV, nT = len(me.vertices), len(me.loop_triangles)
    if not nT:
        return dict(vol=0.0, area=0.0, R=0.0)
    V = np.empty(nV * 3, dtype=np.float64)
    me.vertices.foreach_get("co", V)
    V = V.reshape(nV, 3)
    T = np.empty(nT * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", T)
    T = T.reshape(nT, 3)
    a, b, c = V[T[:, 0]] - origin, V[T[:, 1]] - origin, V[T[:, 2]] - origin
    vol = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)
    area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    return dict(vol=vol, area=area, R=float(np.abs(V).max()))


def _asym_cut(ob, plans, d, d2, ext):
    """cut each edge's prism from `ob` (EXACT DIFFERENCE); before each cut, the chip = the current solid ^ the prism
    (EXACT INTERSECT on a copy) is measured (19a) -> [chip per edge]"""
    import bmesh
    import bpy
    chips = []
    for pl in plans:
        V, F = _asym_cutter(pl, d, d2, ext)
        me = bpy.data.meshes.new(_nm("c"))
        me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(f) for f in F])
        me.update()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        cut = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(cut)
        chip = bpy.data.objects.new(_nm("k"), ob.data.copy())
        bpy.context.scene.collection.objects.link(chip)
        _bool_apply(chip, cut, "INTERSECT")
        chips.append(_chip_measure(chip.data, pl["p0"]))
        _drop_obj(chip)
        _bool_apply(ob, cut, "DIFFERENCE")
        _drop_obj(cut)
    return chips


def _asym_label(ob, plans, d, d2, info=None):
    # the new faces: on a chamfer plane (gf_eop 3, known flat, no name / segment / role tag)
    pm = MeshData(ob.data)
    on = np.zeros(pm.n_faces, dtype=bool)
    tol = 1e-6 * max(pm.diag(), 1e-30)
    for pl in plans:
        n, c = pl["strip"]["n"], pl["strip"]["c"]
        on |= (np.abs(pm.face_center @ n - c) <= tol) & (np.abs(np.abs(pm.face_normal @ n) - 1.0) <= 1e-5)
    eop = pm.face_int(ATTR["eop"])
    eop = np.zeros(pm.n_faces, dtype=np.int64) if eop is None else eop
    _write_attr(ob.data, ATTR["eop"], "FACE", "INT", np.where(on, EOP_CHAMFER, eop))
    crv = pm.face_int(ATTR["crv"])
    crv = np.zeros(pm.n_faces, dtype=np.int64) if crv is None else crv
    _write_attr(ob.data, ATTR["crv"], "FACE", "INT", np.where(on, -1, crv))
    for name in (ATTR["tag"], ATTR["seg"], ATTR["role"]):
        vals = pm.face_int(name)
        if vals is not None:
            _write_attr(ob.data, name, "FACE", "INT", np.where(on, 0, vals))
    ob.data.update()
    return dict(edges=len(plans), chamfer_faces=int(on.sum()), version=ASYM_VERSION, **(info or {}))


def _fillet_v0(x, w, edges, segments):
    """fillet@v0 = today's pf.shape.bevel(mesh) island, verbatim (spec 5.6 / 8.3)."""
    _mc = layer("mc")
    if _mc._spec_of(x) is not None:
        raise TypeError("fillet is the MESH word; a curve's corners are round_corners(mode='offset')")
    if edges is None:
        return _mc.bevel(x, w, segments)
    if isinstance(edges, S.Sel) and edges.op == "sharp":
        a = float(edges.args[0])
        return _mc._mesh_island(x, lambda n: _bevel_v0_angle(n, w, segments, a))
    raise NotImplementedError("fillet@v0 supports edges=None and edges=gf.sel.sharp(a) only (spec 5.6)")


def _bevel_v0_angle(name, width, segments, angle):
    """.bevel with the ANGLE limit set explicitly (the same calls, in the same order)."""
    import bpy
    if width == 0:
        return
    obj = bpy.data.objects.get(name)
    obj.select_set(True)
    bpy.data.objects[name].modifiers.new("Bevel", "BEVEL")
    _modpin().pin(bpy.data.objects[name].modifiers["Bevel"])
    bpy.data.objects[name].modifiers["Bevel"].width = width
    bpy.data.objects[name].modifiers["Bevel"].segments = segments
    bpy.data.objects[name].modifiers["Bevel"].angle_limit = angle
    bpy.context.view_layer.objects.active = bpy.data.objects[name]
    bpy.ops.object.modifier_apply(modifier="Bevel")


def tag(x, name, sel=None):
    """Name-tag a value (spec 5.8 / 6.1): sel=None tags the whole value -- its faces (gf_tag) and, on a profile
    segment, the segment (gf_seg CURVE, carried to the swept side faces' gf_seg FACE by `solid`); a selector tags
    the selected faces (an island).  gf_tag and gf_seg are separate attributes: a body tag keeps the segment tags."""
    if isinstance(x, (list, tuple)) and sel is None:     # a polygon / profile list: every segment
        return type(x)(tag(s, name) for s in x)
    STATS["tag"] += 1
    tid = tag_id(name)
    if sel is None:
        geo = _pf().nodes.geo
        g = geo.store_named_attribute(x, name=ATTR["tag"], value=int(tid), domain="FACE", data_type=_dt("INT"))
        return geo.store_named_attribute(g, name=ATTR["seg"], value=int(tid), domain="CURVE", data_type=_dt("INT"))
    if not isinstance(sel, S.Sel):
        raise TypeError(f"gf.tag: sel takes a gf.sel selector, got {type(sel).__name__}")
    ob = realize(x)
    md = MeshData(ob.data)
    fm = S.evaluate(sel, md, "FACE", tag_ids=dict(_TAGS))
    if not fm.any():
        _event("tag", "empty_sel", sel=_srepr(sel))
    cur = md.face_int(ATTR["tag"])
    cur = np.zeros(md.n_faces, dtype=np.int64) if cur is None else cur
    _write_attr(ob.data, ATTR["tag"], "FACE", "INT", np.where(fm, tid, cur))
    return handback(ob, like=x)


class _Skip(Exception):
    """the twin adds no attributes (event attr_skip)"""


def _euler_matrix(rotation):
    _cad = layer("cad")
    ks = _cad.quarter_turns(rotation)
    if ks is not None:
        return np.array(_cad.quarter_turn_matrix(ks), dtype=np.float64)
    from mathutils import Euler
    return np.array(Euler(tuple(float(v) for v in rotation), "XYZ").to_matrix(), dtype=np.float64)


def _bind(fn, args, kw):
    import inspect
    try:
        b = inspect.signature(fn).bind(*args, **kw)
    except TypeError:
        return None
    b.apply_defaults()
    return b.arguments


def _real(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _vec(v, n=3):
    try:
        t = tuple(v)
    except TypeError:
        return None
    if len(t) != n or not all(_real(c) for c in t):
        return None
    return tuple(float(c) for c in t)


def twin(name, orig):
    """the edge-profile twin of construct `name` (frozen function `orig`): orig's value + attributes"""
    labeler = _LABELERS[name]

    def fn(*args, **kw):
        body = orig(*args, **kw)
        try:
            out = labeler(body, args, kw)
        except _Skip as s:
            _event(name, "attr_skip", reason=str(s)[:200])
            return body
        except Exception as exc:  # noqa: BLE001  attributes are best effort; geometry is `body` either way
            _event(name, "attr_fail", error=f"{type(exc).__name__}: {exc}"[:300])
            return body
        return body if out is None else out
    fn.__wrapped__ = orig
    fn.__doc__ = orig.__doc__
    fn.__name__ = getattr(orig, "__name__", name)
    fn.__qualname__ = getattr(orig, "__qualname__", name)
    return fn


def wrap_solid(orig):
    return twin("solid", orig)


def _mc_value(body):
    try:
        _mc = layer("mc")
        return _mc._is_island(body) or _mc._spec_of(body) is not None
    except ImportError:  # pragma: no cover
        return False


LABEL_ATTRS = (("gf_role", "INT"), ("gf_seg", "INT"), ("gf_sg", "INT"), ("gf_sga", "FLOAT"), ("gf_sgt", "FLOAT"),
               ("gf_crv", "INT"), ("gf_cax", "FLOAT_VECTOR"), ("gf_cax2", "FLOAT_VECTOR"))


def _emit(body, ob):
    """The twin's result.  A GN value: the labelled island object handed back (object_info; provenance carried).
    A fresh MeshCoder island value: its labels are written onto the island's own object (same faces, same order:
    `ob` is a world-frame copy of it) and the value itself is returned -- geometry, provenance and island identity
    untouched, so later MeshCoder islands copy the object as before."""
    try:
        _mc = layer("mc")
        island = _mc._is_island(body)
    except ImportError:  # pragma: no cover
        island = False
    if not island:
        return handback(ob, like=body)
    _mc = layer("mc")
    me = _mc._REG[id(body)][1].data
    if len(me.polygons) != len(ob.data.polygons):
        _drop_obj(ob)
        raise _Skip("MeshCoder island: face count changed")
    for name, dtype in LABEL_ATTRS:
        src = ob.data.attributes.get(name)
        if src is None or src.domain != "FACE":
            continue
        if dtype == "FLOAT_VECTOR":
            vals = np.empty(len(ob.data.polygons) * 3, dtype=np.float64)
            src.data.foreach_get("vector", vals)
        else:
            vals = np.empty(len(ob.data.polygons), dtype=np.int64 if dtype == "INT" else np.float64)
            src.data.foreach_get("value", vals)
        _write_attr(me, name, "FACE", dtype, vals)
    _drop_obj(ob)
    return body


# ---------------------------------------------------------------- solid
def _profile_points(segs):
    """Realise the profile segments once: per segment its 2-D points (in order), tag id and cyclicity."""
    geo = _pf().nodes.geo
    from . import rt_base
    tagged = []
    for i, s in enumerate(segs):
        tagged.append(geo.store_named_attribute(s, name="_gf_si", value=i + 1, domain="CURVE", data_type=_dt("INT")))
    joined = geo.join_geometry(tagged)
    ob = rt_base.item(_pf().nodes.execute.execute.to_mesh_object(geo.curve_to_mesh(joined)))
    try:
        md = MeshData(ob.data)
        si = md.point_int("_gf_si")
        sg = md.point_int(ATTR["seg"])
        out = []
        for i in range(len(segs)):
            idx = np.nonzero(si == i + 1)[0]
            pts = md.V[idx][:, :2]
            ne = int(np.count_nonzero((si[md.E[:, 0]] == i + 1) & (si[md.E[:, 1]] == i + 1)))
            tid = int(sg[idx[0]]) if (sg is not None and len(idx)) else 0
            out.append(dict(pts=pts, tag=tid, cyclic=len(idx) > 2 and ne == len(idx)))
    finally:
        _drop_obj(ob)
    return out


def _seg_dist(P, segs):
    """distance from each 2-D point to each profile segment polyline -> (best segment index, distance)"""
    best = np.full(len(P), -1, dtype=np.int64)
    bd = np.full(len(P), np.inf)
    for i, s in enumerate(segs):
        pts = s["pts"]
        if len(pts) < 2:
            continue
        A = pts[:-1]
        B = pts[1:]
        if s["cyclic"]:
            A = np.vstack([A, pts[-1:]])
            B = np.vstack([B, pts[:1]])
        AB = B - A
        L2 = np.maximum((AB * AB).sum(1), 1e-30)
        for c0 in range(0, len(P), 4096):
            Q = P[c0:c0 + 4096]
            t = np.clip(((Q[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
            D = np.linalg.norm(Q[:, None, :] - (A[None] + t[:, :, None] * AB[None]), axis=2).min(1)
            upd = D < bd[c0:c0 + 4096]
            bd[c0:c0 + 4096] = np.where(upd, D, bd[c0:c0 + 4096])
            best[c0:c0 + 4096] = np.where(upd, i, best[c0:c0 + 4096])
    return best, bd


def _profile_soft_points(segs):
    """2-D points whose swept (vertical) edge is soft: interior points of curved segments, every point of a cyclic
    one, and tangent (G1) junctions -- turn <= half the adjacent arc step + G1_TOL (spec 6.1.1 (iii))."""
    soft, hard = [], []
    ends = []
    for s in segs:
        pts = s["pts"]
        n = len(pts)
        if n < 2:
            continue
        curved = n > 2
        step = 0.0
        if curved:
            d = np.diff(pts if not s["cyclic"] else np.vstack([pts, pts[:1]]), axis=0)
            ang = np.arctan2(d[:, 1], d[:, 0])
            turns = np.abs((np.diff(ang) + math.pi) % (2 * math.pi) - math.pi)
            step = float(turns.max()) if len(turns) else 0.0
        if s["cyclic"]:
            soft.extend(pts.tolist())
            continue
        if curved:
            soft.extend(pts[1:-1].tolist())
        u0 = pts[1] - pts[0]
        u1 = pts[-2] - pts[-1]
        ends.append((pts[0], u0 / max(np.linalg.norm(u0), 1e-300), step))
        ends.append((pts[-1], u1 / max(np.linalg.norm(u1), 1e-300), step))
    for i, (p, u, st) in enumerate(ends):
        mates = [(q, w, st2) for j, (q, w, st2) in enumerate(ends) if j != i and np.linalg.norm(q - p) <= WELD]
        if len(mates) != 1:
            hard.append(p.tolist())
            continue
        q, w, st2 = mates[0]
        turn = math.acos(max(-1.0, min(1.0, float(-u @ w))))
        if turn <= 0.5 * max(st, st2) + G1_TOL:
            soft.append(p.tolist())
        else:
            hard.append(p.tolist())
    return np.array(soft, dtype=np.float64).reshape(-1, 2), np.array(hard, dtype=np.float64).reshape(-1, 2)


def _lab_solid(body, args, kw):
    _cad = layer("cad")
    a = _bind(_cad.solid, args, kw)
    if a is None:
        raise _Skip("arguments do not bind cad.solid")
    at, rot = _vec(a["at"]), _vec(a["rotation"])
    if not (_real(a["depth"]) and _real(a["base"]) and at is not None and rot is not None):
        raise _Skip("non-numeric depth / base / at / rotation")
    return _solid_attrs(body, _cad.loops(a["segments"]), float(a["depth"]), float(a["base"]), at, rot)


def _solid_attrs(body, segs, depth, base, at, rotation):
    """Island post-pass of `solid`: roles (top / bottom / side), segment tags on the side faces (gf_seg, spec 6.1.1
    (i)-(ii): the side face's sketch-plane footprint is its source profile edge), smooth groups over the swept
    edges at soft profile points ((iii): arc interiors, cyclic segments, G1 junctions)."""
    STATS["solid_tagged"] += 1
    prof = _profile_points(segs)
    ob = realize(body)
    md = MeshData(ob.data)
    R = _euler_matrix(rotation)
    L = (md.V - np.asarray(at)) @ R                      # world -> sketch frame (R orthonormal)
    z = L[:, 2]
    z0, z1 = base, base + depth
    zt = 1e-5 * max(1.0, abs(depth))
    # roles by the faces' local z extent
    fz_min = np.full(md.n_faces, np.inf)
    fz_max = np.full(md.n_faces, -np.inf)
    np.minimum.at(fz_min, md.corner_face, z[md.corner_vert])
    np.maximum.at(fz_max, md.corner_face, z[md.corner_vert])
    flat = (fz_max - fz_min) <= zt
    at_top = flat & (np.abs(fz_min - z1) <= zt)
    at_bot = flat & (np.abs(fz_min - z0) <= zt)
    role = np.where(at_top, S.ROLES["top"], np.where(at_bot, S.ROLES["bottom"], S.ROLES["side"]))
    _write_attr(ob.data, ATTR["role"], "FACE", "INT", role)
    side = ~flat
    # segment tags (gf_seg: never gf_tag, so a later body tag keeps them)
    seg = np.zeros(md.n_faces, dtype=np.int64)
    if any(s["tag"] for s in prof) and side.any():
        Lc = (md.face_center - np.asarray(at)) @ R
        best, dist = _seg_dist(Lc[side][:, :2], prof)
        tids = np.array([prof[b]["tag"] if b >= 0 else 0 for b in best], dtype=np.int64)
        seg[side] = np.where(dist <= WELD, tids, 0)
    _write_attr(ob.data, ATTR["seg"], "FACE", "INT", seg)
    # swept edges: both ends at one sketch point, one at each cap; soft at the soft profile points
    a, b = md.E[:, 0], md.E[:, 1]
    vert = (np.linalg.norm(L[a, :2] - L[b, :2], axis=1) <= WELD) & (np.abs(z[a] - z[b]) > zt)
    soft_pts, _ = _profile_soft_points(prof)
    join = np.zeros(md.n_edges, dtype=bool)
    if vert.any() and len(soft_pts):
        P = L[a[vert], :2]
        dmin = np.min(np.linalg.norm(P[:, None, :] - soft_pts[None], axis=2), axis=1) if len(P) else np.zeros(0)
        join[np.nonzero(vert)[0]] = dmin <= WELD
    label_groups(ob.data, md, join & side[np.maximum(md.ef0, 0)] & side[np.maximum(md.ef1, 0)])
    # construction metadata (sel.circular, the PLANAR RULE): caps and the sides of straight segments are known flat
    # (gf_crv = -1); sides of co-circular segments (arc / circle) are circle-swept about the extrusion axis; sides of
    # other curves (Bezier, spline: segment_kind 0) carry no fact
    kinds = np.array([segment_kind(sg["pts"]) for sg in prof] + [0], dtype=np.int64)
    cm = np.zeros(md.n_faces, dtype=bool)
    fm = flat.copy()
    if side.any():
        Lc = (md.face_center - np.asarray(at)) @ R
        best, dist = _seg_dist(Lc[side][:, :2], prof)
        k = np.where(dist <= WELD, kinds[best], 0)
        idx = np.nonzero(side)[0]
        cm[idx] = k == 1
        fm[idx] = k == -1
    write_circles(ob.data, MeshData(ob.data), cm, R[:, 2], flat=fm)
    return handback(ob, like=body)


# ---------------------------------------------------------------- primitives
def _flat_along(md, axis):
    """per face: (flat across `axis`, the face's mean height along it)"""
    h = md.V @ axis
    lo = np.full(md.n_faces, np.inf)
    hi = np.full(md.n_faces, -np.inf)
    np.minimum.at(lo, md.corner_face, h[md.corner_vert])
    np.maximum.at(hi, md.corner_face, h[md.corner_vert])
    tol = 1e-6 * max(1.0, md.diag())
    return (hi - lo) <= tol, 0.5 * (hi + lo)


def _pair(md, mask):
    two = md.edge_nfaces == 2
    return two & mask[np.maximum(md.ef0, 0)] & mask[np.maximum(md.ef1, 0)]


def _prim_args(kind, args, kw):
    _asm = layer("asm")
    kw = dict(kw)
    if kw.get("bevel") is not None:
        raise _Skip("bevel= (a MeshCoder island)")
    kw.pop("bevel", None)
    a = _bind(getattr(_asm, kind), args, kw)
    if a is None:
        raise _Skip(f"arguments do not bind asm.{kind}")
    rot = _vec(a.get("rotation", (0, 0, 0)))
    if rot is None:
        raise _Skip("non-numeric rotation")
    return a, rot


def _lab_axial(kind, sides_key):
    """cylinder / cone: side faces (not flat across the axis) form one smooth group per connected part when the
    primitive has >= SMOOTH_MIN_SIDES sides; caps are top / bottom, sides side."""
    def lab(body, args, kw):
        if _mc_value(body):
            raise _Skip("MeshCoder island value")
        a, rot = _prim_args(kind, args, kw)
        n = a.get(sides_key)
        if not _real(n):
            raise _Skip(f"non-numeric {sides_key}")
        axis = _euler_matrix(rot) @ np.array([0.0, 0.0, 1.0])
        ob = realize(body)
        md = MeshData(ob.data)
        flat, _ = _flat_along(md, axis)
        up = md.face_normal @ axis
        role = np.where(flat & (up > 0), S.ROLES["top"], np.where(flat, S.ROLES["bottom"], S.ROLES["side"]))
        _write_attr(ob.data, ATTR["role"], "FACE", "INT", role)
        join = _pair(md, ~flat) if int(n) >= SMOOTH_MIN_SIDES else np.zeros(md.n_edges, dtype=bool)
        label_groups(ob.data, md, join)
        if int(n) >= SMOOTH_MIN_SIDES and not _scale_ok(a, (0, 1)):     # elliptic: caps flat, sides no fact
            write_circles(ob.data, MeshData(ob.data), np.zeros(md.n_faces, dtype=bool), axis, flat=flat)
        elif int(n) >= SMOOTH_MIN_SIDES:                 # caps known flat, sides circle-swept
            write_circles(ob.data, MeshData(ob.data), ~flat, axis, flat=flat)
        else:                                            # a prism / pyramid: every face flat
            write_circles(ob.data, MeshData(ob.data), np.zeros(md.n_faces, dtype=bool), axis,
                          flat=np.ones(md.n_faces, dtype=bool))
        STATS["prim_tagged"] += 1
        return handback(ob, like=body)
    return lab


def _scale_ok(a, idx):
    """the primitive's `scale` is numeric and equal on the axes `idx` (local frame): circles stay circles"""
    sc = _vec(a.get("scale", (1.0, 1.0, 1.0)))
    if sc is None:
        return False
    v = [abs(float(sc[i])) for i in idx]
    return max(v) - min(v) <= 1e-9 * max(max(v), 1e-300)


def _lab_all_smooth(kind):
    """sphere / torus: every manifold edge joins (one smooth group per connected part); a sphere (uniform scale)
    also gets gf_crv = 2 (SPHERE: a plane cuts it in a circle -- sel.circular()'s sphere / plane rule)"""
    def lab(body, args, kw):
        if _mc_value(body):
            raise _Skip("MeshCoder island value")
        a, _ = _prim_args(kind, args, kw)
        ob = realize(body)
        md = MeshData(ob.data)
        label_groups(ob.data, md, md.edge_nfaces == 2)
        if kind == "sphere" and _scale_ok(a, (0, 1, 2)):
            write_spheres(ob.data, MeshData(ob.data), np.ones(md.n_faces, dtype=bool))
        STATS["prim_tagged"] += 1
        return handback(ob, like=body)
    return lab


def _lab_box(body, args, kw):
    """box: roles +X ... -Z by the faces' local normals; every face known and ungrouped"""
    if _mc_value(body):
        raise _Skip("MeshCoder island value")
    _, rot = _prim_args("box", args, kw)
    R = _euler_matrix(rot)
    ob = realize(body)
    md = MeshData(ob.data)
    nl = md.face_normal @ R                              # world -> local (R orthonormal)
    role = np.zeros(md.n_faces, dtype=np.int64)
    for i, ax in enumerate("XYZ"):
        role = np.where(nl[:, i] > 1 - 1e-6, S.ROLES["+" + ax], role)
        role = np.where(nl[:, i] < -1 + 1e-6, S.ROLES["-" + ax], role)
    _write_attr(ob.data, ATTR["role"], "FACE", "INT", role)
    label_groups(ob.data, md, np.zeros(md.n_edges, dtype=bool))
    write_circles(ob.data, MeshData(ob.data), np.zeros(md.n_faces, dtype=bool), (0.0, 0.0, 1.0),
                  flat=np.ones(md.n_faces, dtype=bool))
    STATS["prim_tagged"] += 1
    return handback(ob, like=body)


def _lab_tube(body, args, kw):
    """tube: the straight form (start, end, radius, resolution) -- side group (>= SMOOTH_MIN_SIDES), roles side / start / end"""
    _asm, _mc = layer("asm"), layer("mc")
    first = args[0] if args else kw.get("points", kw.get("start"))
    path_form = _mc._is_path(first)
    a = _bind(_mc._tube_args if path_form else _asm.tube, args, kw)
    if a is None:
        raise _Skip("arguments do not bind tube")
    res = a["resolution"]
    if not _real(res) or int(res) < SMOOTH_MIN_SIDES:
        raise _Skip("resolution < SMOOTH_MIN_SIDES or non-numeric")
    if path_form:
        if a.get("profile") is not None or a.get("radius") is None:
            raise _Skip("custom cross-section")
        pts = [_vec(p) for p in a["points"]]
        if any(p is None for p in pts):
            raise _Skip("non-numeric points")
        p0, p1 = np.array(pts[0]), np.array(pts[-1])
    else:
        s, e = _vec(a["start"]), _vec(a["end"])
        if s is None or e is None:
            raise _Skip("non-numeric start / end")
        p0, p1 = np.array(s), np.array(e)
    ob = realize(body)
    md = MeshData(ob.data)
    cap = md.loop_total == int(res)
    if int(res) == 4:
        raise _Skip("quad cross-section")
    if not path_form:
        ax = p1 - p0
        if np.linalg.norm(ax) < 1e-12:
            raise _Skip("zero-length tube")
        flat, _ = _flat_along(md, ax / np.linalg.norm(ax))
        cap = flat
    side = ~cap
    near0 = np.linalg.norm(md.face_center - p0, axis=1) <= np.linalg.norm(md.face_center - p1, axis=1)
    role = np.where(side, S.ROLES["side"], np.where(near0, S.ROLES["start"], S.ROLES["end"]))
    _write_attr(ob.data, ATTR["role"], "FACE", "INT", role)
    join = _pair(md, side)
    if path_form:
        join &= md.edge_angle <= max(SOFT_INFER_MAX, 1.25 * 2 * math.pi / int(res) + GROUP_TOL)
    label_groups(ob.data, md, join)
    if not path_form:
        write_circles(ob.data, MeshData(ob.data), side, (p1 - p0) / np.linalg.norm(p1 - p0), flat=cap)
    STATS["prim_tagged"] += 1
    return _emit(body, ob)


def _lab_revolve(kind):
    """lathe / revolve ('s surfaces of revolution about world +Z): meridian edges (rotational subdivision) always join when the sweep has >= SMOOTH_MIN_SIDES steps per turn"""
    def lab(body, args, kw):
        if _mc_value(body):
            raise _Skip("MeshCoder island value")
        _cad, _mc = layer("cad"), layer("mc")
        if kind == "revolve" and _mc._spec_of(args[0] if args else kw.get("segments", kw.get("profile"))) \
                is not None:
            raise _Skip("MeshCoder curve revolve")
        a = _bind(getattr(_cad, kind), args, kw)
        if a is None:
            raise _Skip(f"arguments do not bind cad.{kind}")
        res, ang = a["resolution"], a["angle"]
        if not (_real(res) and _real(ang)):
            raise _Skip("non-numeric resolution / angle")
        ob = realize(body)
        try:
            return _lab_revolve_ob(kind, body, a, ob, res, ang)
        except BaseException:
            _drop_obj(ob)
            raise
    return lab


def _lab_revolve_ob(kind, body, a, ob, res, ang):
    """_lab_revolve's labelling of the realised object `ob` (roles, smooth groups, gf_crv: 13d .. 18a unchanged;
    gf_seg: 19a, isolated so that a failure there costs only the segment tags)"""
    _cad = layer("cad")
    md = MeshData(ob.data)
    V = md.V
    rho = np.hypot(V[:, 0], V[:, 1])
    tol = 1e-6 * max(1.0, md.diag())
    th = np.arctan2(V[:, 1], V[:, 0])
    c = md.face_center
    tang = np.stack([-np.sin(np.arctan2(c[:, 1], c[:, 0])), np.cos(np.arctan2(c[:, 1], c[:, 0])),
                     np.zeros(len(c))], axis=1)
    full = abs(abs(float(ang)) - 360.0) < 1e-6
    cap = (~np.full(md.n_faces, full)) & (np.abs(np.einsum("ij,ij->i", md.face_normal, tang)) > 1 - 1e-6)
    side = ~cap
    a0, b0 = md.E[:, 0], md.E[:, 1]
    on_axis = (rho[a0] <= tol) | (rho[b0] <= tol)
    dth = np.abs((th[a0] - th[b0] + math.pi) % (2 * math.pi) - math.pi)
    meridian = on_axis | (dth <= 1e-6)
    ring = ~meridian & (np.abs(rho[a0] - rho[b0]) <= tol) & (np.abs(V[a0, 2] - V[b0, 2]) <= tol)
    steps = float(res) if full else float(res) * 360.0 / max(abs(float(ang)), 1e-9)
    join = _pair(md, side) & ((meridian & (steps >= SMOOTH_MIN_SIDES)) | (ring & (md.edge_angle <= SOFT_INFER_MAX)))
    role = np.where(cap, S.ROLES["cap"], S.ROLES["side"])
    _write_attr(ob.data, ATTR["role"], "FACE", "INT", role)
    label_groups(ob.data, md, join)
    # faces normal to the axis (annuli, discs) and a partial sweep's end caps are known flat; the other side
    # faces are swept about the axis (>= SMOOTH_MIN_SIDES steps per turn; coarser: no fact)
    axial = side & (np.abs(md.face_normal[:, 2]) > 1 - 1e-6)
    circ = (side & ~axial) if steps >= SMOOTH_MIN_SIDES else np.zeros(md.n_faces, dtype=bool)
    write_circles(ob.data, MeshData(ob.data), circ, np.array([0.0, 0.0, 1.0]), flat=cap | axial)
    if kind == "revolve" and _TAGS:
        R = a["radius"]
        if not _real(R):
            _event(kind, "seg_skip", reason="non-numeric radius")
        else:
            try:
                seg = revolve_seg_tags(md, _profile_points(_cad.loops(a["segments"])), float(R), side)
            except Exception as exc:  # noqa: BLE001
                seg = None
                _event(kind, "seg_fail", error=f"{type(exc).__name__}: {exc}"[:300])
            if seg is not None:
                _write_attr(ob.data, ATTR["seg"], "FACE", "INT", seg)
                STATS["seg_tagged"] += 1
    STATS["prim_tagged"] += 1
    return handback(ob, like=body)


RING_GAP = 1e-3      # rad: two vertices of a surface of revolution belong to one ring (one path point) when their
#                      polar angles differ by less than this (rings are >= 360 / 512 deg apart; float32 angle noise
#                      ~1e-6 rad at 1e-3 of the scale)


def revolve_profile_coords(md, prof, R):
    """Per vertex of .revolve's mesh: its profile point in the SWEEP frame (x, y) = (rho - Rp, -z), where Rp is the path radius of the vertex's ring."""
    V = md.V
    n = len(V)
    out = np.full((n, 2), np.nan)
    if n == 0:
        return out
    P = np.vstack([s["pts"] for s in prof if len(s["pts"])]) if prof else np.zeros((0, 2))
    if not len(P):
        return out
    scale = max(1.0, float(np.abs(V).max()), float(np.abs(P).max()))
    tol = 1e-6 * scale
    rho = np.hypot(V[:, 0], V[:, 1])
    y = -V[:, 2]
    out[:, 1] = y
    axis = rho <= tol
    out[axis, 0] = -R
    idx = np.nonzero(~axis)[0]
    if not len(idx):
        return out
    th = np.arctan2(V[idx, 1], V[idx, 0])
    order = np.argsort(th, kind="stable")
    ths = th[order]
    cut = np.nonzero(np.diff(ths) > RING_GAP)[0] + 1
    groups = np.split(order, cut)
    if len(groups) > 1 and (ths[0] + 2 * math.pi) - ths[-1] <= RING_GAP:      # the ring at +-pi wraps round
        groups[0] = np.concatenate([groups[-1], groups[0]])
        groups = groups[:-1]
    Py = P[:, 1]
    for g in groups:
        vi = idx[g]
        raw = []
        for i in vi:
            j = np.nonzero(np.abs(Py - y[i]) <= tol)[0]
            raw.append(rho[i] - P[j, 0])
        cands = [np.unique(np.round(c / tol)) for c in raw]
        allc = np.concatenate(cands) if cands else np.zeros(0)
        if not len(allc):
            continue
        vals, counts = np.unique(allc, return_counts=True)
        # a shift within one rounding unit of the best counts with it (rounding splits one value across two bins)
        best, support = None, -1
        for v in vals[counts == counts.max()]:
            s = int(sum(np.any(np.abs(c - v) <= 1) for c in cands))
            if s > support:
                best, support = v, s
        # the shift itself: the median of the supporting vertices' exact shifts (the bin only picks the value)
        near = [c[np.argmin(np.abs(c - best * tol))] for c in raw if len(c) and np.min(np.abs(c - best * tol)) <= tol]
        Rp = float(np.median(near)) if near else float(best) * tol
        out[vi, 0] = rho[vi] - Rp
    return out


def revolve_seg_tags(md, prof, R, side):
    """gf_seg per face of .revolve's mesh (spec 6.1 (1)): a side face's footprint -- the mean of its corners' profile points (revolve_profile_coords) -- lies on the profile piece it was swept from"""
    if not any(s["tag"] for s in prof):
        return None
    seg = np.zeros(md.n_faces, dtype=np.int64)
    if not side.any():
        return seg
    X = revolve_profile_coords(md, prof, R)
    cx = np.zeros(md.n_faces)
    cy = np.zeros(md.n_faces)
    cnt = np.bincount(md.corner_face, minlength=md.n_faces).astype(np.float64)
    np.add.at(cx, md.corner_face, X[md.corner_vert, 0])
    np.add.at(cy, md.corner_face, X[md.corner_vert, 1])
    F2 = np.stack([cx, cy], axis=1) / np.maximum(cnt, 1.0)[:, None]
    ok = side & np.isfinite(F2).all(1)
    if ok.any():
        best, dist = _seg_dist(F2[ok], prof)
        tids = np.array([prof[b]["tag"] if b >= 0 else 0 for b in best], dtype=np.int64)
        seg[np.nonzero(ok)[0]] = np.where(dist <= WELD, tids, 0)
    return seg


# ---------------------------------------------------------------- sweep (GN route)
SWEEP_PI = "_gf_pi"       # transient POINT attribute: the path point index (the ring a mesh vertex lies in)


def _lab_sweep(body, args, kw):
    """sweep (pf.shape.sweep's GN route: Curve to Mesh of `profile` along `curve`"""
    if _mc_value(body):
        raise _Skip("MeshCoder island value")
    _asm, _mc = layer("asm"), layer("mc")
    a = _bind(_mc._sweep_args, args, kw) or _bind(_asm.sweep, args, kw)
    if a is None:
        raise _Skip("arguments do not bind sweep")
    curve, profile = a.get("curve"), a.get("profile")
    fill = a.get("fill_caps", False)
    th, flip = a.get("thickness", 0.0), a.get("flip", False)
    if profile is None:
        raise _Skip("no profile")
    if _mc._mc_spec(_mc._spec_of(curve)) or _mc._mc_spec(_mc._spec_of(profile)) or isinstance(fill, str) \
            or (_mc._num(th) and th != 0) or flip is True or (_mc._num(flip) and flip != 0):
        raise _Skip("MeshCoder sweep route")
    if not isinstance(fill, bool):
        raise _Skip("non-boolean fill_caps")
    geo = _pf().nodes.geo
    path = geo.remove_attribute(curve, name=ATTR["seg"])
    path = geo.store_named_attribute(path, name=SWEEP_PI, value=geo.input_index(), domain="POINT",
                                     data_type=_dt("INT"))
    probe = _asm.sweep(path, profile, fill)
    from . import rt_base
    pob = rt_base.item(_pf().nodes.execute.execute.to_mesh_object(probe))
    try:
        pm = MeshData(pob.data)
        pi = pm.point_int(SWEEP_PI)
        sg = pm.point_int(ATTR["seg"])
        PV = pm.V.copy()
        pfaces = pm.n_faces
        pcv, pcf = pm.corner_vert.copy(), pm.corner_face.copy()
    finally:
        _drop_obj(pob)
    if pi is None:
        raise _Skip("probe lost the path index")
    ob = realize(body)
    try:
        md = MeshData(ob.data)
        if md.n_faces != pfaces or md.n_verts != len(PV) or not np.array_equal(md.corner_vert, pcv) \
                or float(np.abs(md.V - PV).max(initial=0.0)) > 0.0:
            raise _Skip("probe geometry differs from the sweep")
        roles, seg = sweep_labels(md, pi, sg)
        _write_attr(ob.data, ATTR["role"], "FACE", "INT", roles)
        if seg is not None:
            _write_attr(ob.data, ATTR["seg"], "FACE", "INT", seg)
            STATS["seg_tagged"] += 1
    except BaseException:
        _drop_obj(ob)
        raise
    STATS["prim_tagged"] += 1
    return handback(ob, like=body)


def sweep_labels(md, pi, sg):
    """roles and gf_seg per face of a GN sweep mesh `md` from the probe's per-vertex path point index `pi` and profile
    tag `sg` (None: no tagged profile) -> (role array, seg array or None).  Mesh pieces (connected components) are
    the (path spline, profile spline) sweeps: start / end per piece (19b); a piece with a face whose corners
    mix two tags (a welded multi-piece spline) gets no gf_seg (19b)."""
    nf = md.n_faces
    first_corner = md.loop_start
    comp = _components(md.n_verts, md.E[:, 0], md.E[:, 1])
    fcomp = comp[md.corner_vert[first_corner]] if nf else np.zeros(0, dtype=np.int64)
    big = np.iinfo(np.int64).max
    lo = np.full(nf, big)
    hi = np.full(nf, -big)
    np.minimum.at(lo, md.corner_face, pi[md.corner_vert])
    np.maximum.at(hi, md.corner_face, pi[md.corner_vert])
    cap = lo == hi
    c_first = np.full(md.n_verts, big)
    c_last = np.full(md.n_verts, -big)
    np.minimum.at(c_first, comp, pi)
    np.maximum.at(c_last, comp, pi)
    role = np.where(~cap, S.ROLES["side"], np.where(lo == c_first[fcomp], S.ROLES["start"],
                                                    np.where(hi == c_last[fcomp], S.ROLES["end"], S.ROLES["side"])))
    if sg is None or not sg.any():
        return role.astype(np.int64), None
    smin = np.full(nf, big)
    smax = np.full(nf, -big)
    np.minimum.at(smin, md.corner_face, sg[md.corner_vert])
    np.maximum.at(smax, md.corner_face, sg[md.corner_vert])
    mixed = ~cap & (smin != smax)
    bad = np.zeros(nf, dtype=bool)
    if mixed.any():
        # a welded multi-piece spline (Curve to Mesh -> Merge by Distance -> Mesh to Curve) keeps one value per
        # POINT: a face next to a junction mixes two pieces.  The piece identity is gone before the sweep, so no
        # face of such a spline's sweep is labelled (refuse rather than guess; sweep@v1 takes the pieces themselves)
        bad = np.isin(fcomp, np.unique(fcomp[mixed]))
        _event("sweep", "seg_welded", faces=int(mixed.sum()), cleared=int(bad.sum()))
    seg = np.where(~cap & (smin == smax) & ~bad, smin, 0)
    return role.astype(np.int64), seg.astype(np.int64)


_LABELERS = {
    "solid": _lab_solid,
    "box": _lab_box,
    "cylinder": _lab_axial("cylinder", "vertices"),
    "cone": _lab_axial("cone", "vertices"),
    "sphere": _lab_all_smooth("sphere"),
    "torus": _lab_all_smooth("torus"),
    "tube": _lab_tube,
    "lathe": _lab_revolve("lathe"),
    "revolve": _lab_revolve("revolve"),
    "sweep": _lab_sweep,
}
TWINNED = tuple(_LABELERS)


# ---------------------------------------------------------------- booleans
def _boolean_seam(node):
    """Mesh output of a GN Mesh Boolean node with its Intersecting Edges stored as gf_seam.  gf_seam = THIS
    boolean's Intersecting Edges, overwritten on every edge (not or-ed): EXACT carries an earlier boolean's value
    onto a later one's new edges (nested parts).  Earlier seams stay selectable through face tags
    (sel.between / sel.seam(a, b)).  Softness needs no reset here: it lives on faces (gf_sg), which EXACT copies
    exactly."""
    geo = _pf().nodes.geo
    mesh = node._output_socket("mesh")
    ie = node._output_socket("intersecting_edges")
    return geo.store_named_attribute(mesh, name=ATTR["seam"], value=ie, domain="EDGE", data_type=_dt("BOOLEAN"))


def _bool_node(op, inputs, solver):
    from ._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshBoolean",
        inputs=dict(inputs, **{"Self Intersection": False, "Hole Tolerant": False}),
        attrs={"operation": op, "solver": solver})


def wrap_union(orig, op="UNION"):
    """.union / intersect (EXACT) rebuilt with the same node + gf_seam."""
    def fn(bodies, solver="EXACT"):
        bodies = list(bodies)
        if len(bodies) == 1 or solver != "EXACT":
            return orig(bodies, solver=solver)
        return _boolean_seam(_bool_node(op, {"Mesh 2": bodies}, solver))
    fn.__wrapped__ = orig
    fn.__doc__ = orig.__doc__
    return fn


def wrap_cut(orig):
    """pf.shape.cut ('s dispatcher -> .cut for EXACT) rebuilt with the same node + gf_seam."""
    _cad = layer("cad")

    def cut(*args, **kw):
        a = _bind(_cad.cut, args, kw)
        if a is None or a["solver"] != "EXACT":
            return orig(*args, **kw)
        tools = list(a["tools"]) if isinstance(a["tools"], (list, tuple)) else [a["tools"]]
        if not tools:
            return orig(*args, **kw)
        b = tools[0] if len(tools) == 1 else tools
        return _boolean_seam(_bool_node("DIFFERENCE", {"Mesh 1": a["body"], "Mesh 2": b}, "EXACT"))
    cut.__wrapped__ = orig
    cut.__doc__ = orig.__doc__
    return cut
