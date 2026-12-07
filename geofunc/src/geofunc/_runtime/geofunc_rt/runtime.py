"""The GeoFunc runtime front-end (spec sections 3, 4, 8, 9).

Every value a program holds is the pf payload (values.py: the delegate state keeps every pf consumer bit-identical);
its typed view is `value_of(x)`.

    lowering rule (spec 3 / 5): thicken@v0 replays when its input is a FRESH sweep value
    (the direct result of gf.sweep whose path and profile carry pf Specs -- MeshCoder curves or circles --, not yet
    passed through another gf word) AND offset / even / rim are at their registry defaults, written or not (spec G5:
    the choice depends on values only, so printing or dropping a default never changes the geometry); anything else
    (incl. gf.place(sweep, at=(0, 0, 0)) or offset=0.5) is the Solidify island.  gf.thicken(gf.sweep(p, q), t) is
    therefore MeshCoder's sweep(p, q, thickness=t), and a Solidify of a sweep (pf shell(sweep(...))) keeps the
    bridge spelling gf.v0.shell.  The record names the lowering that ran: thicken@v0[replay]
    (values.OpRecord.lowering)
    Dual words off their plain form: a gf.rect that is rounded / off-centre / placed in 2-D is a CAD
    piece list (four lines [+ four arcs]) and is never a sweep profile in v0; a gf.arc without its MC dual (near-full
    turn, symbolic arguments, scaled) is a GN curve, not a profile of a MeshCoder-only path.  gf.sweep / gf.loft raise
    a TypeError naming this instead of procfunc's late "While constructing nodegroup ..." ValueError (the delegate
    failed on every such input; no working input changes).

Error semantics follow the delegate (v0); events (dual / replay / opaque inputs / record failures) are counted per
program in `STATE.recorder.events`.

The `gf` namespace object (GfNamespace, its gf.gn facade and gf.sel) refuses attribute assignment / deletion once
built, and `reset()` re-binds its word table from the build snapshot before every program (a program that
rebinds `gf.<word>` must not break later programs in the same worker -- history independence).  gf.x / gf.ops /
gf.v0 are the frozen pf modules themselves (v0 shares that weakness; frozen files).

Module level: stdlib + numpy + the runtime's gf / pf modules (which import procfunc lazily or at module level -- all
available in Blender's bundled Python).  Runs ONLY inside the gf executor (geofunc_rt/gf_exec.py); never imported by
the frozen pf runtime.
"""
from __future__ import annotations

import ast
import math
import numbers
import re
import sys
import types as _types

from . import registry as R
from . import values as V
from . import _names

VERSION = "gf_rt-2026-10-26d"

# the profile table and the default live in the registry (single source: registry.PROFILES /
# DEFAULT_PROFILE); this module keeps its own mutable working copy (a plain dict of dicts, as before) so that
# _restore_profile() below repairs it without touching the registry's table
PROFILES = {k: dict(v) for k, v in R.PROFILES.items()}
DEFAULT_PROFILE = R.DEFAULT_PROFILE
# the profiles as built at import, read-only: reset() re-derives the per-program profile from here (a
# program that reaches STATE / PROFILES through a word's __globals__ must not change the next program's op versions)
_FROZEN_PROFILES = _types.MappingProxyType({k: _types.MappingProxyType(dict(v)) for k, v in PROFILES.items()})

EDGE_WORDS = ("fillet", "chamfer", "tag")
# words whose v0 the front-end implements itself (dual values / replay); every other E word delegates through
# geofunc_rt/gf_ns.py (wrapped words) or calls the pf.shape object (pf_alias same) at call time
_OWN_V0 = ("rect", "arc", "place", "sweep", "loft", "thicken", "round_corners")


class _State:
    def __init__(self):
        self.profile_name = DEFAULT_PROFILE
        self.profile = dict(PROFILES[DEFAULT_PROFILE])
        self.recorder = V.Recorder()
        # side tables keyed by id(value) with a strong reference and the payload fingerprint at entry
        # (values.payload_fp: an entry is ignored once its list payload was changed in place)
        self.dual = {}           # id(value) -> (value, MC Spec, recipe, fp)   dual values (gf.rect / gf.arc / placed)
        self.sweeps = {}         # id(value) -> (value, path, profile, caps, fp)   fresh MC sweeps (thicken replay)
        self.cad = {}            # id(value) -> (value, word, placed, fp)   every gf.rect / gf.arc value (+ gf.place)
        self.lowering = None     # set by an implementation that chose a provenance lowering (thicken replay)
        self.edge_program = False
        self.edge_reasons = []   # why this program runs the edge twins (gf_exec.begin_program)
        self.namespace = None
        self.snapshot = None     # the namespace's word table at build time (re-bound per program)
        self.gn_target = None
        self.built_profile = DEFAULT_PROFILE   # the profile build_namespace was given (reset() restores it)
        self.impls = None        # word -> {version: implementation} of the built namespace (mirror's lowering)


STATE = _State()
_U = None                        # filled from gf_ns (its `_Unset` sentinel) at first build


# ================================================================================================ helpers
def _ns():
    from . import gf_ns
    return gf_ns


def _shape():
    """the pf-layer dispatch table (the geofunc table, geofunc_rt/gf_ns._layer)"""
    return _ns()._layer("shape")


def _mc():
    """the MeshCoder layer (geofunc_rt/mc.py)"""
    return _ns()._layer("mc")


def _given(**kw):
    return {k: v for k, v in kw.items() if v is not _U}


def _num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def version_of(word):
    """the op version the active profile runs for `word` (registry.resolve_version: the profile's entry, else its
    default when the word has that version, else the word's birth version -- a new word is native from birth)"""
    return R.resolve_version(STATE.profile, word)


def value_of(x):
    """the typed view of a gf value (values.Value) or None (not made by a gf word in this program)"""
    return STATE.recorder.value_of(x)


def _fp(v):
    try:
        return V.payload_fp(v)
    except Exception:  # noqa: BLE001
        return ("O", object())                            # never equal again


def _entry(table, x):
    """the side-table entry of the value x: same object, payload unchanged since it entered, else None"""
    e = table.get(id(x))
    if e is None or e[0] is not x:
        return None
    try:
        same = V.payload_same(x, e[-1])
    except Exception:  # noqa: BLE001
        same = False
    if not same:
        STATE.recorder.event("side_table", "payload_mutated", None)
        return None
    return e


def _set_dual(v, spec, recipe=None):
    return v  # no dual value under gf-1; the identity


def _mc_curve(x):
    """the MeshCoder curve a value is to a MC island: its pf Spec (MC constructors, circle) or its dual Spec"""
    s = _mc()._spec_of(x)
    return s if s is not None else None


def _set_cad(v, word, placed=False):
    if v is not None and not isinstance(v, (bool, numbers.Number, str)):
        STATE.cad[id(v)] = (v, word, placed, _fp(v))
    return v


def cad_word(x):
    """'rect' / 'arc' for a value made by gf.rect / gf.arc (or a gf.place of one), else None"""
    e = _entry(STATE.cad, x)
    return e[1] if e is not None else None


def _cad_placed(x):
    """'2d' / '3d' for a gf.place result of a gf.rect / gf.arc value (by the length of its `at`), else False"""
    e = _entry(STATE.cad, x)
    return e[2] if e is not None else False


CHECK_OFF_DUAL = True            # the off-dual TypeError (False only for a test's control run)


def _non_dual_path(x):
    """the off-dual check for PATHS: a gf.rect value NOT in its dual form -- rounded / off-centre / scaled / placed
    with a non-zero 2-D at= (a CAD piece list, or its joined curve after gf.place) -- as a sweep PATH: the delegate
    fails on it at evaluation (procfunc's late "While constructing nodegroup" ValueError; a test's control run takes the
    delegate route).  A CAD arc (one GN curve) stays a working GN path.  None if fine."""
    if not CHECK_OFF_DUAL:
        return None
    if cad_word(x) == "rect":
        return ("gf.sweep: a gf.rect that is not in its plain dual form (rounded, off-centre, scaled or placed with a "
                "non-zero 2-D at=: a CAD piece list) is not a sweep path in v0; only the plain gf.rect(w, h) -- "
                "placed with a 3-D at= / rotation=, any number of times -- is a (MeshCoder) path")
    return None


def _non_dual_profile(x, path_mc_only):
    """a gf.rect / gf.arc value NOT in its dual form that cannot be the profile of this sweep in v0 -- a CAD rectangle off its plain form (rounded / off-centre / turned off-centre / scaled / placed in 2-D: a list of four lines [+ four arcs], or their joined curve after gf.place) on any path (the curve_to_mesh fails on it at evaluation, 's sweep refuses it), a CAD arc placed with a 2-D at= (its transformed curve fails the same way), or a CAD arc (one GN curve) on a MeshCoder-only path ('s sweep takes only pf.shape curves"""
    if not CHECK_OFF_DUAL:
        return None
    w = cad_word(x)
    if w is None:
        return None
    if w == "rect":
        return ("gf.sweep: a gf.rect that is not in its plain dual form (rounded, off-centre, scaled or placed in 2-D: "
                "a CAD piece list) is not a sweep profile in v0; only the plain gf.rect(w, h[, angle=]) -- placed "
                "with a 3-D at= / rotation= -- is a (MeshCoder) profile")
    if _cad_placed(x) == "2d":
        return (f"gf.sweep: a gf.{w} placed with a 2-D at= is not a sweep profile in v0; place the profile with a 3-D "
                "at= / rotation=")
    if path_mc_only:
        return (f"gf.sweep: a gf.{w} that is not in its plain dual form (numeric, not a near-full turn, not scaled) "
                "is a GN curve, not a profile of a MeshCoder path in v0")
    return None


# ================================================================================================ dual: rect
def rect_v0(w, h, *, at=None, radius=0, angle=None):
    """gf.rect v0: the CAD rectangle (.rounded_rect: four lines + four quarter arcs, centred on `at`) and, when it is the plain centred rectangle (radius 0, at default), the MeshCoder Spec("rect") its MC consumers realise (create_rectangle, res 24): the pf text `pf.shape.rect(w, h, angle=a)`."""
    a = 0.0 if angle is _U else angle
    g = _ns().rect(w, h, at=at, radius=radius, angle=angle)
    plain_at = at is _U or (isinstance(at, (tuple, list)) and all(_num(c) and c == 0 for c in at))
    if plain_at and _num(radius) and radius == 0:
        _set_dual(g, _mc().Spec("rect", width=w, length=h, angle=a, center=True, closed=True, at=None,
                                rotation=None))
    return _set_cad(g, "rect")


# ================================================================================================ dual: arc
def arc_v0(r, start, sweep, *, at=None):
    """gf.arc v0: the CAD centre-form arc (.arc: GN Curve Arc, RADIUS mode) and, for a numeric arc, the MeshCoder Spec("arc3") through three points of it that MeshCoder's own three-point algorithm turns into exactly this arc (geofunc_rt/mc_arc.py): a MC consumer (sweep path / profile) realises the Bezier arc pf.shape.arc([p1, p2, p3]) made."""
    from . import mc_arc
    g = _ns().arc(r, start, sweep, at=at)
    if all(_num(v) for v in (r, start, sweep)) and (at is _U or all(_num(c) for c in at)) and r > 0 \
            and 1e-9 < abs(sweep) < 2 * math.pi - 1e-9:
        c = (0.0, 0.0) if at is _U else tuple(at)
        pts = mc_arc.points_for(r, start, sweep, c)
        if pts is not None:
            _set_dual(g, _mc().Spec("arc3", points=pts, radius=(1.0, 1.0), closed=False, center=False),
                      ("arc", float(r), float(start), float(sweep), c, ()))     # + placements (gf.place, in order)
        else:
            STATE.recorder.event("arc", "no_mc_points", (r, start, sweep))
    return _set_cad(g, "arc")


def _rect_open_corners(w, h, at, angle):
    """MeshCoder's rectangle corners in ITS order (add_curve_simple.SimpleRectangle, centred: (-w/2, h/2), (w/2, h/2),
    (w/2, -h/2), (-w/2, -h/2)), turned by `angle` about the centre, then moved to `at`"""
    a = 0.0 if angle is _U else float(angle)
    cx, cy = (tuple(at) + (0.0, 0.0))[:2] if at is not _U else (0.0, 0.0)
    ca, sa = math.cos(a), math.sin(a)
    hw, hd = w / 2.0, h / 2.0
    return [(cx + ca * x - sa * y, cy + sa * x + ca * y) for x, y in ((-hw, hd), (hw, hd), (hw, -hd), (-hw, -hd))]


def rect_word(w, h, *, at=None, radius=0, angle=None, closed=None):
    """gf.rect under an profile: rect_v0, plus closed=False ( feature, ) = MeshCoder's OPEN rectangle path (.create_rectangle(closed=False): the curve.simple Rectangle with use_cyclic_u off -- its four corners in its own order, three straight segments)."""
    if closed is _U or closed is None or closed is True:
        return rect_v0(w, h, at=at, radius=radius, angle=angle)
    if closed is not False:
        raise TypeError(f"gf.rect(closed={closed!r}): True (the rectangle) or False (MeshCoder's open rectangle path)")
    if not (_num(radius) and radius == 0):
        raise TypeError("gf.rect(closed=False): the open rectangle path has square corners (radius 0)")
    if not (_num(w) and _num(h)):
        raise TypeError("gf.rect(closed=False): w and h are numbers")
    c = _rect_open_corners(float(w), float(h), at, angle)
    g = [_shape().line(c[i], c[i + 1]) for i in range(3)]
    plain_at = at is _U or (isinstance(at, (tuple, list)) and all(_num(v) and v == 0 for v in at))
    if plain_at:
        a = 0.0 if angle is _U else angle
        _set_dual(g, _mc().Spec("rect", width=w, length=h, angle=a, center=True, closed=False, at=None,
                                rotation=None))
    STATE.lowering = "open"
    return _set_cad(g, "rect")


def arc_word(r, start, sweep, *, at=None, closed=None):
    """gf.arc under an profile: arc_v0, plus closed=True ( feature, ) = MeshCoder's CLOSED three-point arc (.create_arc_by_3Dpoints(closed=True): the drawn Bezier arc with use_cyclic_u on -- its closing segment runs from the last knot to the first with both inner handles at the profile origin, a straight chord when an end point is the origin)."""
    if closed is _U or closed is None or closed is False:
        return arc_v0(r, start, sweep, at=at)
    if closed is not True:
        raise TypeError(f"gf.arc(closed={closed!r}): False (the arc) or True (MeshCoder's closed three-point arc)")
    from . import mc_arc
    if not all(_num(v) for v in (r, start, sweep)) or (at is not _U and not (
            isinstance(at, (tuple, list)) and len(at) == 2 and all(_num(c) for c in at))):
        raise TypeError("gf.arc(closed=True): numeric r, start, sweep and a 2-D at= (the MeshCoder profile arc)")
    if not (r > 0 and 1e-9 < abs(sweep) < 2 * math.pi - 1e-9):
        raise ValueError("gf.arc(closed=True): r > 0 and 0 < |sweep| < 2 pi")
    c = (0.0, 0.0) if at is _U else (float(at[0]), float(at[1]))
    pts = mc_arc.points_for(float(r), float(start), float(sweep), c)
    if pts is None:
        raise TypeError("gf.arc(closed=True): no three points draw this arc in MeshCoder's algorithm (mc_arc)")
    STATE.lowering = "mc_closed"
    raise TypeError("gf.arc(closed=True): a MeshCoder-only value at gf4; write the explicit gf.bezier "
                    "(the gf4 spelling)")


# ================================================================================================ dual: place / sweep
def place_v0(x, *, at=None, rotation=None, scale=None, matrix=None):
    """gf.place v0 (.transform: scale, rotate XYZ, translate)."""
    w = cad_word(x)
    if matrix is None:
        matrix = _U
    out = _place_v0(x, at=at, rotation=rotation, scale=scale, matrix=matrix)
    if w is None:
        return out
    return _set_cad(out, w, placed="2d" if isinstance(at, (tuple, list)) and len(at) == 2 else "3d")


def _place_v0(x, *, at, rotation, scale, matrix):
    """gf.place of a dual value (re-placement is exact and idempotent): a placement that moves nothing (_identity_place: nothing written, zeros -- also a 2-D zero `at` --, unit scale) -> the same dual value (place(place(r)) == place(r) == r) a 3-D placement (3-D or unwritten `at`, any rotation, unit scale, no matrix) rect: the Spec's own placement composed with this one (mc_arc.compose_placements: R2 (R1 p + a1) + a2"""
    s = None
    if matrix is _U and isinstance(x, list):
        STATE.lowering = "pieces"
        return _place_pieces(x, at, rotation, scale)
    return _ns().place(x, at=at, rotation=rotation, scale=scale, matrix=matrix)


def decompose_place(matrix, tol=None):
    """spec 5.5's decomposition rule for a literal placement matrix ("""
    tol = R.DECOMPOSE_TOL if tol is None else float(tol)
    try:
        M = [[float(matrix[i][j]) for j in range(4)] for i in range(4)]
    except (TypeError, IndexError, ValueError):
        return None
    if not all(math.isfinite(v) for row in M for v in row):
        return None
    if any(abs(M[3][j] - (1.0 if j == 3 else 0.0)) > tol for j in range(4)):
        return None
    L = [row[:3] for row in M[:3]]
    big = max(1.0, max(abs(v) for row in L for v in row))      # the linear part's own scale (not the translation's)
    cols = [[L[i][j] for i in range(3)] for j in range(3)]
    s = [math.sqrt(sum(c * c for c in col)) for col in cols]
    if min(s) <= tol * big:
        return None
    det = (L[0][0] * (L[1][1] * L[2][2] - L[1][2] * L[2][1]) - L[0][1] * (L[1][0] * L[2][2] - L[1][2] * L[2][0])
           + L[0][2] * (L[1][0] * L[2][1] - L[1][1] * L[2][0]))
    Q = [[L[i][j] / s[j] for j in range(3)] for i in range(3)]        # unit columns, positive scales
    P = _signed_permutation(Q, tol)
    diag = [P[k][k] for k in range(3)] if P is not None else [Q[k][k] for k in range(3)]
    k = None
    if det < 0:                                                  # exactly one mirror: the axis whose flip leaves the
        k = min(range(3), key=lambda a: (diag[a], a))            # largest trace (trace - 2 Q[k][k]); ties: earlier
        s[k] = -s[k]
    if P is not None:
        Rm = [[float(P[i][j] * (-1 if j == k else 1)) + 0.0 for j in range(3)] for i in range(3)]
    else:
        Rm = [[L[i][j] / s[j] + 0.0 for j in range(3)] for i in range(3)]
    ry = math.asin(max(-1.0, min(1.0, -Rm[2][0])))
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(Rm[2][1], Rm[2][2])
        rz = math.atan2(Rm[1][0], Rm[0][0])
    else:                                                    # gimbal lock: the X and Z turns share one axis
        rx = math.atan2(-Rm[1][2], Rm[1][1])
        rz = 0.0
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    R2 = [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
          [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
          [-sy, cy * sx, cy * cx]]
    if max(abs(R2[i][j] * s[j] - L[i][j]) for i in range(3) for j in range(3)) > tol * big:
        return None                                          # shear (or not a rotation): no at / rotation / scale form
    return (tuple(M[i][3] + 0.0 for i in range(3)), (rx + 0.0, ry + 0.0, rz + 0.0), tuple(v + 0.0 for v in s))


def _signed_permutation(Q, tol):
    """Q (3 x 3, unit columns) as an exact signed permutation matrix (entries 0 / +-1), or None"""
    P = [[0, 0, 0] for _ in range(3)]
    for j in range(3):
        big = [i for i in range(3) if abs(abs(Q[i][j]) - 1.0) <= tol]
        if len(big) != 1 or any(abs(Q[i][j]) > tol for i in range(3) if i != big[0]):
            return None
        P[big[0]][j] = 1 if Q[big[0]][j] > 0 else -1
    if sorted(i for j in range(3) for i in range(3) if P[i][j]) != [0, 1, 2]:
        return None
    return P


def _place_pieces(x, at, rotation, scale):
    """an piece list placed piece by piece (nested lists recursively"""
    return [_place_pieces(p, at, rotation, scale) if isinstance(p, list)
            else _ns().place(p, at=at, rotation=rotation, scale=scale) for p in x]


def sweep_v0(path, profile, *, caps=None, frame=None, tilt=None, radius=None):
    """gf.sweep v0: pf.shape.sweep ( curve_to_mesh, or MeshCoder's bevel-object sweep for MC curves)."""
    ns = _ns()
    ns._no("sweep", frame=frame, tilt=tilt)
    if radius is not _U and radius is not None:              # radius=None written = unset (G5)
        # the GN route with Set Curve Radius + Curve to Mesh Scale <- Radius (gf_ns.sweep; FEATURE_LOWERINGS):
        # never the MeshCoder island, never a fresh MC sweep for thicken's replay
        return ns.sweep(path, profile, caps=caps, frame=frame, tilt=tilt, radius=radius)
    cs, ps = None, None
    kw = _given(fill_caps=caps)
    msg = _non_dual_path(path) or _non_dual_profile(profile, _mc()._mc_spec(_mc_curve(path)))
    if msg is not None:
        raise TypeError(msg)
    if cs is None and ps is None:
        out = ns.sweep(path, profile, caps=caps)
        p_path, p_prof = path, profile
    else:
        p_path = cs if cs is not None else path
        p_prof = ps if ps is not None else profile
        if _mc()._spec_of(p_path) is None:
            p_path, p_prof = path, profile                     # GN-only path: the CAD meaning
            out = ns.sweep(path, profile, caps=caps)
        else:
            STATE.recorder.event("sweep", "dual", (cs.kind if cs is not None else None,
                                                   ps.kind if ps is not None else None))
            out = ns.sweep(p_path, p_prof, caps=caps)
    if _mc()._spec_of(p_path) is not None and _mc()._spec_of(p_prof) is not None:
        STATE.sweeps[id(out)] = (out, p_path, p_prof, kw, _fp(out))
    return out


def loft_v0(sections, **kw):
    """gf.loft v0 (gf_ns.loft)"""
    if isinstance(sections, (list, tuple)) and CHECK_OFF_DUAL:
        for s_ in sections:
            w = cad_word(s_)
            if w is not None:
                raise TypeError(f"gf.loft: a gf.{w} that is not in its plain dual form (a rounded / off-centre / 2-D "
                                "placed rect, an arc without MeshCoder points) is not a loft section in v0")
    if isinstance(sections, (list, tuple)) and any(None is not None for s in sections):
        sections = [s for s in sections]
        STATE.recorder.event("loft", "dual", None)
    return _ns().loft(sections, **kw)


def round_corners_v0(curve, r, *, segments=None, mode="radius"):
    """gf.round_corners v0 (mode='offset': the MC curve bevel, .bevel on a Spec)"""
    s = None
    return _ns().round_corners(curve, r, segments=segments, mode=mode)


_THICKEN_DEFAULTS = {"offset": -1, "even": False, "rim": True}     # fallback; the registry signature wins


def _defaults(word, fallback):
    w = R.WORDS.get(word)
    out = dict(fallback)
    for p in getattr(w, "params", ()) or ():
        if p.name in out and getattr(p, "has_default", False) and isinstance(p.default, (bool, numbers.Number)):
            out[p.name] = p.default
    return out


def _at_default(v, d):
    """`v` not written, or written with the value of the registry default `d` (G5: writing a default never changes the
    meaning).  Numbers compare by value (-1 == -1.0; False == 0 for a flag)."""
    if v is _U:
        return True
    try:
        return isinstance(v, numbers.Number) and bool(v == d)
    except Exception:  # noqa: BLE001
        return False


def thicken_v0(x, t, *, offset=None, even=None, rim=None):
    """gf.thicken v0."""
    ns = _ns()
    d = _defaults("thicken", _THICKEN_DEFAULTS)
    e = _entry(STATE.sweeps, x)
    if e is not None and _at_default(offset, d["offset"]) and _at_default(even, d["even"]) \
            and _at_default(rim, d["rim"]):
        _out, path, prof, kw = e[:4]
        STATE.recorder.event("thicken", "replay_mc_sweep", None)
        if offset is not _U or even is not _U or rim is not _U:
            STATE.recorder.event("thicken", "replay_default_written", None)
        STATE.lowering = "replay"                    # the record reads thicken@v0[replay]
        return _shape().sweep(path, prof, thickness=t, **kw)
    return ns.thicken(x, t, offset=offset, even=_U if _at_default(even, d["even"]) else even,
                      rim=_U if _at_default(rim, d["rim"]) else rim)


# ================================================================================================ merged modifier words
def _island_props(m, params):
    """set the modifier properties of a call (a property Blender lacks or refuses raises; before, it was skipped
    with the event modify:prop_skipped)"""
    from . import edge_ops
    keep = []
    for k, v in params.items():
        vv = v
        if v is not None and not isinstance(v, (bool, numbers.Number, str, tuple, list)):
            vv = edge_ops.realize(v)            # a value operand (BOOLEAN object=, ...): its object
            keep.append(vv)
        try:
            setattr(m, k, vv)
        except Exception as e:  # noqa: BLE001
            for o in keep:
                edge_ops._drop_obj(o)
            raise TypeError(f"gf.modify: the {m.type} modifier refused {k} = {v!r} ({type(e).__name__}: {e})"[:500]) \
                from None
    return keep


def modify_word(x, TYPE, **params):
    """gf.modify: TYPE one of registry.MODIFY_TYPES and every keyword one of its table's -- an unknown TYPE
    refuses (refuse:modify(type)), an unknown keyword raises TypeError -- then modify_v0; the properties the call does
    not write are pinned to Blender 5.0.1's defaults (registry MODIFIER_PINNED)"""
    key = str(TYPE).upper() if isinstance(TYPE, str) else None
    if key not in R.MODIFY_TYPES:
        from .words.modifier import Refused
        raise Refused("modify", "type", f"TYPE {TYPE!r}: one of {sorted(R.MODIFY_TYPES)}")
    bad = sorted(set(params) - set(R.MODIFY_TYPES[key]))
    if bad:
        raise TypeError(f"gf.modify(x, {TYPE!r}, {bad[0]}=): not a keyword of {key} "
                        f"(the keywords: {', '.join(R.MODIFY_TYPES[key])})")
    for t, k in R.MODIFY_NONE_ONLY:
        if t == key and params.get(k) is not None:
            raise TypeError(f"gf.modify(x, {TYPE!r}, {k}=): None only")
    return modify_v0(x, TYPE, **params)


def modify_v0(x, TYPE, **params):
    """gf.modify v0 (L2b): one Blender modifier of type TYPE with `params`, added to a copy of x (world frame, identity matrix: edge_ops.realize) and applied -- what gf.x.modifier(o, TYPE, **params) / gf.ops.modifier.* did to the object's local data, which the OBJ lift hands over in local coordinates (spec 11.3 / 11.4)"""
    import bpy
    from . import edge_ops
    sp = _mc()._spec_of(x)
    if sp is not None:
        if str(TYPE).upper() != "CORRECTIVE_SMOOTH":
            raise TypeError("gf.modify on a curve value: only 'CORRECTIVE_SMOOTH' (factor=, iterations=, scale=)")
        bad = sorted(set(params) - {"factor", "iterations", "scale"})
        if bad:
            raise TypeError(f"gf.modify(<curve>, 'CORRECTIVE_SMOOTH', {bad[0]}=): factor= / iterations= / scale=")
        # one meaning per value -- iterations a positive int (a COUNT), factor / scale numbers
        it = params.get("iterations", 5)
        if not (isinstance(it, numbers.Integral) and not isinstance(it, bool) and it > 0):
            raise TypeError(f"gf.modify(<curve>, 'CORRECTIVE_SMOOTH', iterations={it!r}): a positive int (a count)")
        for kk in ("factor", "scale"):
            if kk in params and not _is_num(params[kk]):
                raise TypeError(f"gf.modify(<curve>, 'CORRECTIVE_SMOOTH', {kk}={params[kk]!r}): a finite number")
        return sp.with_op(("csmooth", float(params.get("factor", 0.5)), int(it),
                           float(params.get("scale", 1.0))))
    ob = edge_ops.realize(x)
    m = ob.modifiers.new(str(TYPE).lower(), str(TYPE))
    if m is None:
        edge_ops._drop_obj(ob)
        raise ValueError(f"gf.modify: Blender has no {TYPE} modifier for a mesh")
    from . import modpin
    modpin.pin(m)                                  # Blender 5.0.1's defaults first, then the call's values
    keep = _island_props(m, params)
    disabled = False
    try:
        with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
            bpy.ops.object.modifier_apply(modifier=m.name)
    except RuntimeError as e:
        if "disabled" not in str(e):
            raise
        ob.modifiers.remove(m)
        STATE.recorder.event("modify", "disabled", str(TYPE))
        disabled = True
    for o in keep:
        edge_ops._drop_obj(o)
    return edge_ops.handback(ob, like=None if True and not disabled else x)


def smooth_v0(x, *, factor=0.5, iterations=1):
    """gf.smooth v0 = the SMOOTH modifier island (what the lift replaces)"""
    return modify_v0(x, "SMOOTH", factor=factor, iterations=iterations)


def remesh_v0(x, voxel, *, mode="voxel", adaptivity=0):
    """gf.remesh v0 = the REMESH modifier island, VOXEL mode"""
    if str(mode).lower() != "voxel":
        raise NotImplementedError(f"gf.remesh(mode={mode!r}): only 'voxel' in v0")
    return modify_v0(x, "REMESH", mode="VOXEL", voxel_size=voxel, adaptivity=adaptivity)


def remesh_operator(x, voxel, adaptivity=0):
    """(gf-1 only"""
    import bpy
    from . import edge_ops
    ob = edge_ops.realize(x)
    me = ob.data
    me.remesh_voxel_size = float(voxel)
    me.remesh_voxel_adaptivity = float(adaptivity)
    me.use_remesh_preserve_volume = True
    me.use_remesh_fix_poles = False
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob],
                                   selected_editable_objects=[ob]):
        bpy.ops.object.voxel_remesh()
    return edge_ops.handback(ob, like=None if True else x)     # no stale provenance (modify_v0)


def remesh_word(x, voxel=None, *, mode="voxel", adaptivity=0, depth=None, remove_disconnected=None,
               preserve_volume=None):
    """gf.remesh under an profile (registry _FEATURES['remesh'], ): mode='voxel' = remesh_v0 (the voxel size required)"""
    m = str(mode).lower() if isinstance(mode, str) else mode
    if preserve_volume is not None and preserve_volume is not False and preserve_volume is not _U:
        # the voxel remesh OPERATOR (gf4 keyword: profile gf-1 only; every other profile: TypeError as before)
        if preserve_volume is not True:
            raise TypeError(f"gf.remesh(preserve_volume={preserve_volume!r}): True or omitted")
        if m != "voxel" or voxel is None or depth is not None or remove_disconnected is not None:
            raise TypeError("gf.remesh(x, voxel, preserve_volume=True): the voxel mode with its voxel size only")
        return remesh_operator(x, voxel, adaptivity)
    if m == "voxel":
        if voxel is None:
            raise TypeError("gf.remesh(x, voxel): the voxel mode needs the voxel size")
        if depth is not None or remove_disconnected is not None:
            raise TypeError("gf.remesh: depth= / remove_disconnected= belong to the octree modes (mode='sharp' | "
                            "'smooth' | 'blocks')")
        return remesh_v0(x, voxel, mode=mode, adaptivity=adaptivity)
    from .words import modifier as MW
    if m not in MW.OCTREE_MODES:
        raise ValueError(f"gf.remesh(mode={mode!r}): 'voxel' or an octree mode {MW.OCTREE_MODES}")
    if voxel is not None:
        raise TypeError(f"gf.remesh(mode={mode!r}): an octree mode has no voxel size (write depth=)")
    if not (_num(adaptivity) and adaptivity == 0):
        raise TypeError(f"gf.remesh(mode={mode!r}): adaptivity= belongs to the voxel mode")
    STATE.lowering = "octree"
    return MW.remesh_octree(x, m, 4 if depth is None else depth, True if remove_disconnected is None
                            else remove_disconnected)


def boolean_word(word):
    """gf.cut / gf.union / gf.intersect under an profile (registry _FEATURES, ): the call as written goes to pf.shape.<word> unless it writes self_intersection= / hole_tolerant=, which build the GN Mesh Boolean node of the same operation with the EXACT solver and those two inputs (procfunc's mesh_boolean / _union / _intersect: the node's Self Intersection / Hole Tolerant = the BOOLEAN modifier's use_self / use_hole_tolerant)"""
    def f(*a, **k):
        if not any(kk in k for kk in ("self_intersection", "hole_tolerant")):
            return getattr(_shape(), word)(*a, **k)
        seam = getattr(getattr(_shape(), word, None), "__module__", None) == _names.mod("edge_ops")
        k = dict(k)
        si, ht = k.pop("self_intersection", False), k.pop("hole_tolerant", False)
        for nm, v in (("self_intersection", si), ("hole_tolerant", ht)):
            if not isinstance(v, bool):
                raise TypeError(f"gf.{word}({nm}=): True / False")
        if k or (word == "cut" and len(a) != 2) or (word != "cut" and len(a) != 1):
            raise TypeError(f"gf.{word}: {'body, tools' if word == 'cut' else 'parts'} and the two flags only")
        geo = _ns()._nodes.geo
        STATE.lowering = "flags"
        if word == "cut":
            body, tools = a
            tl = [t for t in (list(tools) if isinstance(tools, (list, tuple)) else [tools]) if t is not None]
            if not tl:
                return body
            b = tl[0] if len(tl) == 1 else tl
            if seam:
                return _seam_boolean("DIFFERENCE", {"Mesh 1": body, "Mesh 2": b}, si, ht)
            return geo.mesh_boolean(a=body, b=b, self_intersection=si, hole_tolerant=ht, solver="EXACT").mesh
        parts = [p for p in (list(a[0]) if isinstance(a[0], (list, tuple)) else [a[0]]) if p is not None]
        if len(parts) == 1:
            return parts[0]
        if seam:
            return _seam_boolean("UNION" if word == "union" else "INTERSECT", {"Mesh 2": parts}, si, ht)
        node = geo.mesh_boolean_union if word == "union" else geo.mesh_boolean_intersect
        return node(mesh=parts, self_intersection=si, hole_tolerant=ht, solver="EXACT").mesh
    f.__name__ = f"{word}_v0"
    return f


def _seam_boolean(op, inputs, si, ht):
    """edge_ops' boolean twin (_bool_node + _boolean_seam: the same GN Mesh Boolean node, EXACT, its Intersecting Edges
    stored as gf_seam) with the node's Self Intersection / Hole Tolerant inputs = the two flags"""
    from ._core.nodes import types as nt
    from . import edge_ops
    node = nt.ProcNode.from_nodetype(node_type="GeometryNodeMeshBoolean",
                                     inputs=dict(inputs, **{"Self Intersection": si, "Hole Tolerant": ht}),
                                     attrs={"operation": op, "solver": "EXACT"})
    return edge_ops._boolean_seam(node)


def fillet_v0_word(x, *a, **k):
    """gf.fillet@v0 under an profile (registry _FEATURES['fillet'], ): the call as written goes to edge_ops.fillet (fillet@v0 = .bevel's island, verbatim) unless it writes a feature -- pct= (the BEVEL modifier's PERCENT width"""
    from . import edge_ops
    if k.get("pct") is None and k.get("group") is None and k.get("invert") in (None, False):
        return edge_ops.fillet(x, *a, **{kk: v for kk, v in k.items() if kk not in ("pct", "group", "invert")})
    from . import sel as S
    from .words import modifier as MW
    k = dict(k)
    pct, group, invert = k.pop("pct", None), k.pop("group", None), k.pop("invert", None)
    edges, segments = k.pop("edges", None), k.pop("segments", None)
    if k:
        raise TypeError(f"gf.fillet: unknown option(s) {sorted(k)}")
    if len(a) > 1:
        raise TypeError("gf.fillet(x, r): one width dimension")
    r = a[0] if a else None
    if r is None and pct is None:
        raise TypeError("gf.fillet: a width -- r, or pct= (a percentage of the adjacent edges)")
    if group is not None and not isinstance(group, str):
        raise TypeError("gf.fillet(group=): the NAME of a POINT attribute of the value (a string)")
    angle = None
    if edges is not None:
        if isinstance(edges, S.Sel) and edges.op == "sharp":
            angle = float(edges.args[0])
        else:
            raise NotImplementedError("fillet@v0 supports edges=None and edges=gf.sel.sharp(a) only (spec 5.6)")
    STATE.lowering = "limited"
    return MW.bevel_limited(x, width=r, pct=pct, segments=8 if segments is None else segments, angle=angle,
                            group=group, invert=bool(invert) if invert is not None else False)


_MIRROR_SCALE = {"X": (-1, 1, 1), "Y": (1, -1, 1), "Z": (1, 1, -1)}


def mirror_v0(x, plane="X", *, keep=True, merge=None):
    """gf.mirror v0 = the MIRROR modifier island: one axis, the original kept, the seam merged within `merge` when given (use_mirror_merge off otherwise -- Blender's own default is on)."""
    p = str(plane).upper()
    if p not in ("X", "Y", "Z"):
        raise ValueError(f"gf.mirror: plane {plane!r}")
    if not keep:
        if merge is not None:
            raise ValueError("gf.mirror(keep=False): merge= needs the original (keep=True)")
        return _flip_place(x, _MIRROR_SCALE[p])
    kw = {"use_axis": (p == "X", p == "Y", p == "Z"), "use_mirror_merge": merge is not None}
    if merge is not None:
        kw["merge_threshold"] = merge
    return modify_v0(x, "MIRROR", **kw)


def _flip_place(x, scale):
    """flip(place(x, scale=)) through the built namespace's implementations of place and flip (the versions of the
    active profile), not their recording front-ends: the lowering is labelled on the mirror record instead"""
    imp = STATE.impls
    if imp is None:
        raise RuntimeError("gf.mirror(keep=False): the runtime namespace is not built")
    out = imp["flip"][version_of("flip")](imp["place"][version_of("place")](x, scale=scale))
    STATE.lowering = "flip_place"                 # the record reads mirror@v0[flip_place]
    return out


def _cad(mod):
    import importlib
    return importlib.import_module(".words." + mod, _names.PKG)


# (module, word) -> the module's v1 implementation as the last namespace build merged it (implementations()): the
# composed v1s call THESE functions, never a module attribute looked up at call time -- the built table is the
# program's whole vocabulary (a later rebinding of a module attribute does not reach a built namespace)
_BOUND = {}


def _cad_impl(mod, word):
    fn = _BOUND.get((mod, word))
    return fn if fn is not None else _cad(mod).IMPLEMENTATIONS[word]["v1"]


def _zero(v):
    """unset -- not written, or written None (one rule for every keyword of sweep_v1 / solid_v1, as frame= / corner= / radius= already had it"""
    return v is _U or v is None or (_num(v) and v == 0)


def sweep_v1(path, profile, *, caps=None, frame=None, tilt=None, radius=None, corner=None):
    """gf.sweep@v1 (the profiles"""
    if frame in (_U, None) and corner in (_U, None) and _zero(tilt):
        out = sweep_v0(path, profile, caps=caps, frame=_U, tilt=_U, radius=radius)
        STATE.lowering = "v0"                     # the record reads sweep@v1[v0]
        return out
    kw = {"frame": "min_twist" if frame in (_U, None) else frame,
          "corner": "miter" if corner in (_U, None) else corner}
    for k, v in (("caps", caps), ("tilt", tilt), ("radius", radius)):
        if v is not _U and v is not None:
            kw[k] = v
    return _cad_impl("cad_sweep", "sweep")(path, profile, **kw)


def _round_join(join):
    """join unset (not written, or written None), or written as its default 'round' (G5: by value)"""
    return join is _U or join is None or (isinstance(join, str) and join == "round")


def solid_v1(*args, draft=None, twist_angle=None, join=None, **kw):
    """gf.solid@v1 (registry V1_COMPOSITION['solid'])"""
    if not _zero(twist_angle):
        if not _round_join(join):
            raise TypeError("gf.solid(join=): the corner join of a draft; a twisted extrude (twist_angle=) has none")
        if draft is not _U and draft is not None:
            kw["draft"] = draft
        STATE.lowering = "twist"
        return _cad_impl("cad_sweep", "solid")(*args, twist_angle=twist_angle, **kw)
    if not _zero(draft):
        if join is not _U and join is not None:
            kw["join"] = join
        STATE.lowering = "draft"
        return _cad_impl("cad_loft", "solid")(*args, draft=draft, **kw)
    if not _round_join(join):
        return _cad_impl("cad_loft", "solid")(*args, join=join, **kw)      # its refusal: a join without a draft
    STATE.lowering = "v0"                         # the record reads solid@v1[v0]
    return _shape().solid(*args, **kw)            # = gf.solid@v0 (_same: pf.shape.solid at call time, edge twins)


def ellipse_v1(rx, ry, *, at=None, angle=None, start=None, sweep=None):
    """gf.ellipse@v1 = geofunc_rt/words/cad_curve.py's GN curve; the plain call (a whole numeric ellipse centred on the
    origin, or with its -x extreme there) also records the MeshCoder Spec("oval") cad_curve.mc_oval_dual names (a
    dual value): a MeshCoder island consumer (a sweep along an MC path, an MC loft) realises pf.shape.oval"""
    CC = _cad("cad_curve")
    kw = _given(at=at, angle=angle, start=start, sweep=sweep)
    g = _cad_impl("cad_curve", "ellipse")(rx, ry, **kw)
    d = CC.mc_oval_dual(rx, ry, **kw)
    if d is not None:
        _set_dual(g, _mc().Spec("oval", **d))
    return g


def chamfer_v1(x, d, *, edges=None, d2=None, face=None):
    """gf.chamfer@v1: the symmetric chamfer (edge_ops.chamfer: d2 not written, or equal to d) or, with d2 != d, the asymmetric one (edge_ops.chamfer_asym, registry CHAMFER_ASYM): d along the face of each selected edge that the FACE selector `face` picks, d2 along the other."""
    from . import edge_ops
    sym = d2 is _U or d2 is None or (_num(d2) and _num(d) and float(d2) == float(d))
    if sym:
        if face is not _U and face is not None:
            raise TypeError("gf.chamfer(face=): names the face d is measured along in an ASYMMETRIC chamfer "
                            "(d2 != d); a symmetric chamfer takes none")
        if d2 is _U or d2 is None:
            return edge_ops.chamfer(x, d, **_given(edges=edges))
        return edge_ops.chamfer(x, d, d2=d2, **_given(edges=edges))
    if face is _U or face is None:
        raise TypeError("gf.chamfer(d2=): an asymmetric chamfer needs face= (a gf.sel FACE selector naming, for every "
                        "selected edge, the face d is measured along)")
    STATE.lowering = "asym"
    try:
        return edge_ops.chamfer_asym(x, d, d2, face=face, **_given(edges=edges))
    except edge_ops.AsymRefused as e:
        e.note = "refuse:chamfer(asym)"
        raise


_REFUSE_NOTE = re.compile(r"refuse:[A-Za-z0-9_]+\([A-Za-z0-9_]+\)")


def refusal_note(exc):
    """the row note `refuse:<word>(<reason>)` of a refusal: the exception's own `.note` (cad_shell /
    cad_loft Refused, chamfer's AsymRefused here), else one found in its message or in its __cause__ / __context__
    chain, else in a string (an executor's error text); None when the error is not a refusal"""
    seen = set()
    e = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, str):
            m = _REFUSE_NOTE.search(e)
            return m.group(0) if m else None
        n = getattr(e, "note", None)
        if isinstance(n, str) and _REFUSE_NOTE.fullmatch(n):
            return n
        m = _REFUSE_NOTE.search(str(e))
        if m:
            return m.group(0)
        e = e.__cause__ or e.__context__
    return None


# (word, version) -> the runtime's implementation, instead of the module table's (merged everywhere else)
_OWN_V1 = {"sweep": sweep_v1, "solid": solid_v1, "ellipse": ellipse_v1}
# the module words whose per-program state the runtime resets (registry WORD_MODULES)
_MODULE_RESETS = ("cad_curve", "cad_sweep")


# ================================================================================================ the namespace
class _Frozen:
    """attribute assignment / deletion refused once `_gf_frozen` is set"""
    __slots__ = ()

    def __setattr__(self, name, value):
        if self.__dict__.get("_gf_frozen"):
            raise AttributeError(f"{self.__name__} is read-only: cannot set {name!r}")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if self.__dict__.get("_gf_frozen"):
            raise AttributeError(f"{self.__name__} is read-only: cannot delete {name!r}")
        super().__delattr__(name)

    def _gf_freeze(self):
        self.__dict__["_gf_frozen"] = True


class _Facade(_Frozen, _types.ModuleType):
    """attribute access: `extra` names first, then `target`; nothing else"""

    def __init__(self, name, target, extra, what):
        super().__init__(name)
        self._target, self._extra, self._what = target, dict(extra), what

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self._extra:
            return _guarded(self._extra[name])
        try:
            v = getattr(self._target, name)
        except AttributeError:
            raise AttributeError(f"{self.__name__} has no {name!r} ({self._what})") from None
        return _guarded(v)

    def __dir__(self):
        return sorted(set(self._extra) | set(n for n in dir(self._target) if not n.startswith("_")))


def _guarded(v):
    """while sweep's fn(t) guard runs (geofunc_rt/gf_ns._call_on_field) the gf.gn facade hands
    out guarded values (gf_ns._facade_value: modules / functions / ProcNodes wrapped, procfunc never mutated); else v"""
    ns = sys.modules.get(_names.mod("gf_ns"))
    return ns._facade_value(v) if ns is not None and ns._FN_GUARD["depth"] else v


def _gn_facade(backend):
    ns = _ns()
    from . import gn_v0
    gn_v0.install()
    target = gn_v0
    extra = dict(ns._GN_EXTRA)
    # the registry's node options (GN_NODE_OPTIONS: gf.gn.geo.input_normal(legacy_corner_normals=)) over
    # this backend's own modules; every other name of those modules is the backend's object itself
    extra.update(ns._gn_option_modules(target))
    f = _Facade("gf.gn", target, extra, f"gf.gn backend {backend}: pf.nodes-shaped + registry.GN_EXTRA + "
                                        "GN_NODE_OPTIONS")
    f._gf_freeze()
    return f


_SEL_EXTRA = ("perpendicular", "circular", "edges_of", "where")     # added in spec v0.2


class _SelNamespace(_Frozen, _types.ModuleType):
    """gf.sel: the registry selectors + the spec v0.2 additions (read-only)"""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AttributeError(f"gf.sel has no selector {name!r} ({_names.PKG}/registry.py SELECTORS)")


def _sel_facade():
    from . import sel
    names = [n for n in list(R.SELECTORS) + list(_SEL_EXTRA) if callable(getattr(sel, n, None))]
    m = _SelNamespace("gf.sel")
    for n in names:
        setattr(m, n, getattr(sel, n))
    m._gf_freeze()
    return m


def _vtype(word, args, kw=None):
    w = R.WORDS.get(word)
    if word == "island" and kw and kw.get("read") is True:      # the read flavour returns data
        return "Py"
    if word == "place" and args:
        r = STATE.recorder.lookup(args[0])
        if r is not None:
            return r.vtype
        return "Profile" if isinstance(args[0], list) else "Mesh"
    if word == "spline" and args:                  # 3-D points -> a Path
        try:
            if len(args[0][0]) == 3:
                return "Path"
        except Exception:  # noqa: BLE001
            pass
    if word == "polar" and args and isinstance(args[0], (list, tuple)):     # a list in -> the flat list out
        for it in args[0]:
            r = STATE.recorder.lookup(it)
            if r is not None and r.vtype in V.TYPES:
                return r.vtype
        return "Profile"
    ret = getattr(w, "returns", "Mesh") if w is not None else "Mesh"
    return ret if ret in V.TYPES else "Py"


# a callable (word, args, kwargs, result) the front hands every word
# call to once it has returned -- None (mode exec: nothing happens); tools/exec_worker.py mode audit sets it to
# geofunc_rt/bool_audit.note_call, which keeps references only (nothing is evaluated during the program)
WORD_HOOK = None


def _front(word, impls):
    """the recording front-end of one word: version of the active profile -> implementation -> record"""
    reg = R.WORDS.get(word)
    takes_tag = reg is not None and any(p.name == "tag" for p in reg.params)
    allowed = R.checked_keywords(word)          # the primitives' keywords, checked here (None: not checked)

    def f(*args, **kw):
        if allowed is not None:
            bad = [k for k in kw if k not in allowed]
            if bad:
                raise TypeError(f"gf.{word}: unknown keyword {bad[0]}= (signature: gf.{word}({reg.signature}))")
        ver = version_of(word)
        impl = impls.get(ver)
        if impl is None:
            raise NotImplementedError(f"gf.{word}@{ver}: no implementation (has {sorted(impls)})")
        tag = None
        if takes_tag and "tag" in kw:
            tag = kw.pop("tag")
        prev, STATE.lowering = STATE.lowering, None
        n_ev = len(STATE.recorder.events)
        try:
            out = impl(*args, **kw)
            low = STATE.lowering
        except Exception as e:
            note = refusal_note(e)                 # the row note of a refusal, as an event
            if note is not None:
                try:
                    _refuse_event(word, note, n_ev)
                except Exception:  # noqa: BLE001
                    pass
            raise
        finally:
            STATE.lowering = prev
        if tag is not None:
            from . import edge_ops
            out = edge_ops.tag(out, tag)
        if STATE.recorder.enabled:
            k = dict(kw)
            if tag is not None:
                k["tag"] = tag
            impl_name = getattr(impl, "_gf_impl", getattr(impl, "__name__", "?"))
            rec = STATE.recorder.record(word, ver, impl_name + (f"[{low}]" if low else ""), args, k, out,
                                        _vtype(word, args, k), lowering=low)
            if word == "parts" and rec is not None and isinstance(out, list):
                _record_items(out, ver)
        if WORD_HOOK is not None:                  # the worker's mode audit only (None in mode exec)
            WORD_HOOK(word, args, kw, out)
        return out
    f.__name__ = word
    f.__qualname__ = f"gf.{word}"
    f.__doc__ = f"gf.{word}({reg.signature if reg is not None else ''}) -- versions {sorted(impls)}"
    f._gf_word = word
    return f


_NOTE_PARTS = re.compile(r"refuse:([A-Za-z0-9_]+)\(([A-Za-z0-9_]+)\)")


def _refuse_event(word, note, since):
    """ONE recorder event per refusal, in the modules' form (op, 'refuse:<reason>', detail): the
    word and reason are the note's (refuse:<word>(<reason>)); when the module already recorded that (op, kind) during
    this call (cad_shell / cad_loft _event before raising Refused) nothing is added, else the front records it with
    the note as detail (chamfer's AsymRefused, a refusal without a module event)"""
    m = _NOTE_PARTS.fullmatch(note)
    op, kind = (m.group(1), f"refuse:{m.group(2)}") if m else (word, "refuse")
    if any(o == op and k == kind for o, k, _d in STATE.recorder.events[since:]):
        return
    STATE.recorder.event(op, kind, note)


def _record_items(parts, ver):
    """gf.parts returns a list: each part is recorded as `parts.item@<ver>`(the list's record, i), so a word that
    consumes one part keeps a closed record (without it the part entered as an Opaque input)"""
    for i, p in enumerate(parts):
        STATE.recorder.record("parts.item", ver, "gf_rt.parts_item", (parts, i), {}, p, "Mesh")


class _TexFacade(_Frozen, _types.ModuleType):
    """gf.tex: one recording front per legacy-texture kind of geofunc_rt/words/field.py (op `tex.<kind>`, version of
    the registry word `tex`, type Tex), so a displace record that reads a gf.tex value is closed;
    an unknown / excluded kind raises the module's own AttributeError; read-only once built"""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.__dict__["_gf_target"], name)          # field.tex: the module's error for this name

    def __dir__(self):
        return sorted(k for k in self.__dict__ if not k.startswith("_"))


def _tex_front(kind, fn):
    def f(*args, **kw):
        ver = version_of("tex")
        out = fn(*args, **kw)
        if STATE.recorder.enabled:
            STATE.recorder.record(f"tex.{kind}", ver, f"gf_words.field.tex.{kind}", args, dict(kw), out, "Tex")
        return out
    f.__name__ = kind
    f.__qualname__ = f"gf.tex.{kind}"
    f.__doc__ = getattr(fn, "__doc__", None)
    f._gf_word = f"tex.{kind}"
    return f


def _tex_facade():
    from .words import field
    m = _TexFacade("gf.tex")
    m.__dict__["_gf_target"] = field.tex
    for k in sorted(field.TEX_KINDS):
        setattr(m, k, _tex_front(k, getattr(field.tex, k)))
    m._gf_freeze()
    return m


def _same(word, pf_name):
    def call(*a, **k):
        return getattr(_shape(), pf_name)(*a, **k)      # call time: the edge twins of an edge program swap in here
    call.__name__ = f"pf.shape.{pf_name}"
    call._gf_impl = f"pf.shape.{pf_name}"
    return call


def _tagged(fn, label):
    fn._gf_impl = label
    return fn


def _edge(name):
    def call(*a, **k):
        from . import edge_ops
        return getattr(edge_ops, name)(*a, **k)
    call._gf_impl = f"edge_ops.{name}"
    return call


_OWN = ("rect", "arc", "place", "sweep", "loft", "thicken", "round_corners")
_MERGED_V0 = ("modify", "smooth", "remesh", "mirror")          # the modifier islands (the merged-word exception)
_EDGE_VERSIONS = {"fillet": ("v0", "v1"), "chamfer": ("v1",), "tag": ("v1",)}
_GF_NS_VERSIONS = {"lathe": {"v1": "lathe_v1"}}
_NAMESPACE_WORDS = ("gn", "tex")                             # registry kind "namespace": bound as attributes, not fronts


def _word_modules():
    """the wired word modules (registry.WORD_MODULES), imported (numpy only at module level; bpy lazily)"""
    import importlib
    return [importlib.import_module(".words." + m, _names.PKG) for m in R.WORD_MODULES]


def _gf_ns_wrapped():
    """the names of geofunc_rt/gf_ns.py's _WRAPPERS, read from its source (gf_ns imports procfunc: this keeps
    served_words() plain Python)"""
    import os
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gf_ns.py"),     # (beside this module)
               encoding="utf-8").read()
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_WRAPPERS" for t in n.targets):
            return sorted({x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)} - {"f"})
    raise RuntimeError(f"{_names.PKG}/gf_ns.py: no _WRAPPERS table")


def _merge_modules(out, wrap=None):
    """MERGE every word module's IMPLEMENTATIONS into `out` per
    word AND per version -- a module never replaces a word's table, so loft@v0 / solid@v0 / sweep@v0 survive beside
    the cad_* modules' v1.  A (word, version) already in `out` or exported by two modules is an error unless the
    runtime builds it itself (_OWN_V1: sweep / solid / ellipse v1; registry V1_COMPOSITION); `wrap(word, version, fn)`
    -> the table entry (implementations: the function; served_words: True)"""
    owner = {}
    for m in _word_modules():
        name = m.__name__.rsplit(".", 1)[-1]
        for k, vs in m.IMPLEMENTATIONS.items():
            if k in _NAMESPACE_WORDS:
                continue
            tab = out.setdefault(k, {})
            for v, fn in vs.items():
                if wrap is not None and v == "v1":
                    _BOUND[(name, k)] = fn          # what the composed v1s of this build call
                if v == "v1" and k in _OWN_V1:
                    tab[v] = wrap(k, v, None) if wrap is not None else True
                    continue
                if v in tab:
                    other = owner.get((k, v), "the runtime")
                    raise RuntimeError(f"gf runtime: {k}@{v} is exported by {name} and by {other}: compose it "
                                       "(registry V1_COMPOSITION / runtime _OWN_V1)")
                owner[(k, v)] = name
                tab[v] = wrap(k, v, fn) if wrap is not None else True
    return out


def served_words():
    """{word: sorted versions} of every word the runtime serves -- implementations()'s table computed WITHOUT importing
    gf_ns / procfunc, so plain Python (a development test's admission check: registry.admitted(spell) is a subset,
    and every profile's resolve_version of an admitted word is served; another checks implementations() == this
    under Blender).  Namespace words (gn / tex) are served_namespaces().  the word modules merge per version."""
    wrapped = set(_gf_ns_wrapped())
    out = {}
    for w in R.WORDS.values():
        if w.status not in ("E", "X") or w.kind in ("namespace",):
            continue
        if w.name in _OWN or (w.pf_alias == "same" and w.delegate is not None) or w.name in wrapped:
            out[w.name] = {"v0": True}
    if "qbezier" in wrapped:
        out["qbezier"] = {"v0": True}
    for k, vs in _EDGE_VERSIONS.items():
        out[k] = {v: True for v in vs}
    for k in _MERGED_V0:
        out[k] = {"v0": True}
    for k, vs in _GF_NS_VERSIONS.items():
        out.setdefault(k, {}).update({v: True for v in vs})
    _merge_modules(out)
    return {k: sorted(v) for k, v in out.items()}


def served_namespaces():
    """the namespace words a built `gf` binds: gf.gn (procfunc / generated bindings facade), gf.tex (the legacy-texture
    constructors of geofunc_rt/words/field.py, recording)"""
    return {"gn": f"gf.gn facade (procfunc nodes / {_names.PKG}/gn_v0 + registry.GN_EXTRA)",
            "tex": f"{_names.mod('words.field')}.tex (recording front per kind)"}


def implementations():
    """word -> {version: implementation} for every word the runtime serves (E words: v0 delegates; edge words: v0 /
    v1 per edge_ops' profile; the word modules' words: v1).  Its table equals served_words()."""
    global _U
    ns = _ns()
    _U = ns._U
    own = {"rect": rect_v0, "arc": arc_v0, "place": place_v0, "sweep": sweep_v0, "loft": loft_v0,
           "thicken": thicken_v0, "round_corners": round_corners_v0}
    # the dual functions use None as "not given" in their signatures; the front-end passes gf_ns's sentinel through
    out = {}
    for w in R.WORDS.values():
        if w.status not in ("E", "X") or w.kind in ("namespace",):
            continue
        if w.name in own:
            out[w.name] = {"v0": _tagged(_unset_adapter(own[w.name]), f"gf_rt.{w.name}_v0")}
        elif w.pf_alias == "same" and w.delegate is not None:
            out[w.name] = {"v0": _same(w.name, w.delegate["pf"].split(".")[-1])}
        elif w.name in ns._WRAPPERS:
            out[w.name] = {"v0": _tagged(ns._WRAPPERS[w.name], f"gf_ns.{w.name}")}
    if "qbezier" in ns._WRAPPERS:
        out["qbezier"] = {"v0": _tagged(ns._WRAPPERS["qbezier"], "gf_ns.qbezier")}
    out["rect"] = {"v0": _unset_adapter(rect_word)}
    out["arc"] = {"v0": _unset_adapter(arc_word)}
    out["fillet"] = {"v0": fillet_v0_word, "v1": _edge("fillet")}
    for _w in ("cut", "union", "intersect"):              # the BOOLEAN flags (self_intersection / hole_tolerant)
        out[_w] = {"v0": boolean_word(_w)}
    out["modify"] = {"v0": _tagged(modify_word, "gf_rt.modify_v0")}     # the TYPE / keyword tables first
    out["smooth"] = {"v0": _tagged(smooth_v0, "gf_rt.smooth_v0")}
    _tagged(remesh_v0, "gf_rt.remesh_v0")
    out["remesh"] = {"v0": remesh_word}
    out["mirror"] = {"v0": _tagged(mirror_v0, "gf_rt.mirror_v0")}
    out["chamfer"] = {"v1": _tagged(_unset_adapter(chamfer_v1), "edge_ops.chamfer")}   # + d2= / face=
    out["tag"] = {"v1": _edge("tag")}
    for k, vs in _GF_NS_VERSIONS.items():
        for v, fn in vs.items():
            out[k][v] = _tagged(getattr(ns, fn), f"gf_ns.{fn}")
    # the word modules' native v1 words (their own _gf_impl labels); gf.tex is a namespace.
    # MERGED per version (never a whole-table replace), the composed v1s built here (_OWN_V1)

    def wrap(k, v, fn):
        if fn is None:
            return _tagged(_unset_adapter(_OWN_V1[k]), f"gf_rt.{k}_v1")
        return fn
    _merge_modules(out, wrap)
    return out


def _unset_adapter(fn):
    """call a dual-value function with gf_ns's `unset` sentinel for every keyword the caller did not pass"""
    import inspect
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind == p.KEYWORD_ONLY and p.default is None]

    def call(*a, **k):
        for p in params:
            k.setdefault(p.name, _U)
        return fn(*a, **k)
    call.__name__ = fn.__name__
    return call


class GfNamespace(_Frozen, _types.ModuleType):
    """`gf` as a program sees it: registry words + x / ops / v0 / gn / sel / tex (spec 4.1); read-only once built"""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in R.GF4["not_admitted"]:
            raise AttributeError(f"gf.{name} is not a gf4 word (profile {STATE.built_profile}): "
                                 f"{R.GF4['not_admitted'][name]}")
        if name in R.BRIDGES:
            raise AttributeError(f"gf.{name} does not exist at gf4 (no bridges; profile {STATE.built_profile})")
        if name in R.RETIRED:
            alt = R.RETIRED[name]
            raise AttributeError(f"gf.{name} is retired (spec 5.13)" + (f": use {alt}" if alt else "")
                                 + f"; the frozen pf form is gf.v0.{name}")
        raise AttributeError(f"gf has no word {name!r} ({_names.PKG}/registry.py)")


_BEZ_GF4 = ("resolution", "at", "rotation", "scale", "local", "offset")


def _is_num(v):
    # a FINITE number (NaN / inf refused, values.is_finite_number); used only by the gf-1
    # gf.bezier / CORRECTIVE_SMOOTH checks
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def _bez_vec3(kw, v, scalar_ok=False):
    """gf.bezier's at= / rotation= / scale= value as a 3-tuple of floats, else a TypeError
    naming the keyword (scale= also takes one number: (s, s, s), as gf.place)"""
    if scalar_ok and _is_num(v):
        return (float(v),) * 3
    try:
        t = tuple(v)
    except TypeError:
        t = None
    if t is None or len(t) != 3 or not all(_is_num(c) for c in t):
        raise TypeError(f"gf.bezier({kw}={v!r}): a 3-vector of finite numbers" + (" or one number" if scalar_ok else ""))
    return tuple(float(c) for c in t)


def _bezier_word(fv0):
    """gf.bezier under gf-1 = the explicit Blender spline curve OBJECT -- the
    registry signature (points, *, handles, radius, closed, resolution, at, rotation, scale, local, offset); the
    first four go to pf.shape.bezier exactly as before, the gf4 keywords are added to its Spec (geofunc_rt/mc.py
    _bez_obj / _bez_res realise them: resolution_u, the object's text-frame transform with object-local points,
    curveData.offset).  pf.shape.bezier and every older profile's gf.bezier stay unchanged."""
    import functools
    import inspect
    sig_text = R.WORDS["bezier"].signature
    ns = {}
    exec(f"def bezier({sig_text}):\n    pass", ns)        # the registry signature is the call contract
    sig = inspect.signature(ns["bezier"])

    @functools.wraps(fv0)
    def bezier(*a, **k):
        k = {kk: vv for kk, vv in k.items() if vv is not _U}
        try:
            b = sig.bind(*a, **k)
        except TypeError as e:
            raise TypeError(f"gf.bezier({sig_text}): {e}") from None
        args = dict(b.arguments)
        extra = {kk: args.pop(kk) for kk in _BEZ_GF4 if kk in args}
        extra = {kk: vv for kk, vv in extra.items() if vv is not None and vv is not False}
        if "local" in extra and extra["local"] is not True:
            raise TypeError(f"gf.bezier(local={extra['local']!r}): True or omitted")
        if "resolution" in extra and not (isinstance(extra["resolution"], int) and not isinstance(
                extra["resolution"], bool) and extra["resolution"] > 0):
            raise TypeError(f"gf.bezier(resolution={extra['resolution']!r}): a positive int (the resolution_u)")
        # the object-frame values are checked here, each refusal naming its keyword -- at= /
        # rotation= a 3-vector of numbers, scale= a 3-vector or one number (expanded, as gf.place), offset= a number
        for kk in ("at", "rotation", "scale"):
            if kk in extra:
                extra[kk] = _bez_vec3(kk, extra[kk], scalar_ok=(kk == "scale"))
        if "offset" in extra and not _is_num(extra["offset"]):
            raise TypeError(f"gf.bezier(offset={extra['offset']!r}): a number (the curve's offset)")
        sp = fv0(args.pop("points"), **args)
        if not extra:
            return sp
        mc = _mc()
        out = mc.Spec(sp.kind, **sp.a, **extra)
        out.ops = list(sp.ops)
        return out
    return bezier


def _bevel_word(fv0):
    """gf.bevel under gf-1 = fillet@v0's implementation (its features pct= / group= / invert=: __switch -> fillet_v0_word) run with the edge profile fillet@v0 (edge_ops.fillet's v0 island = .bevel), whatever the profile's own edge profile (: fillet = fillet@v1)."""
    import functools
    import inspect
    from . import edge_ops
    sig_text = R.WORDS["bevel"].signature
    ns = {}
    exec(f"def bevel({sig_text}):\n    pass", ns)        # the registry signature is the call contract
    sig = inspect.signature(ns["bevel"])

    @functools.wraps(fv0)
    def bevel(*a, **k):
        # the call is checked against the REGISTRY signature of bevel (width w, no r=) and every
        # refusal names gf.bevel; what passes goes to fillet@v0 exactly as before (the width positional)
        if "r" in k:
            raise TypeError("gf.bevel: unknown option r= (bevel's width is w: gf.bevel(x, w) or pct=)")
        try:
            b = sig.bind(*a, **k)
        except TypeError as e:
            raise TypeError(f"gf.bevel({sig_text}): {e}") from None
        args = dict(b.arguments)
        x, w = args.pop("x"), args.pop("w", None)
        if w is None and args.get("pct") is None:
            raise TypeError("gf.bevel: a width -- w, or pct= (a percentage of the adjacent edges)")
        if w is not None and args.get("pct") is not None:
            raise TypeError("gf.bevel: exactly one width -- w or pct=, not both")
        prev = edge_ops._STATE["profile"]
        edge_ops.set_profile("fillet@v0")
        try:
            return fv0(x, w, **args) if w is not None else fv0(x, **args)
        finally:
            edge_ops._STATE["profile"] = prev
    bevel.__signature__ = sig
    del bevel.__wrapped__
    bevel._gf_impl = "gf_rt.bevel=fillet@v0"
    return bevel


_GEN_DEEP = {"bound": False, "rebound": 0, "table": 0}
_PF_NODES = None


CORE_PKG = _names.CORE
# every runtime module imports the core by its own name (`from geofunc_rt import _core as
# pf`, `from geofunc_rt._core.nodes import types as nt`, ... -- 45 statements in 17 files, and the 4 prelude lines of
# gf_ns.PRELUDE); builtins.__import__ is no longer replaced.  `redirected` stays 0 (the old hook's counter).
_CORE = {"module": None, "redirect": None, "redirected": 0}


class _ProcfuncBlocker:
    """sys.meta_path finder in a geofunc-core process: procfunc itself is never loaded.  The runtime imports the core
    by its own name; any import of `procfunc` -- an `import procfunc` statement in a program, a by-name
    import (importlib.import_module / pkgutil) -- fails here instead of loading the stock package beside the core."""

    def find_spec(self, name, path=None, target=None):
        if name == "procfunc" or name.startswith("procfunc."):
            raise ModuleNotFoundError(f"No module named {name!r} (geofunc core process: procfunc is not loaded; "
                                      f"the core is {CORE_PKG})", name=name)
        if name == "pandas" or name.startswith("pandas."):
            raise ModuleNotFoundError(f"No module named {name!r} (geofunc core process: no pandas)", name=name)
        return None


def select_core(profile):
    """Load the core `profile` runs on, before anything imports a core (the executor calls it first thing for a gf
    profile).  For gf-1: imports geofunc_rt._core (its Blender 5.0 facts, compat50, applied at import), refuses any
    import of procfunc (_ProcfuncBlocker; process-wide: a gf-1 worker runs no other profile) and names the core to
    geofunc_rt/rt_base.py.  The runtime's own modules import the core by its own name (no import hook).
    -> the core module, or None for a procfunc profile.  Refuses when procfunc is already loaded."""
    pkg = CORE_PKG
    if _CORE["module"] is not None:
        return _CORE["module"]
    loaded = sorted(m for m in sys.modules if m == "procfunc" or m.startswith("procfunc."))
    if loaded:
        raise RuntimeError(f"gf runtime: profile {profile!r} runs on the geofunc core, but procfunc is already loaded "
                           f"in this process ({loaded[:3]}...): select the core before anything imports procfunc")
    import importlib
    core = importlib.import_module(pkg)
    if not any(isinstance(f, _ProcfuncBlocker) for f in sys.meta_path):
        sys.meta_path.insert(0, _ProcfuncBlocker())
    _CORE["module"] = core
    try:
        from . import rt_base
        rt_base.set_core(core)
    except ImportError:
        pass
    from . import bool_sharp
    bool_sharp.install(core)
    return core


def core_state() -> dict:
    """for the executor stamp / sidecars: the selected core (None = procfunc), the redirect count and the boolean
    sharp-edge rewrite (geofunc_rt/bool_sharp.py: version, node trees / boolean nodes rewritten so far)"""
    from . import bool_sharp
    return {"core": CORE_PKG if _CORE["module"] is not None else None, "redirected": _CORE["redirected"],
            "bool_sharp": {k: bool_sharp.STATE[k] for k in ("version", "installed", "trees", "booleans")}}


def _gen_deep_bind():
    """(GN binding = gen, deep cut): the core's own node functions (geo / math / func / texture / color) that have a generated twin in geofunc_rt/gn_v0, the executor's NODE_OPERATOR_TABLE rows, pf.nodes and pf.x.node are bound to the generated bindings -- process-wide and once (a gf-1 worker runs no other profile"""
    if _GEN_DEEP["bound"]:
        return dict(_GEN_DEEP)
    import inspect
    from . import gn_rt, gn_v0
    pn = gn_rt.core("nodes")
    eu = gn_rt.core("nodes.execute.util")
    pre = pn.__name__                          # the selected core's nodes module
    served = gn_rt.core("nodes._served").SERVED
    gn_v0.install()
    n = 0
    for m in ("geo", "math", "func", "texture", "color"):
        pmod, gmod = getattr(pn, m), getattr(gn_v0, m)
        for name, fn in list(vars(pmod).items()):
            if inspect.isfunction(fn) and not name.startswith("_") and name in vars(gmod) \
                    and getattr(fn, "__module__", "").startswith(pre):
                setattr(pmod, name, vars(gmod)[name])
                n += 1
        for name in served.get(m, ()):
            if vars(pmod).get(name) is not vars(gmod).get(name) and name in vars(gmod):
                setattr(pmod, name, vars(gmod)[name])
                n += 1
    t = 0
    for row in eu.NODE_OPERATOR_TABLE:
        f = row.pf_func
        mod = getattr(f, "__module__", "") or ""
        gmod = getattr(gn_v0, mod.rsplit(".", 1)[-1], None) if mod.startswith(pre + ".") else None
        gfn = vars(gmod).get(getattr(f, "__name__", "")) if gmod is not None else None
        if callable(gfn):
            row.pf_func = gfn
            t += 1
    global _PF_NODES
    _PF_NODES = gn_v0
    _GEN_DEEP.update(bound=True, rebound=n, table=t, core=gn_rt.core_name())
    return dict(_GEN_DEEP)


def build_namespace(profile=DEFAULT_PROFILE):
    """the `gf` module object for one profile (bound by geofunc_rt/gf_exec.py install)"""
    if profile not in PROFILES:
        raise ValueError(f"gf runtime: unknown profile {profile!r}; known {sorted(PROFILES)}")
    if _GEN_DEEP["bound"]:
        pass  # PROFILES holds gf-1 alone (gn gen-deep): the arm is dead; the test's other operands still run
    STATE.profile_name, STATE.profile = profile, dict(_FROZEN_PROFILES[profile])
    STATE.built_profile = profile
    ns = _ns()
    from . import edge_ops
    edge_ops.set_profile(STATE.profile["edge"])
    g = GfNamespace("gf")
    impls = implementations()
    impls["bevel"] = {"v0": _bevel_word(impls["fillet"]["v0"])}
    impls["bezier"] = {"v0": _bezier_word(impls["bezier"]["v0"])}    # the gf4 spline-object keywords
    STATE.impls = _types.MappingProxyType({k: _types.MappingProxyType(dict(v)) for k, v in impls.items()})
    for w in R.WORDS.values():
        if w.kind == "namespace":
            continue
        if w.name in R.GF4["not_admitted"]:
            continue
        if w.name in impls:
            setattr(g, w.name, _front(w.name, impls[w.name]))
        else:
            setattr(g, w.name, ns._stub(w.name))
    _gen_deep_bind()
    g.gn = _gn_facade(STATE.profile["gn"])
    g.sel = _sel_facade()
    g.tex = _tex_facade()                    # geofunc_rt/words/field.tex through recording fronts (was a stub)
    g._gf_freeze()
    STATE.namespace, STATE.gn_target = g, STATE.profile["gn"]
    STATE.snapshot = _snapshot(g)
    return g


def _snapshot(g):
    """the build-time state of the namespace objects a program can reach (word table, gf.gn / gf.sel tables)"""
    return {"g": dict(g.__dict__), "gn": dict(g.gn.__dict__), "gn_extra": dict(g.gn._extra),
            "sel": dict(g.sel.__dict__), "tex": dict(g.tex.__dict__)}


def restore_namespace():
    """re-bind the namespace's word table (and gf.gn / gf.sel) from the build snapshot; returns the names that a
    previous program had changed (bypassing the read-only guard, e.g. through __dict__)"""
    g, snap = STATE.namespace, STATE.snapshot
    if g is None or snap is None:
        return []
    missing = object()
    changed = []
    gn = snap["g"]["gn"]
    for d, want, key in ((g.__dict__, snap["g"], "g"), (gn.__dict__, snap["gn"], "gn"),
                         (snap["g"]["sel"].__dict__, snap["sel"], "sel"), (gn.__dict__["_extra"], snap["gn_extra"],
                                                                           "gn._extra"),
                         (snap["g"]["tex"].__dict__, snap.get("tex", {}), "tex")):
        bad = [k for k in set(d) | set(want) if d.get(k, missing) is not want.get(k, missing)]
        if bad:
            changed += [f"{key}.{k}" for k in bad]
            d.clear()
            d.update(want)
    return sorted(changed)


# ================================================================================================ per program
_TWIN_ORIG = {}


def _twin_names():
    from . import edge_ops
    return tuple(edge_ops.TWINNED) + ("union", "intersect", "cut")


def set_edge_program(on):
    """Per program: the attribute-adding twins of the constructs (edge_ops.TWINNED, union / intersect / cut) while a
    program uses an edge word (spec 6.1: roles, segment tags and smooth groups feed the selectors), else the frozen
    functions."""
    from . import edge_ops
    sh = _shape()
    if not _TWIN_ORIG:
        _TWIN_ORIG.update({k: getattr(sh, k) for k in _twin_names()})
    STATE.edge_program = bool(on)
    if on:
        for k in edge_ops.TWINNED:
            setattr(sh, k, edge_ops.twin(k, _TWIN_ORIG[k]))
        sh.union = edge_ops.wrap_union(_TWIN_ORIG["union"], "UNION")
        sh.intersect = edge_ops.wrap_union(_TWIN_ORIG["intersect"], "INTERSECT")
        sh.cut = edge_ops.wrap_cut(_TWIN_ORIG["cut"])
    else:
        for k, v in _TWIN_ORIG.items():
            setattr(sh, k, v)


def _restore_profile():
    """history independence: the per-program runtime state a program text can reach through a
    word's __globals__ (STATE.profile / profile_name, PROFILES, CHECK_OFF_DUAL, the recorder switch, edge_ops'
    profile) is re-derived from the read-only copies taken at import / build; returns what had changed"""
    global CHECK_OFF_DUAL
    changed = []
    name = STATE.built_profile if STATE.built_profile in _FROZEN_PROFILES else DEFAULT_PROFILE
    want = dict(_FROZEN_PROFILES[name])
    if STATE.profile_name != name or STATE.profile != want or type(STATE.profile) is not dict:
        changed.append("STATE.profile")
        STATE.profile_name, STATE.profile = name, want
    if set(PROFILES) != set(_FROZEN_PROFILES) or any(PROFILES[k] != dict(v) for k, v in _FROZEN_PROFILES.items()):
        changed.append("PROFILES")
        PROFILES.clear()
        PROFILES.update({k: dict(v) for k, v in _FROZEN_PROFILES.items()})
    if CHECK_OFF_DUAL is not True:
        changed.append("CHECK_OFF_DUAL")
        CHECK_OFF_DUAL = True
    if STATE.recorder.enabled is not True:
        changed.append("recorder.enabled")
        STATE.recorder.enabled = True
    try:
        from . import edge_ops
    except Exception:  # noqa: BLE001
        return changed
    try:
        same = edge_ops.profile().get("name") == want["edge"]
    except Exception:  # noqa: BLE001  (an unknown profile name set by a program)
        same = False
    if not same:
        changed.append("edge_ops.profile")
    edge_ops.set_profile(want["edge"])
    return changed


def reset():
    """before every program: the profile state (re-derived from its read-only copy), the namespace's word
    table (re-bound from its build snapshot), the DAG, the dual side tables, the gf_ns fresh-profile table, edge_ops'
    state"""
    STATE.recorder.reset()
    prof = _restore_profile()
    if prof:
        STATE.recorder.event("profile", "restored", prof)
    changed = restore_namespace()
    if changed:
        STATE.recorder.event("namespace", "restored", changed[:20])
    STATE.dual.clear()
    STATE.sweeps.clear()
    STATE.cad.clear()
    STATE.lowering = None
    STATE.edge_reasons = []
    # neither is swallowed any more (a failure is the executor's ResetFailed)
    _ns()._reset()
    from . import edge_ops
    edge_ops.reset()
    # the wired cad_* modules' per-program side tables (cad_sweep's gf.helix table and events: a HARD
    # precondition of wiring it; cad_curve's events) -- only modules already imported
    for m in _MODULE_RESETS:
        mod = sys.modules.get(_names.mod("words." + m))
        if mod is not None:
            mod.reset()
    if STATE.edge_program:
        set_edge_program(False)


_EDGE_ONLY_WORDS = ("chamfer", "tag")
# words that READ construction labels without being edge words -- gf.shell infers face softness
# where the body has no labels and refuses `ambiguous` there; in a program that runs the construct twins its body is
# labelled (geometry unchanged, labels only), so a program that refers to gf.shell runs them
_LABEL_READERS = ("shell",)
_NS_ATTRS = ("x", "ops", "v0", "gn", "sel", "tex")     # the namespace's non-word attributes (spec 4.1)
# a string that spells a gf edge word (code run from a string: eval / exec / compile)
_GF_EDGE_STR = re.compile(r"\b(?:gf|" + re.escape(_names.ROOT) + r")\s*\.\s*(?:chamfer|tag|fillet|sel)\b")


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return tuple(reversed(parts))
    return None


def edge_twin_reasons(text, fillet_native=False):
    """Why a program needs the attribute-adding construct twins (decided from the AST, not a regex):
    a NATIVE edge word reads construct attributes (roles, segment tags, smooth groups).  Reasons:
        'gf.chamfer' / 'gf.tag'           the native-only edge words (any reference, called or not)
        'gf.shell'                        a word that reads construction labels (_LABEL_READERS)
        'gf.sel.<name>'                   a selector other than sharp (fillet@v0's Bevel ANGLE); a bare `gf.sel`
                                          reference (aliased) counts too
        'gf.<word>(tag=)'                 a construct word whose registry params include tag, called with tag=
        'gf.fillet'                       only when the profile runs fillet natively (fillet_native)
        'gf (bare)'                       FAIL CLOSED: `gf` reached other than as the value of a
                                          `gf.<name>` attribute -- a bare / aliased / passed `gf` name read where it
                                          is not a function's own local (`g = gf; g.chamfer(...)`, `getattr(gf,
                                          'chamfer')`, `f(gf)`), an attribute named gf (`builtins.gf`), `from ...
                                          import gf` or any import of a geofunc_rt module, the string 'gf'
                                          (`globals()['gf']`, `getattr(builtins, 'gf')`), or a string that spells a
                                          gf edge word (`eval("gf.chamfer(...)")`): an edge word may run through it.
                                          Also `gf.<attr>` of the namespace whose attr is a dunder or
                                          neither a registry word nor x / ops / v0 / gn / sel / tex
                                          (`gf.__dict__['chamfer']`, `gf.__getattribute__('sel')`).  A function that
                                          binds its own gf (a pf text's variable `gf = min(...)`) reads that local,
                                          not the namespace; a MODULE-level binding counts only as _gf_module_binding
                                          says (unconditional, not reading gf, nothing called before it)
    `tag=` in any other call (gf.x.gn_apply(..., tag=...), dict(tag=...)) and a variable named tag are NOT reasons.
    Code assembled at run time from string pieces is not seen (the rule is a static over-approximation for every
    direct spelling).  A text that does not parse needs nothing (it fails before any construct runs)."""
    try:
        tree = ast.parse(text or "")
    except (SyntaxError, ValueError):
        return []
    tag_words = {w.name for w in R.WORDS.values() if any(p.name == "tag" for p in getattr(w, "params", ()))}
    parent = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parent[ch] = n
    out = set()
    local = _gf_local_scopes(tree)
    mod_bind = _gf_module_binding(tree)

    def reads_ns(name):
        """the Load `name` of gf resolves to the namespace (not a local of its function, not the module's own
        honoured binding)"""
        where = _gf_scope(name, parent, local)
        if where == "func":
            return mod_bind is None
        if where == "module":
            return mod_bind is None or name.lineno < mod_bind
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "gf" \
                and isinstance(n.value.ctx, ast.Load) and reads_ns(n.value):
            # the namespace reached through a dunder / a name that is no word (gf.__dict__[...],
            # gf.__getattribute__(...)): any edge word may run through it
            if n.attr.startswith("__") or not (n.attr in R.WORDS or n.attr in _NS_ATTRS):
                out.add("gf (bare)")
        if isinstance(n, ast.Attribute):
            d = _dotted(n)
            # judged at the outermost attribute of a gf.<...> chain
            if d is not None and d[0] == "gf" and len(d) >= 2 and not isinstance(parent.get(n), ast.Attribute):
                if d[1] in _EDGE_ONLY_WORDS + _LABEL_READERS and len(d) == 2:
                    out.add(f"gf.{d[1]}")
                elif d[1] == "sel":
                    if len(d) == 2 or d[2] != "sharp":
                        out.add("gf.sel" + (f".{d[2]}" if len(d) > 2 else ""))
                elif d[1] == "fillet" and len(d) == 2 and fillet_native:
                    out.add("gf.fillet")
        if isinstance(n, ast.Call):
            d = _dotted(n.func)
            if d is not None and len(d) == 2 and d[0] == "gf" and d[1] in tag_words \
                    and any(k.arg in ("tag", None) for k in n.keywords):      # tag= (or **kw that may hold it)
                out.add(f"gf.{d[1]}(tag=)")
        # fail closed: gf reached without a gf.<name> attribute chain
        if isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, ast.Load):
            p = parent.get(n)
            if not (isinstance(p, ast.Attribute) and p.value is n) and reads_ns(n):
                out.add("gf (bare)")
        elif isinstance(n, ast.Attribute) and n.attr == "gf":
            out.add("gf (bare)")
        elif isinstance(n, ast.alias) and ("gf" in n.name.split(".") or n.name.split(".")[0] == _names.ROOT):
            out.add("gf (bare)")                      # import gf / geofunc_rt.sel / pkg.gf.sel / from ... import gf
        elif isinstance(n, ast.ImportFrom) and ("gf" in (n.module or "").split(".")
                                                or (n.module or "").split(".")[0] == _names.ROOT):
            out.add("gf (bare)")                      # from geofunc_rt import edge_ops / from pkg.gf import sel
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and (
                n.value == "gf" or _GF_EDGE_STR.search(n.value)
                # a string naming the runtime package root or a module below it
                or n.value == _names.ROOT or n.value.startswith(_names.ROOT + ".")):
            out.add("gf (bare)")
    return sorted(out)


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _gf_local_scopes(tree):
    """ids of the functions / lambdas that bind the name gf LOCALLY (a parameter, an assignment / for / with / except
    / import-as target, a nested def or class named gf; no `global gf` / `nonlocal gf`): by Python's scoping every gf
    in such a function is that local -- a pf text's own variable named gf is not the namespace.  Comprehension
    targets do not count for the function (they bind only inside the comprehension: _gf_local_at)."""
    out = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, _SCOPES):
            continue
        a = fn.args
        bound = "gf" in {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if x} | \
            {x.arg for x in (a.vararg, a.kwarg) if x is not None}
        declared = False
        stack = [fn.body] if isinstance(fn, ast.Lambda) else list(fn.body)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound = bound or n.name == "gf"
                stack.extend(n.decorator_list)                # evaluated in this scope; the body is another scope
                continue
            if isinstance(n, ast.Lambda):
                continue
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                stack.extend(g.iter for g in n.generators)    # only the first iterable runs in this scope (approx.)
                continue
            if isinstance(n, (ast.Global, ast.Nonlocal)) and "gf" in n.names:
                declared = True
            elif isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, (ast.Store, ast.Del)):
                bound = True
            elif isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) == "gf":
                bound = True
            elif isinstance(n, ast.ExceptHandler) and n.name == "gf":
                bound = True
            stack.extend(ast.iter_child_nodes(n))
        if bound and not declared:
            out.add(id(fn))
    return out


def _gf_scope(n, parent, local):
    """where the Name node n's gf resolves: 'local' (a comprehension on the way up binds gf as a target, or the
    innermost enclosing function binds gf: _gf_local_scopes), 'func' (inside a function that does not: a global /
    builtin lookup at call time) or 'module' (module-level code).  A comprehension that does not bind gf reads the
    enclosing scope's gf (Python 3 scoping)"""
    p = parent.get(n)
    while p is not None and not isinstance(p, _SCOPES):
        if isinstance(p, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                isinstance(t, ast.Name) and t.id == "gf" for g in p.generators for t in ast.walk(g.target)):
            return "local"
        p = parent.get(p)
    if p is None:
        return "module"
    return "local" if id(p) in local else "func"


def _program_names(tree):
    """names that may hold program code: every def / class name and every name the text stores anywhere"""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


def _calls_program(nodes, prog):
    """the code in `nodes`, run at module level, may call program code (which may read the builtin namespace): a call
    of a program-defined name or of a callee that is no plain name / attribute chain (`(lambda: gf)()`,
    `getattr(o, n)()`), or a decorator that is one -- function and lambda bodies excluded (they do not run there),
    decorators, default values, class bases and class bodies included"""
    stack = [x for x in nodes if x is not None]
    while stack:
        x = stack.pop()
        if isinstance(x, ast.Call):
            d = _dotted(x.func)
            if d is not None:
                if d[0] in prog:
                    return True
            else:
                root = x.func
                while isinstance(root, ast.Attribute):
                    root = root.value
                # a method of a call's result (`Vector(...).normalized()`) is judged by that inner call (walked
                # below); any other callee that is no name / attribute chain (`(lambda: gf)()`, `getattr(o, n)()`,
                # `objs[0].m()`) may be program code
                if not (isinstance(x.func, ast.Attribute) and isinstance(root, ast.Call)):
                    return True
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in x.decorator_list:
                dd = _dotted(dec)
                if (dd is None and not isinstance(dec, ast.Call)) or (dd is not None and dd[0] in prog):
                    return True
            stack.extend(x.decorator_list)
            if isinstance(x, ast.ClassDef):
                stack.extend(x.bases + [k.value for k in x.keywords] + list(x.body))
            else:
                stack.extend([v for v in x.args.defaults + x.args.kw_defaults if v is not None])
            continue
        if isinstance(x, ast.Lambda):
            stack.extend([v for v in x.args.defaults + x.args.kw_defaults if v is not None])
            continue
        stack.extend(ast.iter_child_nodes(x))
    return False


def _reads_gf(nodes):
    return any(isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, ast.Load)
               for x in nodes if x is not None for n in ast.walk(x))


def _binding_parts(st):
    """(binds gf unconditionally, the expressions that make the value, the code that runs to make it) for a
    top-level statement: `gf = <expr>` (a plain or unpacking target), `gf: T = <expr>`, `def gf(...)` / `class gf`
    (decorators -- applied, i.e. called --, defaults, bases, the class body), `import ... as gf`; (False, None, None)
    otherwise"""
    if isinstance(st, ast.Assign):
        if any(isinstance(t, ast.Name) and t.id == "gf" for tg in st.targets for t in ast.walk(tg)):
            return True, [st.value], [st.value]
    elif isinstance(st, ast.AnnAssign):
        if isinstance(st.target, ast.Name) and st.target.id == "gf" and st.value is not None:
            return True, [st.value], [st.value]
    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if st.name == "gf":
            a = st.args
            return True, st.decorator_list + a.defaults + [v for v in a.kw_defaults if v is not None], [st]
    elif isinstance(st, ast.ClassDef):
        if st.name == "gf":
            return True, st.decorator_list + st.bases + [k.value for k in st.keywords] + list(st.body), [st]
    elif isinstance(st, (ast.Import, ast.ImportFrom)):
        if any((a.asname or a.name.split(".")[0]) == "gf" for a in st.names):
            return True, [], []
    return False, None, None


def _gf_module_binding(tree):
    """the line from which the program's OWN module-level gf shadows the builtin namespace for every function body and every later module-level read, or None (FAIL CLOSED: the namespace may be reached)."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == "gf" and isinstance(n.ctx, ast.Del):
            return None
        if isinstance(n, (ast.Global, ast.Nonlocal)) and "gf" in n.names:
            return None
    prog = _program_names(tree)
    called = False
    for st in getattr(tree, "body", []):
        binds, value, runs = _binding_parts(st)
        if binds and not called and not _reads_gf(value) and not _calls_program(runs, prog - {"gf"}):
            return st.lineno
        called = called or _calls_program([st], prog)
    return None


def program_stats():
    s = STATE.recorder.summary()
    ev = {}
    for op, kind, _d in STATE.recorder.events:
        ev[f"{op}:{kind}"] = ev.get(f"{op}:{kind}", 0) + 1
    s["events"] = ev
    s["events_dropped"] = STATE.recorder.dropped          # events past the recorder's cap (counted only)
    s["profile"] = STATE.profile_name
    if _GEN_DEEP["bound"]:
        s["gn_deep"] = {"rebound": _GEN_DEEP["rebound"], "table": _GEN_DEEP["table"]}
    s["edge_program"] = STATE.edge_program
    if STATE.edge_reasons:
        s["edge_reasons"] = list(STATE.edge_reasons)
    mc = sys.modules.get(_names.mod("mc"))             # calls that needed the curve add-on (geofunc-extra-objects)
    if mc is not None and getattr(mc, "ADDON_STATE", {}).get("calls"):
        s["addon_calls"] = mc.ADDON_STATE["calls"]
    return s
