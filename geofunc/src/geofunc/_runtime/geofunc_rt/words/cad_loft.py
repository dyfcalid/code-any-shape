"""GeoFunc CAD coverage words, native v1: loft (CAD mode: OCC section resampling) and solid(draft=) (spec
spec 5.3 `loft` / `solid`, 6.1, 8.1, 8.4,
10 rule 3).

Module level: stdlib + numpy (Blender's bundled Python); bpy / mathutils / procfunc / the pf and gf
runtime modules are imported lazily inside the Blender-side functions, so the geometry core (everything above
"Blender side") also runs in the conda env, where OCC probes compare it with
OpenCASCADE itself.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from .. import registry as _R

VERSION = "gf_cad_loft-2026-10-21a"
#                                       query.canon_exit (THE exit order of every island word); before: 19f
PERCENT = 0.1                 # BRepFill_CompatibleWires::myPercent (Init)
CONFUSION = 1e-7              # Precision::Confusion (OCC length tolerance)
PCONFUSION = 1e-9             # Precision::PConfusion (parameter tolerance)
ANGULAR = 1e-12               # Precision::Angular
VTOL = 1e-7                   # BRep_Tool::Tolerance of a vertex (CadQuery's default)
WELD = _R.WELD
LOFT_TOL = 2.5e-5             # mesh deviation from the exact surface, x the result's bbox diagonal (a quarter of the
#                               spec 10 rule 3 line 1e-4; 5e-5 measured up to 1.4e-4 on twisted random lofts)
MAX_DIV = 64                  # rows / columns cap per twisted cell family
CIRC_FIT_REL = 1e-6           # co-circular piece test (edge_ops.segment_kind's rule)
FLOAT_POS = 2e-6
PLANE_TOL = 1e-6              # section planarity, x the section's size
DRAFT_MAX_ROWS = 64
DRAFT_JOINS = ("round", "miter")   # solid(draft=, join=): offset2d's join values
TIE_REL = 1e-9                # a polar hit this close (x the piece range) to the 10 % snap threshold, or two
#                               ComputeOrigin choices whose summed distances agree this closely (x the sum): refused
PREC_REL = 4e-7               # the coordinate precision of the word's sections, x S = the largest coordinate magnitude
#                               of the loft's sections: loft@v1 reads GN sections back from the
#                               realised float32 mesh (Transform Geometry / Curve Circle / Curve to Mesh in float32, the
#                               circle fit of _spline_piece) -- measured <= 2.43e-7 x S on 1,950 seeded sections;
#                               4e-7 = 1.65 x that maximum (1e-6 refused 16 of 589 probe lofts that OCC and the word
#                               agree on).  Every DISCRETE
#                               decision of the matching (ComputeOrigin's minimum, the polar 10 % snap, which hit of a
#                               polar ray, C1 junctions, parallel planes) is taken only where noise of this size cannot
#                               change the RESULT, else refused (`tie`); the same bands apply to float64 inputs, so the
#                               censuses / probes see the word's refusal set
NA_AXIS = 1e-7
#                               = -4.4e-8 in float32; a z-only rotation keeps the normal exact); SecPrec
MAX_CELLS = 1 << 21           # mesh cells (quads) of ONE loft / drafted solid, about 2 M vertices: a loft whose
#                               tolerance needs more refuses `size` BEFORE anything of that size is allocated (an
#                               unbounded twisted-strip refinement asked numpy for 6.7 M-cell arrays)
SMOOTH_PRES3D = 1e-6          # 19e / 19f: OCC's smooth loft through n >= 5 sections is an APPROXIMATION
SMOOTH_EXACT_PREC = 3.0       # 19e (16) / 19f (3): the residual noise of a fit to REALISED sections, x the sections'
#                               precision (SecPrec.P): the end-constrained least squares amplifies the per-coordinate
#                               noise (<= 2.43e-7 x S = P / 1.65) by ||I - B M||_inf <= 2.53 (n <= 40, every m) x sqrt(3)
#                               -> <= 2.66 P.  A residual within it is taken as an EXACT fit (the sections lie on an
#                               m-pole spline: OCC takes it at any scale); above it OCC's rule on the input values
#                               (SMOOTH_PRES3D) with this as the noise.  19e's 16 P (6.4e-6 at unit size, above pres3d)
#                               took fits whose residual OCC rejects on the same values (window 1e-6 .. 6.4e-6)
SMOOTH_CHOICE_REL = LOFT_TOL  # 19f: `approx` refuses only when a candidate (a fit OCC may keep at the input's precision)
#                               lies more than this x the loft's diagonal from the built surface between the sections;
#                               within it, whichever OCC took, the word is within 2 LOFT_TOL of it
MAX_PIECES = 1024             # pieces of one section (the polar method is quadratic in them: 560 pieces 15 s)


class Refused(ValueError):
    """A gf word refused an input it cannot reproduce within the probe line (spec 5.6 / 8.4: refuse rather than
    approximate).  `note` = the row note an emitter writes (refuse:<word>(<reason>))."""

    def __init__(self, word, reason, detail=""):
        self.word, self.reason, self.note = word, reason, f"refuse:{word}({reason})"
        super().__init__(f"gf.{word}: {self.note}" + (f": {detail}" if detail else ""))


def _refuse(reason, detail="", word="loft"):
    raise Refused(word, reason, detail)


# ===================================================================================================== geometry core
class Vx:
    """an OCC vertex (identity matters: TopoDS IsSame)"""
    __slots__ = ("p", "n")
    _count = [0]

    def __init__(self, p):
        self.p = np.asarray(p, dtype=np.float64)
        Vx._count[0] += 1
        self.n = Vx._count[0]

    def __repr__(self):
        return f"V{self.n}"


class Curve:
    """an underlying curve: a line o + t d (|d| = 1, t = length) or a circle c + r (cos t ex + sin t ey)"""
    __slots__ = ("kind", "o", "d", "c", "r", "ex", "ey", "samples", "tag")

    def __init__(self, kind, o=None, d=None, c=None, r=None, ex=None, ey=None, samples=(), tag=0):
        self.kind, self.o, self.d, self.c, self.r, self.ex, self.ey = kind, o, d, c, r, ex, ey
        self.samples = np.asarray(samples, dtype=np.float64)       # realised interior parameters (circles)
        self.tag = int(tag)

    def value(self, t):
        t = np.asarray(t, dtype=np.float64)
        if self.kind == "line":
            return self.o + t[..., None] * self.d
        return self.c + self.r * (np.cos(t)[..., None] * self.ex + np.sin(t)[..., None] * self.ey)

    def deriv(self, t):
        if self.kind == "line":
            return self.d.copy()
        return self.r * (-math.sin(t) * self.ex + math.cos(t) * self.ey)

    @property
    def normal(self):
        return np.cross(self.ex, self.ey) if self.kind == "circle" else None


class Piece:
    """an OCC edge: curve + parameter range [f, l] (f < l) + its stored vertices (vf at f, vl at l) + orientation
    (+1 FORWARD: traversed f -> l; -1 REVERSED)"""
    __slots__ = ("curve", "f", "l", "vf", "vl", "ori", "src")

    def __init__(self, curve, f, l, vf, vl, ori=1, src=0):
        self.curve, self.f, self.l, self.vf, self.vl, self.ori, self.src = curve, float(f), float(l), vf, vl, ori, src

    def first(self):            # TopExp::Vertices(E, V1, V2, CumOri=True)
        return (self.vf, self.vl) if self.ori > 0 else (self.vl, self.vf)

    def reversed(self):
        return Piece(self.curve, self.f, self.l, self.vf, self.vl, -self.ori, self.src)

    def param_at_fraction(self, s):
        """the curve parameter at traversal fraction s in [0, 1]"""
        s = np.asarray(s, dtype=np.float64)
        return self.f + s * (self.l - self.f) if self.ori > 0 else self.l - s * (self.l - self.f)

    def point(self, s):
        return self.curve.value(self.param_at_fraction(s))

    def closed(self):
        return self.vf is self.vl

    def __repr__(self):
        a, b = self.first()
        return f"<{self.curve.kind} {a}->{b} [{self.f:.4g},{self.l:.4g}]{'+' if self.ori > 0 else '-'}>"


def seq_of_vertices(W):
    """SeqOfVertices: TopExp_Explorer(W, VERTEX) -- every piece's stored vertices in iterator order, deduplicated
    (by identity: linear in the piece count)"""
    out, seen = [], set()
    for p in W:
        for v in (p.vf, p.vl):
            if id(v) not in seen:
                seen.add(id(v))
                out.append(v)
    return out


def wire_explore(W):
    """BRepTools_WireExplorer on a closed wire: [(piece, current vertex)] by connectivity from the iterator's first
    piece (its oriented first vertex)"""
    if not W:
        return []
    by_first = {}
    for p in W:
        by_first.setdefault(id(p.first()[0]), []).append(p)
    out, used = [], set()
    p = W[0]
    while p is not None and id(p) not in used:
        used.add(id(p))
        out.append((p, p.first()[0]))
        nxt = None
        for q in by_first.get(id(p.first()[1]), []):
            if id(q) not in used:
                nxt = q
                break
        p = nxt
    return out


def _arc_centroid(p):
    c = p.curve
    a, b = p.f, p.l
    h = 0.5 * (b - a)
    m = 0.5 * (a + b)
    k = math.sin(h) / h if h > 1e-12 else 1.0
    return c.c + c.r * k * (math.cos(m) * c.ex + math.sin(m) * c.ey)


def piece_length(p):
    return (p.l - p.f) * (1.0 if p.curve.kind == "line" else p.curve.r)


def plane_of_wire(W):
    """PlaneOfWire: (barycentre, unit normal).  A lone closed circle -> its centre; else BRepGProp::LinearProperties'
    centre of mass (length-weighted).  Normal: the least-squares plane of the wire's sampled points (sign: the
    wire's traversal turns counter-clockwise about it)."""
    if len(W) == 1 and W[0].curve.kind == "circle" and W[0].closed():
        bary = W[0].curve.c.copy()
    else:
        tot, acc = 0.0, np.zeros(3)
        for p in W:
            L = piece_length(p)
            cen = 0.5 * (p.curve.value(p.f) + p.curve.value(p.l)) if p.curve.kind == "line" else _arc_centroid(p)
            acc += L * cen
            tot += L
        bary = acc / max(tot, 1e-300)
    pts = loop_points(W, dense=True)
    n = newell_normal(pts)
    return bary, n


def newell_normal(pts):
    P = np.asarray(pts, dtype=np.float64)
    Q = np.roll(P, -1, axis=0)
    n = np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                  np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                  np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])
    L = np.linalg.norm(n)
    if L < 1e-300:
        return np.array([0.0, 0.0, 1.0])
    return n / L


def loop_points(W, dense=False):
    """the wire's points in traversal order (each piece from its first vertex; arcs at their samples, or 16 points
    per piece when dense)"""
    out = []
    fr = np.linspace(0.0, 1.0, 16 if dense else 1, endpoint=False)
    for p, _v in wire_explore(W):
        if p.curve.kind == "line":
            out.append(p.point(0.0)[None])
        else:
            out.append(np.asarray(p.point(fr)).reshape(-1, 3))
    return np.concatenate(out).reshape(-1, 3) if out else np.zeros((0, 3))


def _is_parallel(a, b, tol):
    """gp_Vec::IsParallel(other, AngularTolerance): angle (or pi - angle) <= tol"""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    c = float(np.dot(a, b) / (na * nb))
    ang = math.acos(max(-1.0, min(1.0, c)))
    return ang <= tol or math.pi - ang <= tol


def _angle_with_ref(a, b, ref):
    """gp_Vec::AngleWithRef: signed angle a -> b, positive about ref"""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    ang = math.atan2(s, float(np.dot(a, b)))
    if float(np.dot(c, ref)) < 0:
        ang = -ang
    return ang


def _rotate(p, origin, axis, ang):
    k = axis / np.linalg.norm(axis)
    v = p - origin
    return origin + v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * float(np.dot(k, v)) * (1 - math.cos(ang))


def transform(with_rotation, P, pos1, ax1, pos2, ax2):
    """BRepFill_CompatibleWires.cxx static Transform: carry P from plane 1 into plane 2"""
    Pnew = P + (pos2 - pos1)
    axe1, axe2 = ax1.copy(), ax2.copy()
    if not _is_parallel(axe1, axe2, 1.0e-4):
        vtrans = pos2 - pos1
        sign = 1.0
        alpha = float(np.dot(vtrans, axe1))
        beta = float(np.dot(vtrans, axe2))
        if alpha < -1.0e-7:
            axe1 = -axe1
        if beta < 1.0e-7:
            axe2 = -axe2
        norm2 = np.cross(axe1, axe2)
        vsign = float(np.dot(vtrans, axe1)) * axe2 - float(np.dot(vtrans, axe2)) * axe1
        alpha = float(np.dot(vsign, axe1))
        beta = float(np.dot(vsign, axe2))
        pasnul = abs(alpha) > 1.0e-4 and abs(beta) > 1.0e-4
        if alpha * beta > 0.0 and pasnul:
            sign = -1.0
        ang = _angle_with_ref(axe1, axe2, norm2)
        if not with_rotation:
            if ang > math.pi / 2:
                ang -= math.pi
            if ang < -math.pi / 2:
                ang += math.pi
        ang *= sign
        Pnew = _rotate(Pnew, pos2, norm2, ang)
    return Pnew


# ------------------------------------------------------------------------- decisions at the sections' precision
def _prec_of(wires):
    """the sections' precision (per section since 19d): a SecPrec"""
    return SecPrec(wires)


class SecPrec:
    """The precision the word knows each section to (PER SECTION since VERSION 19d)."""

    def __init__(self, wires, prec=None):
        n = len(wires)
        self.size = [max(_wire_bbox_diag(w), 1e-300) for w in wires]
        if prec is not None:
            pr = max(float(prec), 0.0)
            self.P, self.p = [pr] * n, [pr] * n
            self.na = [2.0 * pr / s for s in self.size]
            self.axis = [None] * n
        else:
            self.P, self.p, self.na, self.axis = [], [], [], []
            for w, sz in zip(wires, self.size):
                D = loop_points(w, dense=True)
                A = np.abs(D).max(0) if len(D) else np.zeros(3)
                ptp = (D.max(0) - D.min(0)) if len(D) else np.zeros(3)
                Pi = PREC_REL * max(float(A.max()), 1e-300)
                k = int(np.argmin(ptp))
                if float(ptp[k]) <= Pi:
                    keep = [j for j in range(3) if j != k]
                    self.p.append(PREC_REL * max(float(A[keep].max()), 1e-300))
                    self.na.append(NA_AXIS + 2.0 * float(ptp[k]) / sz)
                    self.axis.append(k)
                else:
                    self.p.append(Pi)
                    self.na.append(2.0 * Pi / sz)
                    self.axis.append(None)
                self.P.append(Pi)
        self.on = any(x > 0 for x in self.P)

    def __float__(self):
        return float(max(self.p)) if self.p else 0.0

    @staticmethod
    def of(wires, prec):
        return prec if isinstance(prec, SecPrec) else SecPrec(wires, prec)


def _band(x, thr, noise, what):
    """a discrete decision x > thr taken on values known to +- noise: refused (`tie`) when noise could flip it"""
    if noise > 0 and abs(x - thr) <= noise:
        _refuse("tie", f"{what}: {x:.6g} vs the threshold {thr:.6g} within the sections' precision {noise:.3g} "
                       f"(PREC_REL): the decision would be float noise")
    return x > thr


def transform_bands(pos1, ax1, pos2, ax2, Pp, nap):
    """Transform's discrete decisions for one section pair (planes parallel within 1e-4 rad; the axis flips at
    -+1e-7; the sign test at 1e-4) taken at the sections' precision: refused (`tie`) inside the noise band.  Pp = the
    two sections' coordinate precisions summed (P[i] + P[j]), nap = their normals' angular precisions summed
    (na[i] + na[j]; 19d: per section, an axis-planar normal is exact to NA_AXIS)"""
    a1, a2 = ax1 / np.linalg.norm(ax1), ax2 / np.linalg.norm(ax2)
    ang = math.acos(max(-1.0, min(1.0, float(np.dot(a1, a2)))))
    if not (_band(ang, 1.0e-4, 2 * nap, "parallel section planes") and
            _band(math.pi - ang, 1.0e-4, 2 * nap, "parallel section planes")):
        return
    vt = pos2 - pos1
    nv = Pp + float(np.linalg.norm(vt)) * 2 * nap
    alpha = float(np.dot(vt, a1))
    beta = float(np.dot(vt, a2))
    _band(alpha, -1.0e-7, nv, "Transform's axis flip")
    _band(beta, 1.0e-7, nv, "Transform's axis flip")
    if alpha < -1.0e-7:
        a1 = -a1
    if beta < 1.0e-7:
        a2 = -a2
    vs = float(np.dot(vt, a1)) * a2 - float(np.dot(vt, a2)) * a1
    _band(abs(float(np.dot(vs, a1))), 1.0e-4, 3 * nv, "Transform's sign test")
    _band(abs(float(np.dot(vs, a2))), 1.0e-4, 3 * nv, "Transform's sign test")


# ------------------------------------------------------------------------- ray / wire intersection (BRepExtrema)
def _closest_seg_seg(P1, d, L, Qa, e, M):
    """closest points of S(s) = P1 + s d (s in [0, L]) and Q(u) = Qa + u e (u in [0, M]); d, e unit -> (dist, s, u)"""
    r = P1 - Qa
    b = float(np.dot(d, e))
    c = float(np.dot(d, r))
    f = float(np.dot(e, r))
    den = 1.0 - b * b
    if den > 1e-14:
        s = min(max((b * f - c) / den, 0.0), L)
    else:
        s = 0.0
    u = b * s + f
    if u < 0.0:
        u = 0.0
        s = min(max(-c, 0.0), L)
    elif u > M:
        u = M
        s = min(max(b * M - c, 0.0), L)
    return float(np.linalg.norm(P1 + s * d - (Qa + u * e))), s, u


def _dist_to_seg(X, P1, d, L):
    s = min(max(float(np.dot(X - P1, d)), 0.0), L)
    return float(np.linalg.norm(X - (P1 + s * d)))


def _arc_samples(p, P1, d, L):
    """the arc piece's dense samples for _arc_minima: (theta, distance to the segment S) -- the same numbers as
    _dist_to_seg per sample (numpy, one pass)"""
    c = p.curve
    n = max(32, int(math.ceil((p.l - p.f) / (2 * math.pi) * 512)))
    th = np.linspace(p.f, p.l, n + 1)
    X = c.value(th)
    Y = X - P1
    s_ = np.minimum(np.maximum(Y[:, 0] * d[0] + Y[:, 1] * d[1] + Y[:, 2] * d[2], 0.0), L)
    D = np.linalg.norm(X - (P1 + s_[:, None] * d), axis=1)
    return th, D


def _arc_minima(p, P1, d, L, samples=None, cut=None):
    """local minima of the distance from the arc piece p to the segment S -> [(dist, theta)] (dense samples + golden
    refinement; an in-plane crossing is found exactly: the sampled function is refined to 1e-14 rad).  cut: refine
    only the brackets whose minimum CAN be <= cut (sampled value - r x sample step / 2 <= cut: the distance is
    r-Lipschitz in theta); the others are left out (the caller drops every minimum above cut anyway)"""
    c = p.curve
    th, D = samples if samples is not None else _arc_samples(p, P1, d, L)
    n = len(th) - 1
    lip = float(c.r) * float(th[1] - th[0]) * 0.5 * 1.000001
    out = []
    g = lambda t: _dist_to_seg(c.value(t), P1, d, L)  # noqa: E731
    Dl = np.concatenate([[np.inf], D[:-1]])
    Dh = np.concatenate([D[1:], [np.inf]])
    for i in np.nonzero((D <= Dl) & (D <= Dh))[0].tolist():     # the sampled local minima, in order
        if cut is not None and float(D[i]) - lip > cut:
            continue
        a_, b_ = th[max(i - 1, 0)], th[min(i + 1, n)]
        gr = (math.sqrt(5) - 1) / 2
        x1, x2 = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
        f1, f2 = g(x1), g(x2)
        for _ in range(90):
            if f1 <= f2:
                b_, x2, f2 = x2, x1, f1
                x1 = b_ - gr * (b_ - a_)
                f1 = g(x1)
            else:
                a_, x1, f1 = x1, x2, f2
                x2 = a_ + gr * (b_ - a_)
                f2 = g(x2)
            if b_ - a_ < 1e-15:
                break
        t = 0.5 * (a_ + b_)
        out.append((g(t), t))
    return out


def _sin_to(p, t, d):
    """|sin| of the angle between the unit direction d and piece p's tangent at parameter t"""
    c = p.curve
    tg = c.d if c.kind == "line" else c.deriv(float(t)) / max(float(c.r), 1e-300)
    return float(np.linalg.norm(np.cross(d, tg)))


def _ray_hits(P1, P2, W, diag, sig=0.0, prec=0.0, turn=None):
    """the solutions BRepExtrema_DistShapeShape(ray edge [P1, P1 + diag * dir], W) keeps, in its order: the wire's
    vertices at the minimum distance (EV, support vertex) first, then piece points at it (EE, support edge,
    parameter) that do not repeat a vertex solution (TRI_SOLUTION); the minimum is 0 when the carried ray crosses the
    section (the common case), positive when Transform leaves it off the section's plane (tilted sections).
    -> (solutions, ambiguous).  sig = 0: OCC's rule on exact values (a solution within 1e-7 of the minimum distance,
    a piece point within 1e-7 of a vertex solution repeats it), ambiguous = [].  sig > 0 (the ray's lateral
    uncertainty at the section): the same rule for the certain solutions; a candidate within the
    noise of its distance difference beyond the 1e-7 membership threshold (4 prec + its separation from the nearest
    candidate x the ray's angular uncertainty `turn`; None: sig / |P2 - P1| as 19c), or a piece point within 3 sig /
    sin of a vertex candidate (it may repeat that vertex), is AMBIGUOUS -- the caller refuses only when one of them would change the outcome
    (edge_intersect_on_wire)"""
    d = P2 - P1
    L = np.linalg.norm(d)
    if L <= 0:
        return [], []
    d = d / L
    eps = CONFUSION
    cand_v, cand_e = [], []
    for v in seq_of_vertices(W):
        cand_v.append((_dist_to_seg(v.p, P1, d, diag), ("vertex", v, None, v.p)))
    arcs = []
    for p in W:
        c = p.curve
        if c.kind == "line":
            Qa = c.value(p.f)
            dist, _s, u = _closest_seg_seg(P1, d, diag, Qa, c.d, p.l - p.f)
            t = p.f + u
            cand_e.append((dist, ("edge", p, t, c.value(t))))
        else:
            arcs.append((p, _arc_samples(p, P1, d, diag)))
    # an upper bound of the minimum distance (every sampled arc point is a real distance): arc minima that cannot
    # come within eps (+ the ambiguity band) of it are never kept below, so they are not refined (same solutions,
    # linear time per ray)
    ub = min([x[0] for x in cand_v + cand_e] + [float(sm[1].min()) for _p, sm in arcs] + [np.inf])
    for p, sm in arcs:
        c = p.curve
        for dist, t in _arc_minima(p, P1, d, diag, samples=sm, cut=ub + 2 * eps + 4 * sig):
            cand_e.append((dist, ("edge", p, t, c.value(t))))
    allc = cand_v + cand_e
    if not allc:
        return [], []
    dmin = min(x[0] for x in allc)

    x_min = min(allc, key=lambda x: x[0])[1][3]

    def member(dist, q):                  # 1 certain, 0 ambiguous, -1 not a solution
        if dist <= dmin + eps:
            return 1
        # the noise of dist - dmin: both ends' positions (4 prec) + the ray's turn over their separation (sig / L)
        tn = sig / L if turn is None else turn
        band_m = 4.0 * prec + float(np.linalg.norm(q - x_min)) * tn if sig > 0 else 0.0
        return 0 if sig > 0 and dist <= dmin + eps + band_m else -1
    vm = [(member(x[0], x[1][3]), x[1]) for x in cand_v]
    out = [v for m, v in vm if m == 1]
    amb = [v for m, v in vm if m == 0]
    all_v = [o[3] for o in out + amb]
    for dist, sol in cand_e:
        m = member(dist, sol[3])
        if m < 0:
            continue
        if any(mv >= m and float(np.linalg.norm(sol[3] - v[3])) <= CONFUSION for mv, v in vm):
            continue                                  # TRI_SOLUTION: it repeats a vertex that is a solution whenever
            #                                           it is one
        if sig > 0:
            rep = CONFUSION + 3.0 * sig / max(_sin_to(sol[1], sol[2], d), 1e-3)
            if any(float(np.linalg.norm(sol[3] - q)) <= rep for q in all_v):
                m = 0                                 # it may repeat a vertex candidate
        (out if m == 1 else amb).append(sol)
    return out, amb


def _wire_bbox_diag(W):
    pts = loop_points(W, dense=True)
    return float(np.linalg.norm(pts.max(0) - pts.min(0)))


def _search_root(v, mp):
    """SearchRoot: the key whose list holds v (dict insertion order; >1 keys = ambiguous; Vx has no __eq__, so `in`
    is identity)"""
    found = [k for k, (kv, lst) in mp.items() if v in lst]
    if len(found) > 1:
        _refuse("ambiguous", "a section vertex answers two vertices of the next section")
    return mp[found[0]][0] if found else None


def _search_vertex(lst, W):
    ids = {id(u) for u in lst}
    for v in seq_of_vertices(W):
        if id(v) in ids:
            return v
    return None


def _trim(E, t, so):
    """TrimEdge with one cut value: the two pieces (in wire order) and the new vertex"""
    vn = Vx(E.curve.value(t))
    if so:
        a = Piece(E.curve, E.f, t, E.vf, vn, E.ori, E.src)
        b = Piece(E.curve, t, E.l, vn, E.vl, E.ori, E.src)
        return [a, b], vn
    a = Piece(E.curve, t, E.l, vn, E.vl, E.ori, E.src)
    b = Piece(E.curve, E.f, t, E.vf, vn, E.ori, E.src)
    return [a, b], vn


def edge_intersect_on_wire(P1, P2, percent, mp, W, prec=0.0):
    """EdgeIntersectOnWire -> (new_vertex: bool, Vsol, new wire).  prec > 0: the decisions at the sections'
    precision: prec = (pt, ps, nrot) -- the target section W's in-plane precision, the carried
    (source) section's, the rotation Transform applies (0: parallel planes, a pure translation; else its angular
    precision) -- or one number for both (nrot 0).  P1 = W's barycentre (pt off: the ray SHIFTS), P2 - P1 = the
    source vertex's offset from its own barycentre carried along (2 ps off: the ray TURNS by turn = 11 ps / |P2 - P1|
    + 2 nrot; 19d: 19c's prec (2 + 9 rho) / |P2 - P1| mixed the shift into the turn, which exploded for a tiny source
    section carried next to a large target's barycentre); the ray's lateral uncertainty at the section sig = 2 pt +
    reach x turn (reach = the section's reach from P1; = 19c's prec (2 + 9 rho) x <= 11 / 9 for one precision);
    a hit parameter's uncertainty 2 (sig / sin + 1.2 pt) / speed (speed 1 on a line, r on an arc).  Every solution
    that could be the one nearest to P2 under that noise (the nearest certain solution, and certain or ambiguous ones
    whose distance to P2 is within both solutions' uncertainty of it: 2 prec for a vertex, sig / sin + prec for a
    piece point) is carried through OCC's snap / cut rule; the word refuses (`tie`) only when they
    lead to different outcomes (a different section vertex, or cuts on different pieces / more than noise apart);
    prec = 0: OCC's rule on exact values (the first nearest solution)"""
    diag = _wire_bbox_diag(W)
    if isinstance(prec, (tuple, list)):
        pt, ps, nrot = (float(x) for x in prec)
    else:
        pt = ps = float(prec)
        nrot = 0.0
    prec = pt
    sig, turn = 0.0, None
    d12 = P2 - P1
    L12 = float(np.linalg.norm(d12))
    if (pt > 0 or ps > 0) and L12 > 0:
        reach = float(np.linalg.norm(loop_points(W, dense=True) - P1, axis=1).max())
        turn = 11.0 * ps / L12 + 2.0 * nrot
        sig = 2.0 * pt + reach * turn
    sols, amb = _ray_hits(P1, P2, W, diag, sig, pt, turn)
    if not sols and not amb:
        _refuse("ray_miss", "the polar ray from a section's barycentre misses the next section")
    best, bd = None, None
    for s_ in (sols or amb):                         # OCC: the first solution strictly nearest to P2 (every candidate
        #                                              ambiguous -- a hit next to a vertex: the nearest of them)
        dist = float(np.linalg.norm(P2 - s_[3]))
        if best is None or bd > dist:
            best, bd = s_, dist
    plaus = [best]
    if sig > 0:
        def unc(s_):                                 # how far noise can move a solution's distance to P2
            if s_[0] == "vertex":
                return 2.0 * prec
            return sig / max(_sin_to(s_[1], s_[2], d12 / L12), 0.05) + prec
        ub_ = unc(best)
        plaus += [s_ for s_ in sols + amb
                  if s_ is not best and float(np.linalg.norm(P2 - s_[3])) <= bd + ub_ + unc(s_)]

    def outcome(sol):
        """OCC's rule for one solution: ("v", vertex) | ("cut", piece, t, point) | ("refuse", reason, note)"""
        kind, obj, t, q = sol
        if kind == "vertex":
            return ("v", obj)
        E = obj
        tol = max(PCONFUSION, percent * abs(E.l - E.f))
        mt = 0.0
        if sig > 0:
            speed = 1.0 if E.curve.kind == "line" else float(E.curve.r)
            mt = 2.0 * (sig / max(_sin_to(E, t, d12 / L12), 1e-3) + 1.2 * prec) / max(speed, 1e-300)
        # OCC: |f - t| < tol -> the start vertex, else |l - t| < tol -> the end vertex, a vertex already matched ->
        # a cut.  A comparison inside the band (TIE_REL x range on exact values, mt at the sections' precision) counts
        # only when its flip changes the OUTCOME (a 10 % test next to an already-matched vertex decides nothing)
        band = max(TIE_REL * abs(E.l - E.f), mt)
        dd_f, dd_l = abs(E.f - t), abs(E.l - t)
        free = {}

        def is_free(v):                              # SearchRoot only for a vertex an outcome snaps to (as OCC)
            if id(v) not in free:
                free[id(v)] = _search_root(v, mp) is None
            return free[id(v)]

        def snap(c1, c2):
            if c1:
                return "f" if is_free(E.vf) else "cut"
            if c2:
                return "l" if is_free(E.vl) else "cut"
            return "cut"
        c1s = (True, False) if abs(dd_f - tol) <= band else (dd_f < tol,)
        c2s = (True, False) if abs(dd_l - tol) <= band else (dd_l < tol,)
        outs = {snap(a, b) for a in c1s for b in c2s}
        if len(outs) > 1:
            return ("refuse", "tie", "a polar hit lies at the 10 % snap threshold of a vertex it may snap to (OCC "
                                     "decides by float noise; the word: within the sections' precision)")
        o = outs.pop()
        if o == "f":
            return ("v", E.vf)
        if o == "l":
            return ("v", E.vl)
        if min(abs(t - E.f), abs(t - E.l)) < CONFUSION:
            return ("refuse", "compat", "a cut at a piece's end (TrimEdge returns nothing)")
        return ("cut", E, t, q)

    res = [outcome(x) for x in plaus]
    first = res[0]

    def same(a, b):
        if a[0] != b[0]:
            return False
        if a[0] == "v":
            return a[1] is b[1]
        if a[0] == "refuse":
            return a[1] == b[1]
        return a[1] is b[1] and float(np.linalg.norm(a[3] - b[3])) <= CONFUSION + 10.0 * sig
    if not all(same(first, r) for r in res[1:]):
        _refuse("tie", "the polar ray's solution within the sections' precision: candidates that may be the nearest "
                       "lead to different matchings (a ray through / next to a section vertex, or two hits equally "
                       "near the carried vertex)")
    if first[0] == "refuse":
        _refuse(first[1], first[2])
    if first[0] == "v":
        return False, first[1], W
    _k, E, t, _q = first
    out = []
    vsol = None
    for p, cur in wire_explore(W):
        if p is E:
            so = cur is E.vf
            pieces, vn = _trim(E, t, so)
            out.extend(pieces)
            vsol = vn
        else:
            out.append(p)
    return True, vsol, out


def wire_continuity_c1(W, prec=0.0):  # prec: this section's in-plane precision (a SecPrec: its largest p)
    """WireContinuity >= C1 (BRepLProp::Continuity with tl = 2 x vertex tolerance, ta = Precision::Angular): every
    junction has equal first derivatives; a lone closed circle is CN.  prec > 0 (GN sections arrive
    in float32): a junction is C1 when its speeds agree within 2 VTOL + 2 ns and its tangent angle is <= 2 na (ns,
    na: the speed / angle uncertainty of the two pieces at that precision -- 0 / 2 prec / L on a line, 2 prec / 2 prec
    / r on an arc), not C1 beyond the band of +- ns / na around those thresholds; inside a band -> None (the caller
    refuses when the method depends on it).  prec = 0: OCC's tests exactly (True / False)."""
    ex = wire_explore(W)
    if len(ex) == 1 and ex[0][0].closed():
        return True
    prec = float(prec)
    amb = False

    def noise(p):
        if p.curve.kind == "line":
            return 0.0, 2.0 * prec / max(piece_length(p), 1e-300)
        return 2.0 * prec, 2.0 * prec / max(float(p.curve.r), 1e-300)
    for j in range(len(ex)):
        p1 = ex[j][0]
        p2 = ex[(j + 1) % len(ex)][0]
        t1 = p1.param_at_fraction(1.0)
        t2 = p2.param_at_fraction(0.0)
        d1 = p1.curve.deriv(float(t1)) * p1.ori
        d2 = p2.curve.deriv(float(t2)) * p2.ori
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        c = float(np.dot(d1, d2) / (n1 * n2))
        ang = math.acos(max(-1.0, min(1.0, c)))
        if prec <= 0:
            if abs(n1 - n2) > 2 * VTOL or ang > max(ANGULAR, 1e-9):
                return False
            continue
        (s1, a1), (s2, a2) = noise(p1), noise(p2)
        ns, na = s1 + s2, a1 + a2
        thr_s, thr_a = 2 * VTOL + 2 * ns, max(ANGULAR, 1e-9, 2 * na)
        if abs(n1 - n2) > thr_s + ns or ang > thr_a + na:
            return False                                   # clearly not C1: the wire is not C1 whatever the others
        if (ns > 0 and abs(n1 - n2) > thr_s - ns) or ang > thr_a - na:
            amb = True
    return None if amb else True


def same_number_by_polar(wires, with_rotation=True, percent=PERCENT, prec=None):
    """SameNumberByPolarMethod on a list of closed wires -> the re-ordered wires (same piece count each).  prec: the
    sections' precision (None: SecPrec of the wires -- the word's; a SecPrec; a number: uniform; 0: OCC's tests on
    exact values)"""
    W = [list(w) for w in wires]
    n = len(W)
    sp = SecPrec.of(W, prec)
    nbmaxv = sum(len(w) for w in W)
    pos, axe = [], []
    for w in W:
        b, a = plane_of_wire(w)
        pos.append(b)
        axe.append(a)
    nrot = {}                        # (i, j) -> the angular precision of the rotation Transform applies (0: parallel)
    for i in range(1, n):
        if sp.on:
            transform_bands(pos[i], axe[i], pos[i - 1], axe[i - 1], sp.P[i] + sp.P[i - 1], sp.na[i] + sp.na[i - 1])
            transform_bands(pos[i - 1], axe[i - 1], pos[i], axe[i], sp.P[i] + sp.P[i - 1], sp.na[i] + sp.na[i - 1])
        r = 0.0 if _is_parallel(axe[i], axe[i - 1], 1.0e-4) else 2.0 * (sp.na[i] + sp.na[i - 1])
        nrot[(i, i - 1)] = nrot[(i - 1, i)] = r

    def ctb(a, b):                   # a carried vertex AT the barycentre: no ray (threshold, band).  Its distance
        #                              from b's barycentre is its offset from a's own barycentre carried along: a's
        #                              precision (+ the rotation's), not b's (19d)
        pc = sp.p[a] + 2.0 * nrot[(a, b)] * sp.size[a]
        return max(CONFUSION, 10.0 * pc), 5.0 * pc
    rmap = {}                        # key id(V of wire i) -> (V, [Vsol on wire i-1])
    for i in range(n - 1, 0, -1):
        seqv = seq_of_vertices(W[i])
        if len(seqv) > nbmaxv:
            _refuse("compat", "too many vertices")
        for vi in seqv:
            rmap[id(vi)] = (vi, [])
            pnew = transform(with_rotation, vi.p, pos[i], axe[i], pos[i - 1], axe[i - 1])
            c_thr, c_band = ctb(i, i - 1)
            if _band(float(np.linalg.norm(pnew - pos[i - 1])), c_thr, c_band, "a vertex carried onto a barycentre"):
                nv, vsol, neww = edge_intersect_on_wire(pos[i - 1], pnew, percent, rmap, W[i - 1],
                                                        (sp.p[i - 1], sp.p[i], nrot[(i, i - 1)]))
                if nv:
                    W[i - 1] = neww
                rmap[id(vi)][1].append(vsol)
    mapvlv = {}
    seqv = seq_of_vertices(W[0])
    size_map = len(seqv)
    for vi in seqv:
        lst = [vi]
        mapvlv[id(vi)] = (vi, lst)
        nbv = 1
        v0 = vi
        v1 = _search_root(v0, rmap)
        while v1 is not None:
            lst.append(v1)
            nbv += 1
            if v1 is vi or nbv >= n:
                break
            v0 = v1
            v1 = _search_root(v0, rmap)
    for i in range(0, n - 1):
        seqv = seq_of_vertices(W[i])
        if len(seqv) > nbmaxv or len(seqv) > size_map:
            _refuse("compat", "vertex counts")
        for vi in seqv:
            vroot = _search_root(vi, mapvlv)
            intersect = True
            if vroot is not None:
                intersect = _search_vertex(mapvlv[id(vroot)][1], W[i + 1]) is None
            if intersect:
                pnew = transform(with_rotation, vi.p, pos[i], axe[i], pos[i + 1], axe[i + 1])
                c_thr, c_band = ctb(i, i + 1)
                if _band(float(np.linalg.norm(pnew - pos[i + 1])), c_thr, c_band, "a vertex carried onto a barycentre"):
                    if vroot is None:
                        _refuse("compat", "a vertex outside every correspondence chain")
                    nv, vsol, neww = edge_intersect_on_wire(pos[i + 1], pnew, percent, mapvlv, W[i + 1],
                                                            (sp.p[i + 1], sp.p[i], nrot[(i, i + 1)]))
                    mapvlv[id(vroot)][1].append(vsol)
                    if nv:
                        W[i + 1] = neww
    # regularise the wires following MapVLV
    base = wire_explore(W[0])
    out = [[p for p, _ in base]]
    for i in range(1, n):
        ecur = base[0][0]
        vf, vl = ecur.first()
        pps = ecur.point(0.9)
        lf, ll = mapvlv[id(vf)][1], mapvlv[id(vl)][1]
        if len(lf) <= i or len(ll) <= i:
            _refuse("compat", "a vertex without a partner on a later section")
        v1, v2 = lf[i], ll[i]

        def back(q):
            for rang in range(i, 0, -1):
                q = transform(with_rotation, q, pos[rang], axe[rang], pos[rang - 1], axe[rang - 1])
            return q

        def unit(a):
            return (a - pos[0]) / np.linalg.norm(a - pos[0])
        ns = unit(pps)
        esol, scalmax = None, 0.0
        r0 = float(np.linalg.norm(pps - pos[0]))
        cand, rmin = [], math.inf
        for e in W[i]:
            vvf, vvl = e.first()
            if (v1 is vvf and v2 is vvl) or (v2 is vvf and v1 is vvl):
                pp1 = back(e.point(0.9))
                pp2 = back(e.point(0.1))
                rmin = min(rmin, float(np.linalg.norm(pp1 - pos[0])), float(np.linalg.norm(pp2 - pos[0])))
                s1 = float(np.dot(unit(pp1), ns))
                cand.append(s1)
                if s1 > scalmax:
                    scalmax, esol = s1, e
                s2 = float(np.dot(unit(pp2), ns))
                cand.append(s2)
                if s2 > scalmax:
                    scalmax, esol = s2, e.reversed()
        if sp.on and len(cand) > 1:
            # the scalar test's noise (19d, per section): section i's points carried back to section 1's plane are
            # its own offsets from its barycentre carried along (pure translations telescope: noise of the chain's
            # in-plane precisions, the rotations' angular ones), section 1's reference direction its own
            rot_i = sum(nrot[(r, r - 1)] for r in range(1, i + 1))
            pc_i = sp.p[i] if rot_i == 0 else max(sp.p[1:i + 1])     # translations telescope: section i's own
            m_s = 2.0 * ((2.0 + 4.0 * i) * (pc_i / max(rmin, 1e-300) + sp.p[0] / max(r0, 1e-300)) + 2.0 * rot_i)
            top = sorted(cand)[-2:]
            if top[1] > 0 and top[1] - top[0] <= m_s:
                _refuse("tie", "the direction of a matched section within the sections' precision (OCC's scalar test)")
        if esol is None:
            _refuse("compat", "no piece joins the partners of section 1's first piece")
        # BRepLib_MakeWire::Add orients every further edge by connectivity (OCC's scalar tests on them are moot):
        # the section is Esol, then the loop walked on from Esol's end vertex
        mw = [esol]
        used = {id(e) for e in W[i] if e.curve is esol.curve and e.f == esol.f and e.l == esol.l}
        cur = esol.first()[1]
        for _ in range(len(W[i])):
            if cur is esol.first()[0] and len(mw) == len(W[i]):
                break
            nxt = None
            for e in W[i]:
                if id(e) in used:
                    continue
                if e.vf is cur:
                    nxt = Piece(e.curve, e.f, e.l, e.vf, e.vl, 1, e.src)
                    break
                if e.vl is cur:
                    nxt = Piece(e.curve, e.f, e.l, e.vf, e.vl, -1, e.src)
                    break
            if nxt is None:
                break
            used.add(id(e))
            mw.append(nxt)
            cur = nxt.first()[1]
        if len(mw) != len(W[i]) or cur is not esol.first()[0]:
            _refuse("compat", "a section loop does not close after the polar method")
        out.append(mw)
    if len({len(w) for w in out}) != 1:
        _refuse("compat", "piece counts differ after the polar method")
    return out


def compute_origin(wires, prec=None):
    """ComputeOrigin(polar=False): same piece count everywhere; each section re-ordered (start, direction) to the
    previous one by the summed vertex distances (+ 3 samples per piece when a section has <= 2 pieces).  Two choices
    whose sums agree within max(TIE_REL x the sum, the sums' uncertainty at the sections' precision: 2 x terms x
    (2 (p_a + p_b) in-plane + (P_a + P_b) the axial gap inside every distance + |barycentre step| x na_1 the
    projection on section 1's normal) -- 19d, per section (SecPrec); 19c: 2 x terms x prec (4 + 2 |step| / size_1))
    are refused (`tie`); prec None: the word's SecPrec, a number: uniform, 0: exact values"""
    W = [list(w) for w in wires]
    n = len(W)
    sp = SecPrec.of(W, prec)
    base = wire_explore(W[0])
    prev_seq = [v for _, v in base]
    prev_e = [p for p, _ in base]
    length = len(prev_seq)
    nbs = 4 if length <= 2 else 0
    pos0, nrm = plane_of_wire(W[0])
    prev_bary = pos0
    out = [prev_e]
    for i in range(1, n):
        ex = wire_explore(W[i])
        if len(ex) != length:
            _refuse("compat", "piece counts differ")
        cur_bary, _ = plane_of_wire(W[i])
        avec = cur_bary - prev_bary
        cur_bary = cur_bary - float(np.dot(avec, nrm)) * nrm
        offset = prev_bary - cur_bary
        sv = [v for _, v in ex]
        se = [p for p, _ in ex]

        def samples(pe, ce, fwd):
            if not nbs:
                return 0.0
            acc = 0.0
            for k in range(1, nbs):
                tp = pe.f + k * (pe.l - pe.f) / nbs if pe.ori > 0 else pe.f + (nbs - k) * (pe.l - pe.f) / nbs
                a = pe.curve.value(tp)
                if fwd:
                    tc = ce.f + k * (ce.l - ce.f) / nbs if ce.ori > 0 else ce.f + (nbs - k) * (ce.l - ce.f) / nbs
                else:
                    tc = ce.f + (nbs - k) * (ce.l - ce.f) / nbs if ce.ori > 0 else ce.f + k * (ce.l - ce.f) / nbs
                acc += float(np.linalg.norm(a - (ce.curve.value(tc) + offset)))
            return acc
        best = (math.inf, 0, True)
        sums = []
        for j in range(length):
            s = 0.0
            for m in range(length):                      # forward: vertex j + m <-> prev m
                k = (j + m) % length
                s += float(np.linalg.norm(prev_seq[m].p - (sv[k].p + offset)))
                s += samples(prev_e[m], se[k], True)
            sums.append(s)
            if s < best[0]:
                best = (s, j, True)
            s = 0.0
            for m in range(length):                      # backward: vertex j - m <-> prev m
                k = (j - m) % length
                s += float(np.linalg.norm(prev_seq[m].p - (sv[k].p + offset)))
                s += samples(prev_e[m], se[(k - 1) % length], False)
            sums.append(s)
            if s < best[0]:
                best = (s, j, False)
        _s, jmin, fwd = best
        if len(sums) > 1:
            second = sorted(sums)[1]
            nterms = length * (1 + (nbs - 1 if nbs else 0))
            margin = 2.0 * nterms * (2.0 * (sp.p[i - 1] + sp.p[i]) + sp.P[i - 1] + sp.P[i] +
                                     float(np.linalg.norm(avec)) * sp.na[0])
            if second - _s <= max(TIE_REL * max(_s, CONFUSION), margin):
                _refuse("tie", f"section {i}: two start / direction choices of ComputeOrigin have the same summed "
                               f"vertex distance ({_s:.12g}, {second:.12g}; margin {margin:.3g} at the sections' "
                               f"precision): OCC decides by float noise")
        if fwd:
            order = [(jmin + m) % length for m in range(length)]
            neww = [se[k] for k in order]
            prev_seq = [sv[k] for k in order]
        else:
            neww = [se[(jmin - 1 - m) % length].reversed() for m in range(length)]
            prev_seq = [sv[(jmin - m) % length] for m in range(length)]
        prev_e = neww
        out.append(neww)
        prev_bary = cur_bary
    return out


def compatible_wires(wires, prec=None):
    """BRepFill_CompatibleWires::Perform for closed wires -> the matched sections (piece k <-> piece k).  prec: the
    sections' precision (None: SecPrec of the wires -- the word's; a SecPrec; a number: uniform; 0: OCC's tests on
    exact values)"""
    sp = SecPrec.of(wires, prec)
    counts = [len(w) for w in wires]
    if len(set(counts)) > 1:
        return same_number_by_polar(wires, prec=sp), "polar"
    c1s = [wire_continuity_c1(w, sp.p[i]) for i, w in enumerate(wires)]
    if any(c is False for c in c1s):
        return compute_origin(wires, prec=sp), "origin"
    if all(c is True for c in c1s):
        return same_number_by_polar(wires, prec=sp), "polar"
    _refuse("tie", "every section is C1 within the sections' precision but not certainly C1: OCC's choice of the "
                   "polar method / ComputeOrigin would be float noise")


def occ_point_order(point_lists):
    """for emitters: closed 3-D point lists (polylines) of ONE point count -> the same lists re-ordered (start
    vertex, direction) as OCC's ComputeOrigin matches them, so that v0's point-by-point join of the written lists
    (loft@v1 delegates such sections to v0) is OCC's ruled / smooth loft; the first list is never changed.  None when
    OCC would resample instead (all-C1 sections: SameNumberByPolarMethod) -- write the sections as GN profiles then.
    v0's MESH of a twisted cell is one quad (ruled) or `samples` rows (smooth): the emitter's gate decides whether
    that discretisation is acceptable; the resampling path (GN profile sections) meshes within LOFT_TOL."""
    P = [[tuple(float(c) for c in q) + (0.0,) * (3 - len(q)) for q in pts] for pts in point_lists]
    if len(P) < 2 or len({len(p) for p in P}) != 1:
        raise ValueError("occ_point_order: at least two lists, one point count")
    wires = [make_wire([("line", p[i], p[(i + 1) % len(p)], 0) for i in range(len(p))]) for p in P]
    if all(wire_continuity_c1(w) for w in wires):
        return None
    secs = compute_origin(wires)
    return [[tuple(float(c) for c in pc.point(0.0)) for pc in sec] for sec in secs]


# ------------------------------------------------------------------------- sections from piece descriptions
def make_wire(pieces, weld=WELD):
    """closed wire from piece descriptions in order:
        ("line", p0, p1, tag) | ("arc", c, r, ex, ey, t0, t1, samples, tag) (t1 > t0: CCW about ex x ey) |
        ("circle", c, r, ex, ey, samples, tag) (seam at ex)
    pieces must chain end to start (a piece may be listed reversed: it is turned)."""
    if len(pieces) == 1 and pieces[0][0] == "circle":
        _k, c, r, ex, ey, samples, tag = pieces[0]
        cv = Curve("circle", c=np.asarray(c, float), r=float(r), ex=np.asarray(ex, float), ey=np.asarray(ey, float),
                   samples=samples, tag=tag)
        v = Vx(cv.value(0.0))
        return [Piece(cv, 0.0, 2 * math.pi, v, v, 1, 0)]
    if any(p[0] == "circle" for p in pieces):
        _refuse("loops", "a circle together with other pieces in one section")
    ends = []
    for p in pieces:
        if p[0] == "line":
            ends.append((np.asarray(p[1], float), np.asarray(p[2], float)))
        else:
            cv = Curve("circle", c=np.asarray(p[1], float), r=float(p[2]), ex=np.asarray(p[3], float),
                       ey=np.asarray(p[4], float))
            ends.append((cv.value(p[5]), cv.value(p[6])))
    m = len(pieces)
    order, flip = [0], [False]
    used = {0}
    cur = ends[0][1]
    for _ in range(m - 1):
        found = None
        for j in range(m):
            if j in used:
                continue
            if np.linalg.norm(ends[j][0] - cur) <= weld:
                found = (j, False)
                break
            if np.linalg.norm(ends[j][1] - cur) <= weld:
                found = (j, True)
                break
        if found is None:
            _refuse("open", "section pieces do not chain into one closed loop")
        j, fl = found
        order.append(j)
        flip.append(fl)
        used.add(j)
        cur = ends[j][0] if fl else ends[j][1]
    if np.linalg.norm(cur - ends[0][0]) > weld:
        _refuse("open", "section loop is not closed")
    verts = []
    for k in range(m):
        j, fl = order[k], flip[k]
        verts.append(Vx(ends[j][1] if fl else ends[j][0]))
    out = []
    for k in range(m):
        j, fl = order[k], flip[k]
        va, vb = verts[k], verts[(k + 1) % m]
        p = pieces[j]
        if p[0] == "line":
            a, b = va.p, vb.p
            L = float(np.linalg.norm(b - a))
            if L <= CONFUSION:
                _refuse("degenerate", "a zero-length line piece")
            cv = Curve("line", o=a.copy(), d=(b - a) / L, tag=p[3] if len(p) > 3 else 0)
            out.append(Piece(cv, 0.0, L, va, vb, 1, j))
        else:
            _k, c, r, ex, ey, t0, t1 = p[:7]
            samples = p[7] if len(p) > 7 else ()
            tag = p[8] if len(p) > 8 else 0
            ex, ey = np.asarray(ex, float), np.asarray(ey, float)
            t0, t1 = float(t0), float(t1)
            smp = np.asarray(samples, float)
            if fl:                               # traversed t1 -> t0: mirror the parameter (ey -> -ey)
                ey = -ey
                t0, t1 = -t1, -t0
                smp = -smp[::-1]
            if t1 < t0:                          # CW arc: same mirror
                ey = -ey
                t0, t1 = -t0, -t1
                smp = -smp
            cv = Curve("circle", c=np.asarray(c, float), r=float(r), ex=ex, ey=ey,
                       samples=np.sort(smp[(smp > t0) & (smp < t1)]), tag=tag)
            out.append(Piece(cv, t0, t1, va, vb, 1, j))
    return out


def section_plane_check(W):
    P = loop_points(W, dense=True)
    size = max(float(np.linalg.norm(P.max(0) - P.min(0))), 1e-12)
    n = newell_normal(P)
    dev = np.abs((P - P.mean(0)) @ n).max()
    if dev > PLANE_TOL * size + FLOAT_POS * float(np.abs(P).max()):
        _refuse("nonplanar", f"section deviates {dev:.3g} from its plane")


# ------------------------------------------------------------------------- the ruled mesh
def _piece_samples(p):
    """the traversal fractions in (0, 1) of the realised points a curved piece keeps"""
    c = p.curve
    if c.kind == "line" or len(c.samples) == 0:
        return np.zeros(0)
    t = c.samples[(c.samples > p.f + 1e-12) & (c.samples < p.l - 1e-12)]
    s = (t - p.f) / (p.l - p.f)
    if p.ori < 0:
        s = 1.0 - s
    return np.sort(s)


def _chord_error(p):
    """the largest sagitta of a piece's own facets: 0 on a line, r (1 - cos(dt / 2)) on an arc / circle (dt the largest
    angular step between its realised samples and ends)"""
    if p.curve.kind == "line":
        return 0.0
    fr = np.concatenate([[0.0], np.sort(np.asarray(_piece_samples(p), dtype=np.float64)), [1.0]])
    dt = float(np.diff(fr).max()) * abs(p.l - p.f)
    return float(p.curve.r) * (1.0 - math.cos(min(dt, math.pi) / 2.0))


def _merge_fracs(arrs, tol=1e-9):
    a = np.sort(np.concatenate([np.zeros(1), np.ones(1)] + list(arrs)))
    out = [a[0]]
    for x in a[1:]:
        if x - out[-1] > tol:
            out.append(x)
    out[-1] = 1.0
    return np.array(out)


def _g1_at_start(sec, k):
    """section `sec` is tangent (G1) at the junction entering piece k"""
    p0 = sec[k - 1]
    p1 = sec[k]
    d0 = p0.curve.deriv(float(p0.param_at_fraction(1.0))) * p0.ori
    d1 = p1.curve.deriv(float(p1.param_at_fraction(0.0))) * p1.ori
    c = float(np.dot(d0, d1) / (np.linalg.norm(d0) * np.linalg.norm(d1)))
    return c >= math.cos(2e-3)


def _bspline_basis(knots, p, x):
    """all degree-p B-spline basis values at x (clamped knots, Cox-de Boor; the last span closed at x = 1)"""
    nk = len(knots)
    N = [0.0] * (nk - 1)
    if x >= knots[-1]:
        i = nk - p - 2
        while knots[i] == knots[i + 1]:
            i -= 1
        N[i] = 1.0
    else:
        for i in range(nk - 1):
            if knots[i] <= x < knots[i + 1]:
                N[i] = 1.0
                break
    for d in range(1, p + 1):
        M = []
        for i in range(nk - 1 - d):
            a = 0.0 if knots[i + d] == knots[i] else (x - knots[i]) / (knots[i + d] - knots[i]) * N[i]
            b = 0.0 if knots[i + d + 1] == knots[i + 1] else \
                (knots[i + d + 1] - x) / (knots[i + d + 1] - knots[i + 1]) * N[i + 1]
            M.append(a + b)
        N = M
    return N[:nk - p - 1]


def smooth_weights(n):
    """CadQuery's smooth loft through n >= 3 sections (cadquery.occ_impl.shapes.loft: ThruSections with
    SetMaxDegree(3), SetParType(IsoParametric), C2): the v-path of every surface point is the interpolating B-spline
    of degree p = min(3, n - 1) at the uniform parameters j / (n - 1), clamped knots with uniform interior knots
    k / (n - p) (geofunc_rt/mc.py _smooth_loft, probed against CadQuery 2.8 / OCCT 7.9.3) -> fn(v) -> (len(v), n)
    weights of the sections"""
    p = min(3, n - 1)
    spans = n - p
    knots = [0.0] * (p + 1) + [j / spans for j in range(1, spans)] + [1.0] * (p + 1)
    A = np.array([_bspline_basis(knots, p, i / (n - 1)) for i in range(n)])
    Ainv = np.linalg.inv(A)

    def W(v):
        v = np.atleast_1d(np.asarray(v, dtype=np.float64))
        B = np.array([_bspline_basis(knots, p, float(x)) for x in v])
        return B @ Ainv
    return W, np.arange(n) / (n - 1)


def _end_lsq_operator(knots, p, t):
    """the end-constrained least-squares fit of n values at the parameters t by the clamped degree-p B-spline on
    `knots` (first / last pole = first / last value) as a linear map: poles = M @ values -> (B (n, m), M (m, n))"""
    B = np.array([_bspline_basis(knots, p, float(x)) for x in t])
    n, m = B.shape
    E = np.eye(n)
    M = np.zeros((m, n))
    M[0, 0] = 1.0
    M[m - 1, n - 1] = 1.0
    if m > 2:
        Bf = B[:, 1:m - 1]
        R = E - np.outer(B[:, 0], E[0]) - np.outer(B[:, m - 1], E[n - 1])
        M[1:m - 1] = np.linalg.pinv(Bf) @ R
    return B, M


def _fit_weights(knots, p, M):
    """the v-weights (len(v), n) of the B-spline on `knots` whose poles are M @ the section values"""
    def W(v, knots=knots, M=M):
        v = np.atleast_1d(np.asarray(v, dtype=np.float64))
        return np.array([_bspline_basis(knots, p, float(x)) for x in v]) @ M
    return W


def _weights_deviation(Wa, Wb, D, n, per_gap=32):
    """the largest distance between the two surfaces sum_j Wa_j(v) D_j and sum_j Wb_j(v) D_j over every u-sample of D
    (n, L, 3) and per_gap + 1 parameters per section gap (the difference is a piecewise cubic in v); chunked so that
    no array holds more than ~2 M points"""
    vv = np.linspace(0.0, 1.0, per_gap * (n - 1) + 1)
    dW = Wa(vv) - Wb(vv)                                          # (V, n)
    L = D.shape[1]
    step = max(1, 2_000_000 // max(1, 3 * L))
    dev = 0.0
    for a in range(0, len(vv), step):
        diff = np.einsum("vn,nld->vld", dW[a:a + step], D)
        dev = max(dev, float(np.linalg.norm(diff, axis=2).max()))
    return dev


def smooth_fit(R, noise, choice_tol=0.0, pres3d=SMOOTH_PRES3D):
    """the v-weights (19e / 19f) of CadQuery's smooth loft through the n sections whose u-samples are R (n, L, 3)."""
    n = len(R)
    p = min(3, n - 1)
    t = np.arange(n) / (n - 1)
    if n < p + 2:
        W, tp = smooth_weights(n)
        return W, tp, n
    D = np.asarray(R, dtype=np.float64).reshape(n, -1, 3)
    flat = D.reshape(-1, 3)
    size = float(np.ptp(flat, axis=0).max()) if len(flat) else 0.0
    near = []                                     # (m, residual, weights) of every candidate before the built one
    built = None
    for m in range(p + 1, n):
        knots = [0.0] * (p + 1) + [j / (m - p) for j in range(1, m - p)] + [1.0] * (p + 1)
        B, M = _end_lsq_operator(knots, p, t)
        fit = np.einsum("nm,mk,kld->nld", B, M, D)
        res = float(np.linalg.norm(fit - D, axis=2).max())
        if res <= noise or res + noise <= pres3d:
            built = (_fit_weights(knots, p, M), t, m)
            break
        if res <= pres3d + noise:
            near.append((m, res, _fit_weights(knots, p, M)))
    if built is None:
        W, tp = smooth_weights(n)
        built = (W, tp, n)
    for m, res, Wm in near:
        dev = _weights_deviation(Wm, built[0], D, n)
        if dev > choice_tol:
            _refuse("approx", f"OCC's smooth loft keeps {m} poles for these {n} sections only if their residual "
                              f"{res:.3g} is within its tolerance {pres3d:g} (absolute), and the realised values "
                              f"cannot tell (noise {noise:.3g}); that surface lies {dev / max(size, 1e-300):.3g} x size "
                              f"from the {built[2]}-pole one")
    return built


def _twist_normal(A0, A1, B0, B1):
    """per cell (arrays (..., 3)): the largest |T . n(s, t)| over a 9 x 9 grid of the bilinear cell's LOCAL unit
    normals (T = A0 + B1 - A1 - B0): the deviation of the cell from its two triangles is <= that / 4 (the mean normal
    under-estimates it on a strongly twisted strip, whose normal turns along the strip; a planar cell gives 0)"""
    T = A0 + B1 - A1 - B0
    Du, Dv = A1 - A0, B0 - A0
    best = np.zeros(T.shape[:-1])
    grid = np.linspace(0.0, 1.0, 9)
    for a in grid:
        for b in grid:
            n = np.cross(Du + b * T, Dv + a * T)
            nn = np.linalg.norm(n, axis=-1)
            val = np.where(nn > 1e-300, np.abs((T * n).sum(-1)) / np.maximum(nn, 1e-300), 0.0)
            best = np.maximum(best, val)
    return best


def loft_mesh(secs, caps, tol_rel=LOFT_TOL, smooth=False, min_rows=1, smooth_noise=0.0):
    """the CAD-mode loft of matched sections (each a list of K oriented pieces).  ruled (smooth=False): piece k of
    section i joined to piece k of section i + 1 by straight rulings at equal normalised natural parameters; smooth:
    every u-ruling's points interpolated across all sections (smooth_weights).  At least `min_rows` rows per section
    gap (the smooth loft's `samples=`), more where the tolerance needs them.  -> dict(V, F, per-face role / crv /
    cax / seg, join = vertex pairs of edges inside one smooth surface, rows, cols, diag, volume)"""
    n, K = len(secs), len(secs[0])
    fr = [_merge_fracs([_piece_samples(secs[i][k]) for i in range(n)]) for k in range(K)]
    cols = [(k, fr[k][j], fr[k][j + 1]) for k in range(K) for j in range(len(fr[k]) - 1)]
    L = len(cols)
    rings0 = np.array([[secs[i][k].point(s0) for k, s0, _s1 in cols] for i in range(n)])       # (n, L, 3)
    allp = rings0.reshape(-1, 3)
    diag = float(np.linalg.norm(allp.max(0) - allp.min(0)))
    # the mesh need not be finer than the sections' own faceting (a gf.circle's 64 segments: 3.5e-4 x diag on a
    # rect > circle loft): half the largest chord error of the realised arcs, or LOFT_TOL x diag when that is smaller
    # (the probes' 1024-segment arcs, polygons: exact)
    tol = max(tol_rel * max(diag, 1e-12), 0.5 * max(_chord_error(p) for sec in secs for p in sec))
    fit_m = None
    if smooth:
        Wf, tpar, fit_m = smooth_fit(rings0, smooth_noise,
                                     SMOOTH_CHOICE_REL * max(diag, 1e-12))   # 19f: refused only if the choice matters
    else:
        tpar = np.arange(n) / (n - 1)

        def Wf(v):
            v = np.atleast_1d(np.asarray(v, dtype=np.float64))
            out = np.zeros((len(v), n))
            for q, x in enumerate(v):
                g = min(int(x * (n - 1)), n - 2)
                f = x * (n - 1) - g
                out[q, g], out[q, g + 1] = 1.0 - f, f
            return out

    def surf(v, R):
        return np.einsum("mn,nld->mld", Wf(v), R)
    budget = 0.5 * tol if smooth else tol
    rows, need_all = [], []
    for g in range(n - 1):
        m = 1
        if smooth:                                   # the v-paths' chord error
            m = max(4, int(min_rows))
            for _it in range(8):
                low = (sum(rows) + m + (n - 2 - g) * max(4, int(min_rows))) * L     # the final mesh has at least
                if low > MAX_CELLS:                                               # these cells: refuse before
                    _refuse("size", f"the loft's mesh needs more than {low} cells (> {MAX_CELLS})")
                vv = np.linspace(tpar[g], tpar[g + 1], m + 1)
                Pe = surf(vv, rings0)
                err = float(np.linalg.norm(surf(0.5 * (vv[:-1] + vv[1:]), rings0) - 0.5 * (Pe[:-1] + Pe[1:]),
                                           axis=2).max())
                if err <= 0.5 * tol:
                    break
                m = min(SMOOTH_MAX_ROWS, max(m + 1, int(math.ceil(m * math.sqrt(err / (0.5 * tol)) * 1.05))))
            if err > 0.5 * tol:
                _refuse("rows", f"a smooth loft's paths need more than {SMOOTH_MAX_ROWS} rows per section gap")
        vv = np.linspace(tpar[g], tpar[g + 1], m + 1)
        Pr = surf(vv, rings0)                                                  # (m + 1, L, 3)
        A0, B0 = Pr[:-1], Pr[1:]
        A1, B1 = np.roll(A0, -1, axis=1), np.roll(B0, -1, axis=1)
        tn = _twist_normal(A0, A1, B0, B1)
        need = (tn / (4.0 * budget)).max(0)                                    # per column, rows m so far
        if not smooth:
            m = max(int(min_rows), int(min(MAX_DIV, max(1, math.ceil(math.sqrt(max(float(need.max()), 1.0)))))))
            need = need / m
        rows.append(m)
        need_all.append(need)
    csub = np.clip(np.ceil(np.max(np.array(need_all), axis=0)), 1, MAX_DIV).astype(np.int64)
    if float((np.array(need_all) / csub[None, :]).max()) > 1.0000001:
        _refuse("twist", f"a twisted strip needs more than {MAX_DIV} x {MAX_DIV} cells")

    def _budget(rows_, csub_):
        cells = int(sum(rows_)) * int(np.sum(csub_))
        if cells > MAX_CELLS:
            _refuse("size", f"the loft's mesh needs {cells} cells (> {MAX_CELLS})")
    _budget(rows, csub)

    def columns(csub_):
        uk, us, uc = [], [], []
        for c, (k, s0, s1) in enumerate(cols):
            ns = int(csub_[c])
            uk.extend([k] * ns)
            us.extend(s0 + (s1 - s0) * q / ns for q in range(ns))
            uc.extend([c] * ns)
        uk, us = np.array(uk, dtype=np.int64), np.array(us, dtype=np.float64)
        R = np.empty((n, len(uk), 3))
        for i in range(n):
            for k in range(K):
                m_ = uk == k
                R[i][m_] = secs[i][k].point(us[m_])
        return uk, us, np.array(uc, dtype=np.int64), R
    # VERIFY the built cells (the twist on each cell's own two triangle normals: the deviation of the cell's ruled /
    # bilinear surface from its triangles is <= that / 4) and refine columns / rows where the bound is exceeded
    for _it in range(6):
        ufr_k, ufr_s, ucol, rings = columns(csub)
        bad_c, bad_g = np.zeros(L, dtype=bool), np.zeros(n - 1, dtype=bool)
        for g in range(n - 1):
            vv = np.linspace(tpar[g], tpar[g + 1], rows[g] + 1)
            P = surf(vv, rings)
            A0, B0 = P[:-1], P[1:]
            A1, B1 = np.roll(A0, -1, axis=1), np.roll(B0, -1, axis=1)
            T = A0 + B1 - A1 - B0
            n1 = np.cross(A1 - A0, B1 - A0)
            n2 = np.cross(B1 - A0, B0 - A0)
            e1 = np.abs((T * n1).sum(-1)) / np.maximum(np.linalg.norm(n1, axis=-1), 1e-300)
            e2 = np.abs((T * n2).sum(-1)) / np.maximum(np.linalg.norm(n2, axis=-1), 1e-300)
            err = np.maximum(e1, e2) / 4.0                                    # (rows, U)
            viol = err > budget * 1.0000001
            if viol.any():
                bad_g[g] = True
                bad_c[np.unique(ucol[np.nonzero(viol.any(0))[0]])] = True
        if not bad_c.any():
            break
        grew = False
        for c in np.nonzero(bad_c)[0]:
            if csub[c] < 2 * MAX_DIV:
                csub[c] = min(2 * MAX_DIV, csub[c] * 2)
                grew = True
        for g in np.nonzero(bad_g)[0]:
            if rows[g] < 2 * MAX_DIV:
                rows[g] = min(2 * MAX_DIV, rows[g] * 2)
                grew = True
        if not grew:
            break
        _budget(rows, csub)
    if bad_c.any():
        _refuse("twist", "a twisted strip stays off the mesh tolerance after refinement")
    U = len(ufr_k)
    g1 = np.array([all(_g1_at_start(secs[i], k) for i in range(n)) for k in range(K)], dtype=bool)
    tags = np.array([secs[0][k].curve.tag for k in range(K)], dtype=np.int64)
    u = np.arange(U)
    u1 = (u + 1) % U
    same_piece = (ufr_k[u1] == ufr_k) & ((u1 != 0) | (K == 1))
    col_join = same_piece | g1[ufr_k[u1]]
    Vs, nv = [], 0
    grids = []
    sec_idx = []
    for i in range(n):
        Vs.append(rings[i])
        sec_idx.append(np.arange(nv, nv + U))
        nv += U
    for g in range(n - 1):
        m = rows[g]
        grid = [sec_idx[g]]
        if m > 1:
            vv = np.linspace(tpar[g], tpar[g + 1], m + 1)[1:-1]
            P = surf(vv, rings)
            for r in range(m - 1):
                Vs.append(P[r])
                grid.append(np.arange(nv, nv + U))
                nv += U
        grid.append(sec_idx[g + 1])
        grids.append(grid)
    Vall = np.vstack(Vs)
    F, role, crv, cax, seg, join = [], [], [], [], [], set()
    for g in range(n - 1):
        kinds = [(-1, (0.0, 0.0, 0.0)) if smooth and _all_planar(secs, k) else
                 ((0, (0.0, 0.0, 0.0)) if smooth else _strip_kind([secs[g][k], secs[g + 1][k]])) for k in range(K)]
        grid = grids[g]
        m = rows[g]
        for r in range(m):
            a0, a1, b0, b1 = grid[r][u], grid[r][u1], grid[r + 1][u], grid[r + 1][u1]
            A0, A1, B0, B1 = Vall[a0], Vall[a1], Vall[b0], Vall[b1]
            Tq = A0 + B1 - A1 - B0
            nq = np.cross(B1 - A0, A1 - B0)
            nqn = np.linalg.norm(nq, axis=1)
            dev = np.abs((Tq * nq).sum(1)) / np.maximum(nqn, 1e-300)
            planar = (nqn <= 1e-300) | (dev <= 1e-9 * max(diag, 1e-12))
            for j in range(U):
                k = int(ufr_k[j])
                if planar[j]:
                    fs = [[int(a0[j]), int(a1[j]), int(b1[j]), int(b0[j])]]
                else:
                    fs = [[int(a0[j]), int(a1[j]), int(b1[j])], [int(a0[j]), int(b1[j]), int(b0[j])]]
                    join.add((int(min(a0[j], b1[j])), int(max(a0[j], b1[j]))))
                for f in fs:
                    F.append(f)
                    role.append("side")
                    crv.append(int(kinds[k][0]))
                    cax.append(tuple(float(x) for x in kinds[k][1]))
                    seg.append(int(tags[k]))
                if r + 1 < m or (smooth and g + 1 < n - 1):
                    join.add((int(min(b0[j], b1[j])), int(max(b0[j], b1[j]))))
                if col_join[j]:
                    join.add((int(min(a1[j], b1[j])), int(max(a1[j], b1[j]))))
    if caps:
        for i, rl in ((0, "start"), (n - 1, "end")):
            ring = [int(x) for x in sec_idx[i]]
            F.append(ring[::-1] if i == 0 else ring)
            role.append(rl)
            crv.append(-1)
            cax.append((0.0, 0.0, 0.0))
            seg.append(0)
    vol = signed_volume(Vall, F) if caps else 0.0
    if caps and vol < 0:
        F = [f[::-1] for f in F]
    return dict(V=Vall, F=F, role=role, crv=crv, cax=cax, seg=seg, join=join, rows=rows, cols=int(U),
                diag=diag, volume=abs(vol), fit_poles=fit_m)


def _all_planar(secs, k):
    """piece k of every section lies in one plane (the smooth strip is then flat)"""
    P = np.array([q for sec in secs for q in (sec[k].point(0.0), sec[k].point(0.5), sec[k].point(1.0))])
    nrm = newell_normal(P[[0, 2, -1, -3]])
    scale = max(float(np.linalg.norm(P.max(0) - P.min(0))), 1e-12)
    return float(np.abs((P - P[0]) @ nrm).max()) <= 1e-9 * scale


def _strip_kind(pair):
    """construction metadata of the strip between two matched pieces: (-1, 0) two lines in one plane, (1, axis)
    coaxial arcs with the same angle range (cone / cylinder), (0, 0) otherwise"""
    a, b = pair
    z = (0.0, 0.0, 0.0)
    if a.curve.kind == "line" and b.curve.kind == "line":
        P = np.array([a.point(0.0), a.point(1.0), b.point(0.0), b.point(1.0)])
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(nrm) < 1e-300:
            return -1, z
        nrm /= np.linalg.norm(nrm)
        scale = max(float(np.linalg.norm(P.max(0) - P.min(0))), 1e-12)
        return (-1, z) if abs(float(np.dot(P[3] - P[0], nrm))) <= 1e-9 * scale else (0, z)
    if a.curve.kind == "circle" and b.curve.kind == "circle":
        na, nb = a.curve.normal, b.curve.normal
        axis = b.curve.c - a.curve.c
        if abs(abs(float(np.dot(na, nb))) - 1) <= 1e-9 and np.linalg.norm(np.cross(axis, na)) <= 1e-9 * (
                np.linalg.norm(axis) + a.curve.r):
            # same angle range about the common axis: the matched ends at the same azimuth
            d0 = a.point(0.0) - a.curve.c
            e0 = b.point(0.0) - b.curve.c
            d1 = a.point(1.0) - a.curve.c
            e1 = b.point(1.0) - b.curve.c

            def az(x):
                return x / max(np.linalg.norm(x), 1e-300)
            if np.linalg.norm(az(d0) - az(e0)) <= 1e-7 and np.linalg.norm(az(d1) - az(e1)) <= 1e-7:
                return 1, tuple(float(x) for x in na)
    return 0, z


def signed_volume(V, F):
    tri = [(f[0], f[j], f[j + 1]) for f in F for j in range(1, len(f) - 1)]
    T = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    if not len(T):
        return 0.0
    return float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0)


SMOOTH_MAX_ROWS = 256       # rows per section gap of a smooth loft (chord error of the paths)
SMOOTH_MAX_SECTIONS = 32    # sections of one smooth loft (a guard, not an OCC limit)


def _ring_self_crosses(sec):
    """the matched section, walked piece by piece (arcs at 16 points), crosses itself (2-D, in its plane)"""
    P = []
    for p in sec:
        n = 1 if p.curve.kind == "line" else 16
        P.extend(p.point(np.arange(n) / n))
    P = np.array(P)
    nrm = newell_normal(P)
    u = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    Q = np.stack([P @ u, P @ v], 1)
    keep = [0] + [j for j in range(1, len(Q)) if np.linalg.norm(Q[j] - Q[j - 1]) > 1e-12]
    return _segments_cross([Q[keep]])


def section_simple_check(W, prec=0.0):
    """refuse (`selfcross`) a section loop that is not SIMPLE: a vertex lying on a piece it does not bound (within max(1e-7, 1e-7 x the section's size, 6 prec): the loop visits a point twice, runs back along itself or touches itself"""
    n = len(W)
    if n < 2:
        return
    if n == 2 and all(p.curve.kind == "line" for p in W):
        _refuse("selfcross", "a section loop of two line pieces (no area)")
    V = np.array([p.point(0.0) for p in W])           # vertex k starts piece k; piece k ends at vertex k + 1
    D = loop_points(W, dense=True)
    tol = max(CONFUSION, 1e-7 * float(np.linalg.norm(D.max(0) - D.min(0))), 6.0 * prec)
    for k, p in enumerate(W):
        idx = [m for m in range(n) if m != k and m != (k + 1) % n]
        if not idx:
            continue
        Q = V[idx]
        c = p.curve
        if c.kind == "line":
            a, b = p.point(0.0), p.point(1.0)
            ab = b - a
            t = np.clip(((Q - a) @ ab) / float(ab @ ab), 0.0, 1.0)
            d = np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)
        else:
            R = Q - c.c
            nrm = np.cross(c.ex, c.ey)
            x, y, z = R @ c.ex, R @ c.ey, R @ nrm
            th = np.mod(np.arctan2(y, x) - p.f, 2 * math.pi) + p.f
            on = th <= p.l
            d_arc = np.sqrt((np.hypot(x, y) - c.r) ** 2 + z ** 2)
            d_end = np.minimum(np.linalg.norm(Q - c.value(p.f), axis=1), np.linalg.norm(Q - c.value(p.l), axis=1))
            d = np.where(on, d_arc, d_end)
        if float(d.min()) <= tol:
            _refuse("selfcross", "the section loop is not simple (a vertex on a piece it does not bound: the loop visits "
                                 "a point twice, runs back along itself or touches itself)")


def loft_match(section_pieces):
    """the loft's section side before any mesh: wires (make_wire), the refusals on the inputs (sections, size, open /
    loops / degenerate / nonplanar, a section that is not simple), BRepFill_CompatibleWires (polar / origin, their
    ties and dead ends) and the matched sections' self-crossing test -> (wires, matched sections, method)"""
    if len(section_pieces) < 2:
        _refuse("sections", "at least two sections")
    if len(section_pieces) > SMOOTH_MAX_SECTIONS:
        _refuse("sections", f"more than {SMOOTH_MAX_SECTIONS} sections")
    if max(len(p) for p in section_pieces) > MAX_PIECES:
        _refuse("size", f"a section of more than {MAX_PIECES} pieces")
    wires = [make_wire(p) for p in section_pieces]
    for w in wires:
        section_plane_check(w)
    sp = SecPrec(wires)                          # the sections' precision (PREC_REL: GN sections arrive in float32)
    for i, w in enumerate(wires):
        section_simple_check(w, sp.p[i])
    secs, method = compatible_wires(wires, sp)
    for sec in secs:
        if _ring_self_crosses(sec):
            _refuse("selfcross", "the matched section crosses itself (OCC's polar matching on a section that is not "
                                 "star-shaped about its barycentre: the reference solid is invalid too)")
    return wires, secs, method


def loft_core(section_pieces, ruled, caps, tol_rel=LOFT_TOL, min_rows=1):
    """CAD-mode loft from piece descriptions (one list per section, make_wire's format) -> (mesh dict, info, matched
    sections).  Two sections or ruled=True: OCC's ruled loft; ruled=False through 3+ sections: CadQuery's smooth
    loft (smooth_weights).  min_rows (the word's samples) is a floor of the SMOOTH surface's rows only: through two
    sections smooth=True and ruled=True are one surface (OCC) and give one mesh (one construct, one
    mesh; the emitters write ruled=True)."""
    wires, secs, method = loft_match(section_pieces)
    smooth = len(wires) > 2 and not ruled
    noise = SMOOTH_EXACT_PREC * max(SecPrec(wires).P) if smooth and len(wires) >= 5 else 0.0
    mesh = loft_mesh(secs, caps, tol_rel, smooth=smooth, min_rows=min_rows if smooth else 1, smooth_noise=noise)
    info = dict(method=method, pieces=len(secs[0]), rows=mesh["rows"], cols=mesh["cols"],
                mode="smooth" if smooth else "ruled", fit_poles=mesh.get("fit_poles"))
    return mesh, info, secs


def rulings(secs):
    """the matched piece-end pairs (ruling segments) of a compatible section list: [(P_i, P_i+1)] per gap, in order"""
    out = []
    for g in range(len(secs) - 1):
        out.append([(secs[g][k].point(0.0), secs[g + 1][k].point(0.0)) for k in range(len(secs[g]))])
    return out


# ===================================================================================================== solid(draft=)
def _right(t):
    return np.array([t[1], -t[0]])


def _loop_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_poly(q, P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = ((y > q[1]) != (y1 > q[1]))
    xi = x + (q[1] - y) * (x1 - x) / np.where(y1 - y == 0, 1e-300, y1 - y)
    return bool(np.count_nonzero(cross & (q[0] < xi)) % 2)


def _piece_info(p):
    """2-D description of a forward / reversed Piece: ('line', a, b) or ('arc', c, r, sense, ta, tb, fracs) where
    sense = +1 counter-clockwise traversal, ta / tb the start / end angles (unwrapped along the traversal)"""
    c = p.curve
    a = p.point(0.0)[:2]
    b = p.point(1.0)[:2]
    if c.kind == "line":
        return ("line", a, b)
    nz = float(np.cross(c.ex, c.ey)[2])
    sense = (1 if nz > 0 else -1) * p.ori
    ta = math.atan2(a[1] - c.c[1], a[0] - c.c[0])
    sweep = (p.l - p.f) * sense
    fr = _piece_samples(p)
    return ("arc", c.c[:2].copy(), float(c.r), sense, ta, ta + sweep, fr)


def _offset_piece(info, d):
    """the piece's offset curve at distance d to the RIGHT of its traversal: ('line', point, dir) / ('circle', c, R)"""
    if info[0] == "line":
        a, b = info[1], info[2]
        t = (b - a) / np.linalg.norm(b - a)
        return ("line", a + d * _right(t), t)
    c, r, sense = info[1], info[2], info[3]
    return ("circle", c, r + d * sense)


def _tangent_out(info):
    """unit tangents at the end / start of a piece (2-D)"""
    if info[0] == "line":
        t = (info[2] - info[1]) / np.linalg.norm(info[2] - info[1])
        return t, t
    c, r, sense, ta, tb = info[1], info[2], info[3], info[4], info[5]
    ts = sense * np.array([-math.sin(ta), math.cos(ta)])
    te = sense * np.array([-math.sin(tb), math.cos(tb)])
    return ts, te


def _intersect(o1, o2, guess):
    """the intersection point of two offset curves nearest to `guess` (None when they do not meet)"""
    cands = []
    if o1[0] == "line" and o2[0] == "line":
        A = np.array([o1[2], -o2[2]]).T
        if abs(np.linalg.det(A)) < 1e-14:
            return None
        s = np.linalg.solve(A, o2[1] - o1[1])
        return o1[1] + s[0] * o1[2]
    if o1[0] == "circle" and o2[0] == "circle":
        c1, r1, c2, r2 = o1[1], o1[2], o2[1], o2[2]
        dv = c2 - c1
        D = float(np.linalg.norm(dv))
        if D < 1e-14:
            return None
        a = (r1 * r1 - r2 * r2 + D * D) / (2 * D)
        h2 = r1 * r1 - a * a
        if h2 < 0:
            return None
        h = math.sqrt(h2)
        m = c1 + a * dv / D
        perp = np.array([-dv[1], dv[0]]) / D
        cands = [m + h * perp, m - h * perp]
    else:
        ln, ci = (o1, o2) if o1[0] == "line" else (o2, o1)
        p, t = ln[1], ln[2]
        c, r = ci[1], ci[2]
        w = p - c
        b = float(np.dot(w, t))
        cc = float(np.dot(w, w)) - r * r
        disc = b * b - cc
        if disc < 0:
            return None
        sq = math.sqrt(disc)
        cands = [p + (-b - sq) * t, p + (-b + sq) * t]
    return min(cands, key=lambda q: float(np.linalg.norm(q - guess)))


def _draft_loops(loop_pieces):
    """make the loops (make_wire on z = 0 pieces), orient them by even-odd nesting -> [list of Piece]"""
    loops = [make_wire(lp) for lp in loop_pieces]
    polys = [loop_points(W, dense=True)[:, :2] for W in loops]
    out = []
    for i, W in enumerate(loops):
        depth = sum(1 for j, P in enumerate(polys) if j != i and _point_in_poly(polys[i][0], P))
        ccw = _loop_area(polys[i]) > 0
        want_ccw = depth % 2 == 0
        if ccw != want_ccw:
            W = [p.reversed() for p in reversed(W)]
            W = W[-1:] + W[:-1] if len(W) > 1 else W
            # keep the traversal starting where it started: wire_explore re-chains from W[0]
            W = [p for p, _ in wire_explore(W)]
        out.append([p for p, _ in wire_explore(W)])
    return out


def _turn(t1, t2):
    """signed angle from tangent t1 to tangent t2 (left turn > 0)"""
    return math.atan2(t1[0] * t2[1] - t1[1] * t2[0], float(np.dot(t1, t2)))


def _rot(v, a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


class _DraftLoop:
    """one loop of the drafted profile: the section at offset d (region grown by d; d < 0 shrinks) is the EXACT
    distance offset: every piece offset by d to the right of the traversal (lines shifted, arcs r +- d), tangent (G1)
    junctions moved along their normal, junctions where the offset pieces OVERLAP trimmed at their intersection,
    junctions where they PART joined by a round of radius |d| about the junction (the cone OCC's LocOpe_DPrism builds
    at such a vertex)"""

    def __init__(self, W, dsign, dmax, tol, join="round"):
        self.info = [_piece_info(p) for p in W]
        self.tags = [p.curve.tag for p in W]
        n = len(self.info)
        self.n = n
        self.circle = n == 1 and self.info[0][0] == "arc" and W[0].closed()
        self.j0 = [self.info[k][1] if self.info[k][0] == "line" else
                   self.info[k][1] + self.info[k][2] * np.array([math.cos(self.info[k][4]), math.sin(self.info[k][4])])
                   for k in range(n)]
        self.kind, self.theta, self.nr, self.t1, self.pred = [], [], [], [], []
        for k in range(n):
            _a, te_prev = _tangent_out(self.info[k - 1])
            ts, _b = _tangent_out(self.info[k])
            th = _turn(te_prev, ts)
            self.theta.append(th)
            self.t1.append(te_prev)
            if self.circle or abs(th) <= 2e-3:
                kd = "g1"
            elif th * dsign > 0:
                kd = "round" if join == "round" else "cut"     # join='miter': extended to the intersection
            else:
                kd = "cut"
            self.kind.append(kd)
            nb = _right(te_prev) + _right(ts)
            cs = 1.0 + float(np.dot(te_prev, ts))
            self.pred.append(nb / max(cs, 1e-6))
            if kd == "round":
                if dmax <= tol:
                    nr = 1
                else:
                    step = 2.0 * math.acos(max(-1.0, 1.0 - tol / dmax))
                    nr = max(1, int(math.ceil(abs(th) / max(step, 1e-6))))
                self.nr.append(min(nr, 256))
            else:
                self.nr.append(0)

    def _cuts(self, d, steps=16):
        """the trimmed junctions (kind 'cut') at offset d, by continuation from d = 0"""
        J = {k: self.j0[k].copy() for k in range(self.n) if self.kind[k] == "cut"}
        if not J:
            return J
        for st in range(1, steps + 1):
            dd = d * st / steps
            offs = [_offset_piece(inf, dd) for inf in self.info]
            for k in J:
                q = _intersect(offs[k - 1], offs[k], J[k] + (d / steps) * self.pred[k])
                if q is None:
                    _refuse("topology", "two drafted faces part (no trim point)", word="solid")
                J[k] = q
        return J

    def ring(self, d):
        """-> (points (N, 2), face label per point: the face from point j to j + 1, column join per point: the faces
        on either side of point j are one smooth surface).  Labels: ('line' | 'arc' | 'round', k)."""
        if self.circle:
            inf = self.info[0]
            c, r, sense = inf[1], inf[2], inf[3]
            R = r + d * sense
            if R <= 1e-9 * max(r, 1e-12):
                _refuse("topology", "a drafted circle reaches its apex", word="solid")
            ang = inf[4] + sense * 2 * math.pi * np.concatenate([[0.0], inf[6]])
            P = c + R * np.stack([np.cos(ang), np.sin(ang)], 1)
            return P, [("arc", 0)] * len(P), [True] * len(P)
        cuts = self._cuts(d)
        start, end = [None] * self.n, [None] * self.n     # piece k's start / end point at offset d
        rounds = [None] * self.n
        for k in range(self.n):
            kd = self.kind[k]
            if kd == "cut":
                start[k] = cuts[k]
                end[k - 1] = cuts[k]
            elif kd == "g1":
                q = self.j0[k] + d * _right(self.t1[k])
                start[k] = q
                end[k - 1] = q
            else:
                n1 = _right(self.t1[k])
                nr = self.nr[k]
                pts = [self.j0[k] + d * _rot(n1, self.theta[k] * i / nr) for i in range(nr + 1)]
                end[k - 1] = pts[0]
                start[k] = pts[-1]
                rounds[k] = pts
        P, lab, cj = [], [], []
        for k in range(self.n):
            kd = self.kind[k]
            if kd == "round":
                pts = rounds[k]
                for i, q in enumerate(pts[:-1]):
                    P.append(q)
                    lab.append(("round", k))
                    cj.append(True)
                P.append(pts[-1])
                lab.append((self.info[k][0], k))
                cj.append(True)
            else:
                P.append(start[k])
                lab.append((self.info[k][0], k))
                cj.append(kd == "g1")
            inf = self.info[k]
            a, b = start[k], end[k]
            if inf[0] == "line":
                t0 = inf[2] - inf[1]
                if float(np.dot(b - a, t0)) <= 1e-12 * float(np.dot(t0, t0)):
                    _refuse("topology", "a drafted line piece shrinks to nothing", word="solid")
                continue
            c, r, sense = inf[1], inf[2], inf[3]
            R = r + d * sense
            if R <= 1e-9 * max(r, 1e-12):
                _refuse("topology", "a drafted arc reaches its axis", word="solid")
            ta = math.atan2(a[1] - c[1], a[0] - c[0])
            tb = math.atan2(b[1] - c[1], b[0] - c[0])
            sw0 = inf[5] - inf[4]
            sw = (tb - ta) % (2 * math.pi) if sense > 0 else -((ta - tb) % (2 * math.pi))
            if abs(sw - sw0) > math.pi or abs(sw) <= 1e-9:
                _refuse("topology", "a drafted arc piece flips or shrinks to nothing", word="solid")
            for f in inf[6]:
                tt = ta + f * sw
                P.append(c + R * np.array([math.cos(tt), math.sin(tt)]))
                lab.append(("arc", k))
                cj.append(True)
        return np.array(P), lab, cj


def _segments_cross(rings):
    """any two non-adjacent ring segments intersect (all loops of one section)"""
    segs, ids = [], []
    for li, R in enumerate(rings):
        n = len(R)
        for j in range(n):
            segs.append((R[j], R[(j + 1) % n]))
            ids.append((li, j, n))
    A = np.array([s[0] for s in segs])
    B = np.array([s[1] for s in segs])
    m = len(segs)
    if m < 4:
        return False
    d1 = B - A
    for i in range(m):
        li, j, n = ids[i]
        P, Q = A[i], B[i]
        r = Q - P
        den = r[0] * d1[:, 1] - r[1] * d1[:, 0]
        w = A - P
        t = (w[:, 0] * d1[:, 1] - w[:, 1] * d1[:, 0]) / np.where(den == 0, 1e-300, den)
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / np.where(den == 0, 1e-300, den)
        hit = (den != 0) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
        hit[i] = False
        for jj in np.nonzero(hit)[0]:
            lj, j2, n2 = ids[jj]
            if lj == li and ((j2 - j) % n in (1, n - 1)):
                continue
            return True
    return False


def draft_core(loop_pieces, depth, base, draft, tol_rel=LOFT_TOL, join="round"):
    """the drafted extrude in the sketch frame (z = 0 sketch, extrusion along z) -> dict(V, F side faces, caps =
    [(role, z, [index loops])], per side face label kind / tag / loop, join, rows).  join 'round' (OCC LocOpe_DPrism,
    CadQuery taper): a round where offset pieces part; 'miter': the side faces extended to their intersection (Fusion's
    taper: sharp corners)"""
    if join not in DRAFT_JOINS:
        raise ValueError(f"gf.solid(join={join!r}): one of {DRAFT_JOINS}")
    if not (isinstance(draft, numbers.Real) and math.isfinite(draft) and abs(draft) < math.pi / 2):
        raise ValueError(f"gf.solid(draft={draft!r}): |draft| must be < pi / 2")
    if depth == 0:
        raise ValueError("gf.solid: depth 0")
    z0, z1 = float(base), float(base) + float(depth)
    if min(z0, z1) < -1e-12 and max(z0, z1) > 1e-12:
        _refuse("split", "a drafted extrude on both sides of its sketch plane (the neutral plane)", word="solid")
    sigma = 1.0 if depth > 0 else -1.0
    tn = math.tan(draft)

    def dof(z):
        return -sigma * z * tn
    dvals = [dof(z0), dof(z1)]
    dsign = 1.0 if (dvals[0] + dvals[1]) > 0 else -1.0
    dmax = max(abs(dvals[0]), abs(dvals[1]))
    Ws = _draft_loops(loop_pieces)
    prof = np.vstack([loop_points(W, dense=True) for W in Ws])
    diag0 = float(np.linalg.norm(np.r_[prof.max(0)[:2] - prof.min(0)[:2] + 2 * dmax, z1 - z0]))
    tol = tol_rel * max(diag0, 1e-12)
    loops = [_DraftLoop(W, dsign, dmax, tol, join) for W in Ws]

    def rings_at(z):
        return [lp.ring(dof(z)) for lp in loops]
    r0, r1 = rings_at(z0), rings_at(z1)
    for rr in (r0, r1):
        if _segments_cross([_dedupe_ring(R) for R, _l, _c in rr]):
            _refuse("topology", "drafted loops intersect", word="solid")
    ring_len = sum(len(R) for R, _l, _c in r0)
    m = 1
    while True:
        if m * ring_len > MAX_CELLS:
            _refuse("size", f"the drafted solid's mesh needs {m * ring_len} cells (> {MAX_CELLS})", word="solid")
        zs = np.linspace(z0, z1, m + 1)
        rings = [rings_at(z) for z in zs]
        worst = 0.0
        for i in range(m):
            mid = rings_at(0.5 * (zs[i] + zs[i + 1]))
            for l in range(len(loops)):
                lin = 0.5 * (rings[i][l][0] + rings[i + 1][l][0])
                worst = max(worst, float(np.abs(mid[l][0] - lin).max()))
        if worst <= tol:
            break
        if m >= DRAFT_MAX_ROWS:
            _refuse("rows", f"a drafted corner path needs more than {DRAFT_MAX_ROWS} rows", word="solid")
        m *= 2
    for i in range(1, m):
        if _segments_cross([_dedupe_ring(R) for R, _l, _c in rings[i]]):
            _refuse("topology", "drafted loops intersect", word="solid")
    V, keyidx = [], {}

    def vid(p):
        key = (float(p[0]), float(p[1]), float(p[2]))
        if key not in keyidx:
            keyidx[key] = len(V)
            V.append(key)
        return keyidx[key]
    idx = [[[vid((q[0], q[1], zs[i])) for q in rings[i][l][0]] for l in range(len(loops))] for i in range(m + 1)]
    F, kind, tags, lid, join = [], [], [], [], set()
    allp = np.array(V)
    diag = float(np.linalg.norm(allp.max(0) - allp.min(0)))
    for l, lp in enumerate(loops):
        _P, lab, cj = r0[l]
        n = len(lab)
        for i in range(m):
            for j in range(n):
                j1 = (j + 1) % n
                a0, a1, b0, b1 = idx[i][l][j], idx[i][l][j1], idx[i + 1][l][j], idx[i + 1][l][j1]
                quad = [a0, a1, b1, b0]
                uq = []
                for q in quad:
                    if q not in uq:
                        uq.append(q)
                if len(uq) < 3:
                    continue
                kd, k = lab[j]
                Pq = allp[uq]
                if len(uq) == 4:
                    Tq = Pq[0] + Pq[2] - Pq[1] - Pq[3]
                    nq = np.cross(Pq[2] - Pq[0], Pq[1] - Pq[3])
                    nqn = float(np.linalg.norm(nq))
                    planar = nqn <= 1e-300 or abs(float(np.dot(Tq, nq))) / nqn <= 1e-9 * max(diag, 1e-12)
                    faces = [quad] if planar else [[a0, a1, b1], [a0, b1, b0]]
                    if not planar:
                        join.add((min(a0, b1), max(a0, b1)))
                else:
                    faces = [uq]
                for f in faces:
                    F.append(f)
                    kind.append(kd)
                    tags.append(lp.tags[k] if kd != "round" else 0)
                    lid.append(l)
                if i + 1 < m and b0 != b1:
                    join.add((min(b0, b1), max(b0, b1)))
                if cj[j1] and a1 != b1:
                    join.add((min(a1, b1), max(a1, b1)))
    V = np.array(V, dtype=np.float64)
    caps = [("bottom", z0, [_dedupe_idx(idx[0][l]) for l in range(len(loops))]),
            ("top", z1, [_dedupe_idx(idx[m][l]) for l in range(len(loops))])]
    vol = _draft_volume(V, F, caps, sigma)
    flip = vol < 0
    if flip:
        F = [f[::-1] for f in F]
    return dict(V=V, F=F, kind=kind, tags=tags, loop=lid, caps=caps, flip=flip, join=join, rows=m, diag=diag,
                volume=abs(vol), sigma=sigma)


def _dedupe_ring(R):
    keep = [0] + [j for j in range(1, len(R)) if np.any(R[j] != R[j - 1])]
    out = R[keep]
    if len(out) > 1 and np.all(out[0] == out[-1]):
        out = out[:-1]
    return out


def _dedupe_idx(lst):
    out = [lst[0]] + [q for j, q in enumerate(lst[1:], 1) if q != lst[j - 1]]
    if len(out) > 1 and out[0] == out[-1]:
        out = out[:-1]
    return out


def _draft_volume(V, F, caps, sigma):
    """signed volume of the side faces F + the caps (polygons with holes: z x signed area / 3).  The side faces as
    built face sigma x outward; caps oriented the same way have normal -z at z0 (`bottom`) and +z at z1 (`top`)
    whatever sigma is (outward at z0 is -sigma z)"""
    vol = signed_volume(V, F)
    for role, z, loops in caps:
        area = sum(_loop_area(V[lp][:, :2]) for lp in loops)
        vol += (-1.0 if role == "bottom" else 1.0) * z * area / 3.0
    return vol


# ===================================================================================================== Blender side
# Everything below runs only inside Blender (the gf runtime): bpy / procfunc / the pf and gf runtime modules are
# imported lazily.  Lowering of both words: PY + mesh island -- the sections / profile are realised once through GN
# (Store Named Attribute of the spline index + Curve to Mesh, every input pinned in NODE_INPUTS), the geometry is
# computed by the core above (float64), written as one bpy mesh (from_pydata), labelled (gf_role / gf_seg / gf_crv /
# gf_cax / smooth groups: geofunc_rt/edge_ops.py writers) and handed back as Object Info (edge_ops.handback).
V0_DEFAULTS = {"caps": False, "smooth": False, "samples": 8, "cuts": 0, "smoothness": 0, "shape": 0, "twist": 0,
               "interp": "SURFACE", "profile_shape": "SMOOTH", "flip": False, "ruled": False}
# the registry signature's keywords (geofunc_rt/registry.py WORDS["loft"]; tag= is popped by runtime._front)
BRIDGE_KEYS = ("cuts", "smoothness", "shape", "twist", "interp", "profile_shape")
SPLINE_ATTR = "_gfl_sp"


class _Unset:
    """a keyword the program did not write (v0 delegation passes exactly what was written)"""
    __slots__ = ()

    def __repr__(self):
        return "<unset>"


_UNSET = _Unset()


def _event(word, kind, detail=None):
    try:
        from .. import runtime as RT
        RT.STATE.recorder.event(word, kind, detail)
    except Exception:  # noqa: BLE001
        pass


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _is_point(p):
    return isinstance(p, (tuple, list)) and len(p) in (2, 3) and all(_is_num(c) for c in p)


def _at_default(v, d):
    """G5: a keyword written with its default value means the same as not writing it"""
    if isinstance(d, str):
        return isinstance(v, str) and v.upper() == d.upper()
    if isinstance(d, bool):
        return isinstance(v, (bool, numbers.Number)) and bool(v) == d
    return _is_num(v) and v == d


def _flatten(x):
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    return _cad.loops(x) if isinstance(x, (list, tuple)) else [x]


def _realize_splines(items):
    """GN values -> per spline: (points (n, 3) float64, cyclic, segment tag id).  Leaves the scene as it found it:
    the temporary object is deleted, procfunc's two node groups of the evaluation ('wrapper' + the uncached
    'to_mesh_object' top group) are removed, the active object and the selection restored."""
    import bpy
    from .. import _core as pf
    from .._core.nodes.util.bpy_node_info import NodeDataType
    from .. import edge_ops as E
    from .. import rt_base
    geo = pf.nodes.geo
    vl = bpy.context.view_layer
    act = vl.objects.active.name if vl.objects.active is not None else None
    sel = [o.name for o in bpy.context.selected_objects]
    groups_before = {ng.name for ng in bpy.data.node_groups}
    joined = items[0] if len(items) == 1 else geo.join_geometry(list(items))
    tagged = geo.store_named_attribute(joined, name=SPLINE_ATTR, value=geo.input_index(), domain="CURVE",
                                       data_type=NodeDataType("INT"))
    ob = None
    try:
        ob = rt_base.item(pf.nodes.execute.execute.to_mesh_object(geo.curve_to_mesh(tagged)))
        md = E.MeshData(ob.data)
        sp = md.point_int(SPLINE_ATTR)
        sg = md.point_int(E.ATTR["seg"])
        if sp is None:
            raise TypeError("gf.loft / solid: a section / profile piece is not a curve")
        out = []
        for s in np.unique(sp):
            idx = np.nonzero(sp == s)[0]
            ne = int(np.count_nonzero((sp[md.E[:, 0]] == s) & (sp[md.E[:, 1]] == s)))
            tag = int(sg[idx[0]]) if sg is not None and len(idx) else 0
            out.append((md.V[idx].copy(), len(idx) > 2 and ne == len(idx), tag))
        return out
    finally:
        if ob is not None:
            E._drop_obj(ob)
        for _pass in range(4):                       # the wrapper group uses the top group: wrapper first
            gone = False
            for ng in list(bpy.data.node_groups):
                if ng.name not in groups_before and ng.users == 0 and \
                        (ng.name.startswith("wrapper") or ng.name.startswith("to_mesh_object")):
                    bpy.data.node_groups.remove(ng)
                    gone = True
            if not gone:
                break
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        for nm in sel:
            o = bpy.data.objects.get(nm)
            if o is not None and o.name in vl.objects:
                o.select_set(True)
        vl.objects.active = bpy.data.objects.get(act) if act is not None else None


def _fit_circle3(P):
    """3-D points on one circle -> (centre, radius, normal) or None"""
    c0 = P.mean(0)
    Q = P - c0
    _u, sv, vt = np.linalg.svd(Q, full_matrices=False)
    n = vt[2]
    ex, ey = vt[0], vt[1]
    xy = np.stack([Q @ ex, Q @ ey], 1)
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy * xy).sum(1)
    (a0, a1, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    R2 = c + a0 * a0 + a1 * a1
    if not (R2 > 0 and math.isfinite(R2)):
        return None
    R = math.sqrt(R2)
    cen = c0 + a0 * ex + a1 * ey
    res = np.abs(np.linalg.norm(P - cen, axis=1) - R).max()
    off = np.abs((P - cen) @ n).max()
    scale = max(float(np.abs(P).max()), 1e-12)
    if res > CIRC_FIT_REL * R + FLOAT_POS * scale or off > CIRC_FIT_REL * R + FLOAT_POS * scale:
        return None
    return cen, R, n


def _spline_piece(P, cyclic, tag, word):
    """one realised spline -> a make_wire piece description"""
    P = np.asarray(P, dtype=np.float64)
    if not cyclic:
        # collinear points are a line (edge_ops.segment_kind's rule)
        a, b = P[0], P[-1]
        L = float(np.linalg.norm(b - a))
        if len(P) == 2 or (L > 0 and float(np.linalg.norm(np.cross(P - a, (b - a) / L), axis=1).max())
                           <= FLOAT_POS * max(float(np.abs(P).max()), 1e-12)):
            return ("line", tuple(a), tuple(b), tag)
    fit = _fit_circle3(P) if len(P) >= 3 else None
    if fit is None:
        _refuse("curve", "a piece that is neither a line nor a circular arc (Bezier / spline / polyline piece)",
                word=word)
    c, r, n = fit
    ex = (P[0] - c) / np.linalg.norm(P[0] - c)
    ey = np.cross(n, ex)
    ang = np.unwrap(np.arctan2((P - c) @ ey, (P - c) @ ex))
    if len(ang) > 1 and ang[1] < ang[0]:
        n, ey = -n, -ey
        ang = -ang
    if cyclic:
        if not np.all(np.diff(ang) > 0) or ang[-1] >= 2 * math.pi:
            _refuse("curve", "a closed piece that is not a circle traversed once", word=word)
        return ("circle", tuple(c), r, tuple(ex), tuple(ey), ang[1:], tag)
    if not np.all(np.diff(ang) > 0):
        _refuse("curve", "an arc piece that is not monotone", word=word)
    return ("arc", tuple(c), r, tuple(ex), tuple(ey), 0.0, float(ang[-1]), ang[1:-1], tag)


def _mc_spec(x):
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        return x if isinstance(x, _mc.Spec) else None
    except Exception:  # noqa: BLE001
        return None


def _section_pieces(sec, word="loft"):
    """a loft section -> piece descriptions (world frame).  A closed list of 3-D points = a polyline; a MeshCoder
    point-list curve (gf.bezier with vector handles, closed) the same; GN profile values (gf.line / arc / circle /
    polygon / rect pieces, placed) realised; anything else refused."""
    if isinstance(sec, (list, tuple)) and len(sec) >= 3 and all(_is_point(p) for p in sec):
        pts = [tuple(float(c) for c in p) + (0.0,) * (3 - len(p)) for p in sec]
        if np.linalg.norm(np.subtract(pts[0], pts[-1])) <= WELD:
            pts = pts[:-1]
        return [("line", pts[i], pts[(i + 1) % len(pts)], 0) for i in range(len(pts))]
    sp = _mc_spec(sec)
    if sp is not None:
        if sp.kind == "bezier" and str(sp.a.get("handles", "")).upper() == "V" and sp.a.get("closed") and not sp.ops:
            return _section_pieces([tuple(p) for p in sp.a["points"]], word)
        _refuse("curve", f"a MeshCoder {sp.kind} curve is not a CAD loft section (write gf.polygon / gf.circle ...)",
                word=word)
    items = _flatten(sec)
    for it in items:
        if _mc_spec(it) is not None or _is_point(it) or _is_num(it):
            _refuse("curve", "a section mixes MeshCoder curves / points with GN pieces", word=word)
    return [_spline_piece(P, cyc, tag, word) for P, cyc, tag in _realize_splines(items)]


def _build_object(V, F, word):
    import bpy
    from .. import edge_ops as E
    me = bpy.data.meshes.new(E._nm("lm"))
    me.from_pydata([tuple(float(c) for c in v) for v in V], [], [list(map(int, f)) for f in F])
    me.update()
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _label(ob, roles, segs, crv, cax, join, word):
    """gf_role / gf_seg / gf_crv + gf_cax / smooth groups on the island mesh (spec 6.1)"""
    from .. import edge_ops as E
    from .. import sel as S
    me = ob.data
    md = E.MeshData(me)
    E._write_attr(me, E.ATTR["role"], "FACE", "INT", np.array([S.ROLES[r] for r in roles], dtype=np.int64))
    E._write_attr(me, E.ATTR["seg"], "FACE", "INT", np.asarray(segs, dtype=np.int64))
    crv = np.asarray(crv, dtype=np.int64)
    E.write_circles(me, E.MeshData(me), crv == 1, np.asarray(cax, dtype=np.float64).reshape(-1, 3), flat=crv == -1)
    md = E.MeshData(me)
    jm = np.zeros(md.n_edges, dtype=bool)
    if join:
        keys = {(int(a), int(b)) for a, b in join}
        lo = np.minimum(md.E[:, 0], md.E[:, 1])
        hi = np.maximum(md.E[:, 0], md.E[:, 1])
        jm = np.array([(int(a), int(b)) in keys for a, b in zip(lo, hi)], dtype=bool)
    E.label_groups(me, md, jm)


def _canon_exit(ob):
    """spec 8.1: the island exit in canonical element order -- geofunc_rt/words/query.canon_exit, THE exit order of every island word (since"""
    from . import query
    query.canon_exit(ob.data)


def _finish(ob, like=None):
    from .. import edge_ops as E
    _canon_exit(ob)
    return E.handback(ob, like=like)


# ------------------------------------------------------------------------------------------------ loft@v1
def _flag01(name, v):
    """a bool (or the ints 0 / 1, as gf_ns._flag) -> bool, else TypeError"""
    if isinstance(v, bool):
        return v
    if isinstance(v, numbers.Integral) and v in (0, 1):
        return bool(v)
    raise TypeError(f"gf.loft({name}=): True or False, got {v!r}")


def v0_occ_sections(sections):
    """True when v0's OCC modes (ruled=True / smooth=True) accept `sections`: every section a closed polyline (a closed list of 3-D points, or a MeshCoder bezier with vector handles) after runtime.loft_v0's dual conversion, read by 's own _section_points (consecutive duplicates dropped, a closing point dropped), all with ONE point count (v0 joins them point by point)."""
    from .. import runtime as RT
    from ..edge_ops import layer as _layer
    M = _layer("mc")
    if not isinstance(sections, (list, tuple)) or len(sections) < 2:
        return False
    n = None
    for sec in sections:
        try:
            d = None
        except Exception:  # noqa: BLE001  (outside a program: no dual table)
            d = None
        try:
            pts = M._section_points(M._as_section(d if d is not None else sec))
        except (TypeError, ValueError, KeyError, AttributeError):
            return False
        if n is None:
            n = len(pts)
        elif len(pts) != n:
            return False
    return True


def loft_v1(sections, **kw):
    """gf.loft@v1 = v0 + OCC's section resampling ( feature `resampling`)."""
    from .. import runtime as RT
    spine = kw.pop("spine", None)
    if spine is not None and not isinstance(spine, _Unset):
        # sections framed along the spine (geofunc_rt/words/organic.py
        # spine_sections: rotation-minimising frames, each section placed point by point), then lofted as the closed
        # 3-D point lists they now are -- every rule below applies to them unchanged
        from . import organic
        sections = organic.spine_sections(sections, spine)
        _event("loft", "spine", f"{len(sections)} sections")
    unknown = sorted(set(kw) - set(V0_DEFAULTS))
    if unknown:
        raise TypeError(f"gf.loft: unexpected keyword(s) {unknown}")
    ruled = _flag01("ruled", kw["ruled"]) if "ruled" in kw else False
    smooth_v = kw.get("smooth", False)
    if not (ruled or bool(smooth_v)) or v0_occ_sections(sections):
        return RT.loft_v0(sections, **kw)
    # ---- the resampling path: the OCC modes on sections v0 refuses
    if ruled and bool(smooth_v):
        raise TypeError("gf.loft(ruled=True): smooth belongs to the smooth loft (modes do not mix)")
    smooth = False if ruled else _flag01("smooth", smooth_v)
    mixed = [k for k in BRIDGE_KEYS if k in kw and not _at_default(kw[k], V0_DEFAULTS[k])]
    if ruled and "samples" in kw and not _at_default(kw["samples"], V0_DEFAULTS["samples"]):
        mixed.append("samples")
    if mixed:
        raise TypeError(f"gf.loft({'ruled' if ruled else 'smooth'}=True): {', '.join(mixed)} belong to "
                        f"{'the bridge / smooth lofts' if ruled else 'the bridge loft'} (modes do not mix)")
    caps = _flag01("caps", kw.get("caps", False))
    flip = _flag01("flip", kw.get("flip", False))
    samples = kw.get("samples", V0_DEFAULTS["samples"])
    rows = 1
    if smooth:
        rows = max(1, int(samples))
        if rows > SMOOTH_MAX_ROWS:
            _refuse("rows", f"samples > {SMOOTH_MAX_ROWS}")
    if not isinstance(sections, (list, tuple)) or len(sections) < 2:
        _refuse("sections", "at least two sections")
    pieces = [_section_pieces(sec, "loft") for sec in sections]
    try:
        mesh, info, _secs = loft_core(pieces, ruled, caps, min_rows=rows)
    except Refused as e:
        _event("loft", f"refuse:{e.reason}", str(e)[:200])
        raise
    _event("loft", "resample_" + info["mode"], f"{info['method']} K={info['pieces']} rows={info['rows']} "
                                              f"cols={info['cols']}")
    F = [f[::-1] for f in mesh["F"]] if flip else mesh["F"]
    ob = _build_object(mesh["V"], F, "loft")
    try:
        _label(ob, mesh["role"], mesh["seg"], mesh["crv"], mesh["cax"], mesh["join"], "loft")
    except Exception as exc:  # noqa: BLE001  labels are best effort (edge_ops.twin's rule); geometry unchanged
        _event("loft", "attr_fail", f"{type(exc).__name__}: {exc}"[:200])
    return _finish(ob)


# ------------------------------------------------------------------------------------------------ solid@v1
def _euler(rot):
    rx, ry, rz = (float(v) for v in rot)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _profile_loops(profiles):
    """the profile's pieces (sketch plane z = 0) chained into closed loops -> [piece descriptions per loop]"""
    items = _flatten(profiles)
    for it in items:
        if _mc_spec(it) is not None or _is_point(it) or _is_num(it):
            _refuse("curve", "a drafted profile takes GN profile pieces (gf.line / arc / circle / polygon / rect)",
                    word="solid")
    pcs = [_spline_piece(P, cyc, tag, "solid") for P, cyc, tag in _realize_splines(items)]
    for p in pcs:
        pts = [p[1], p[2]] if p[0] == "line" else [p[1]]
        if any(abs(q[2]) > WELD for q in pts) or (p[0] != "line" and abs(abs(p[3][2]) + abs(p[4][2])) > 1e-6):
            _refuse("nonplanar", "a profile piece off the sketch plane z = 0", word="solid")

    def ends(p):
        if p[0] == "line":
            return np.asarray(p[1]), np.asarray(p[2])
        c, r, ex, ey = np.asarray(p[1]), p[2], np.asarray(p[3]), np.asarray(p[4])
        return (c + r * (math.cos(p[5]) * ex + math.sin(p[5]) * ey),
                c + r * (math.cos(p[6]) * ex + math.sin(p[6]) * ey))
    loops, used = [], [False] * len(pcs)
    for i, p in enumerate(pcs):
        if used[i]:
            continue
        used[i] = True
        if p[0] == "circle":
            loops.append([p])
            continue
        loop = [p]
        a0, cur = ends(p)
        for _ in range(len(pcs)):
            if np.linalg.norm(cur - a0) <= WELD:
                break
            nxt = None
            for j, q in enumerate(pcs):
                if used[j] or q[0] == "circle":
                    continue
                qa, qb = ends(q)
                if np.linalg.norm(qa - cur) <= WELD:
                    nxt, cur = j, qb
                    break
                if np.linalg.norm(qb - cur) <= WELD:
                    nxt, cur = j, qa
                    break
            if nxt is None:
                _refuse("open", "a profile loop does not close", word="solid")
            used[nxt] = True
            loop.append(pcs[nxt])
        if np.linalg.norm(cur - a0) > WELD:
            _refuse("open", "a profile loop does not close", word="solid")
        loops.append(loop)
    return loops


def _fill_ngons(loops_xy):
    """GN Fill Curve in mode N-gons (the node gf.solid's caps come from: .face) on closed POLY loops of 2-D points, evaluated once on a temporary curve object -> faces as index lists into the concatenated input points."""
    import bpy
    from .. import edge_ops as E
    vl = bpy.context.view_layer
    act = vl.objects.active.name if vl.objects.active is not None else None
    sel = [o.name for o in bpy.context.selected_objects]
    P = np.concatenate([np.asarray(lp, dtype=np.float64)[:, :2] for lp in loops_xy])
    cu = bpy.data.curves.new(E._nm("gfl_cap"), "CURVE")
    cu.dimensions = "3D"
    for lp in loops_xy:
        sp = cu.splines.new("POLY")
        sp.points.add(len(lp) - 1)
        for i, q in enumerate(lp):
            sp.points[i].co = (float(q[0]), float(q[1]), 0.0, 1.0)
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(cu.name, cu)
    ng = bpy.data.node_groups.new(cu.name, "GeometryNodeTree")
    ev = None
    try:
        bpy.context.scene.collection.objects.link(ob)
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
        fc = ng.nodes.new("GeometryNodeFillCurve")
        fc.inputs["Mode"].default_value = "N-gons"
        if "Group ID" in fc.inputs:                  # Blender >= 4.3: one group (every loop of the cap together)
            fc.inputs["Group ID"].default_value = 0
        ng.links.new(gi.outputs[0], fc.inputs[0])
        ng.links.new(fc.outputs[0], go.inputs[0])
        md = ob.modifiers.new("gfl_cap", "NODES")
        md.node_group = ng
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        Q = np.array([tuple(v.co)[:2] for v in me.vertices], dtype=np.float64).reshape(-1, 2)
        faces = [list(pl.vertices) for pl in me.polygons]
    finally:
        if ev is not None:
            ev.to_mesh_clear()
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(cu)
        bpy.data.node_groups.remove(ng)
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        for nm in sel:
            o = bpy.data.objects.get(nm)
            if o is not None and o.name in vl.objects:
                o.select_set(True)
        vl.objects.active = bpy.data.objects.get(act) if act is not None else None
    scale = max(float(np.abs(P).max()), 1e-12)
    vmap = []
    for q in Q:
        dd = np.linalg.norm(P - q, axis=1)
        k = int(np.argmin(dd))
        if dd[k] > FLOAT_POS * scale:
            _refuse("topology", "the cap's Fill Curve made a point that is not a section point (crossing loops)",
                    word="solid")
        vmap.append(k)
    if len(set(vmap)) != len(vmap) or len(vmap) != len(P):
        _refuse("topology", "the cap's Fill Curve merged / dropped section points", word="solid")
    return [[vmap[k] for k in f] for f in faces]


def _cap_faces(V, loops_idx, normal_sign):
    """one cap: a single loop -> one n-gon; loops with holes -> the section's Fill Curve N-gons (spec 5.3:
    the GN Fill Curve node, mode N-gons, on the cap's loops -- _fill_ngons; the faces gf.solid's caps have);
    every face oriented so that its normal is normal_sign x (+z) in the sketch frame"""
    if len(loops_idx) == 1:
        lp = list(loops_idx[0])
        area = _loop_area(V[lp][:, :2])
        if (area > 0) != (normal_sign > 0):
            lp = lp[::-1]
        return [lp]
    flat = [int(q) for lp in loops_idx for q in lp]
    out = []
    for f in _fill_ngons([V[list(lp)][:, :2] for lp in loops_idx]):
        idx = [flat[k] for k in f]
        area = _loop_area(V[idx][:, :2])
        if area == 0:
            continue
        if (area > 0) != (normal_sign > 0):
            idx = idx[::-1]
        out.append(idx)
    return out


def solid_v1(profiles, depth, *, base=_UNSET, at=_UNSET, rotation=_UNSET, draft=_UNSET, twist_angle=_UNSET,
             join=_UNSET, **kw):
    """gf.solid@v1: draft = 0 and twist_angle = 0 (written or not, G5) -> pf.shape.solid called exactly as v0 calls
    it (the arguments as written); draft != 0 -> the drafted extrude (module docstring), join='round' (default: OCC /
    CadQuery's taper) or 'miter' (the side faces extended to their intersections: Fusion's taper; a keyword of
    the registry signature); twist_angle != 0 -> the helix / sweep module's feature (not here)"""
    if twist_angle is not _UNSET and not _at_default(twist_angle, 0):
        raise NotImplementedError("gf.solid(twist_angle=): the helix / sweep word module's feature (cad_sweep), "
                                  "not cad_loft")
    if join is not _UNSET and join not in DRAFT_JOINS:
        raise ValueError(f"gf.solid(join={join!r}): one of {DRAFT_JOINS}")
    if draft is _UNSET or _at_default(draft, 0):
        if join is not _UNSET and join != "round":
            raise TypeError("gf.solid(join=): the corner join of a draft; without draft= it means nothing")
        from ..edge_ops import layer as _layer
        _shape = _layer("shape")
        given = dict(kw)
        for nm, v in (("base", base), ("at", at), ("rotation", rotation)):
            if v is not _UNSET:
                given[nm] = v
        return _shape.solid(profiles, depth, **given)
    base = 0.0 if base is _UNSET else base
    at = (0.0, 0.0, 0.0) if at is _UNSET else at
    rotation = (0.0, 0.0, 0.0) if rotation is _UNSET else rotation
    if kw:
        raise TypeError(f"gf.solid(draft=): unexpected keyword(s) {sorted(kw)}")
    for nm, v in (("depth", depth), ("base", base), ("draft", draft)):
        if not _is_num(v):
            raise TypeError(f"gf.solid(draft=): {nm} must be a number, got {type(v).__name__}")
    if not (all(_is_num(c) for c in at) and all(_is_num(c) for c in rotation)):
        raise TypeError("gf.solid(draft=): at / rotation must be numbers")
    loops = _profile_loops(profiles)
    try:
        m = draft_core(loops, float(depth), float(base), float(draft), join="round" if join is _UNSET else join)
    except Refused as e:
        _event("solid", f"refuse:{e.reason}", str(e)[:200])
        raise
    _event("solid", "draft", f"rows={m['rows']} loops={len(loops)}")
    V = m["V"]
    F = list(m["F"])
    role = ["side"] * len(F)
    segs = list(m["tags"])
    crv = [(-1 if k == "line" else 1) for k in m["kind"]]
    sig = m["sigma"]
    for rl, _z, lps in m["caps"]:
        cf = _cap_faces(V, lps, -sig if rl == "bottom" else sig)
        F += cf
        role += [rl] * len(cf)
        segs += [0] * len(cf)
        crv += [-1] * len(cf)
    R = _euler(rotation)
    Vw = V @ R.T + np.asarray([float(c) for c in at] + [0.0] * (3 - len(at)))[:3]
    axis = tuple(float(x) for x in R[:, 2])
    cax = [axis if c == 1 else (0.0, 0.0, 0.0) for c in crv]
    ob = _build_object(Vw, F, "solid")
    try:
        _label(ob, role, segs, crv, cax, m["join"], "solid")
    except Exception as exc:  # noqa: BLE001
        _event("solid", "attr_fail", f"{type(exc).__name__}: {exc}"[:200])
    return _finish(ob)


IMPLEMENTATIONS = {"loft": {"v1": loft_v1}, "solid": {"v1": solid_v1}}
for _w, _vs in IMPLEMENTATIONS.items():
    for _f in _vs.values():
        _f._gf_impl = f"gf_words.cad_loft.{_w}_v1"

_ISLAND = {
    "realise (profile / sections)": {
        "GeometryNodeJoinGeometry": {"Geometry": "the pieces in order"},
        "GeometryNodeStoreNamedAttribute": {"Selection": True, "Name": SPLINE_ATTR,
                                            "Value": "Index (GeometryNodeInputIndex)", "domain": "CURVE",
                                            "data_type": "INT"},
        "GeometryNodeCurveToMesh": {"Profile Curve": None, "Fill Caps": False, "Scale": 1.0},
        "read": "edge_ops.MeshData: points per spline (index order), cyclic = edges == points, gf_seg per spline"},
    "island": {"mesh": "bpy.data.meshes.new + from_pydata(V float64 -> float32, no edges, faces as built) + update()",
               "labels": "edge_ops._write_attr gf_role / gf_seg (FACE INT), edge_ops.write_circles gf_crv / gf_cax, "
                         "edge_ops.label_groups gf_sg / gf_sga / gf_sgt",
               "exit": "query.canon_exit (spec 8.1 canonical order; THE island exit order)",
               "handback": "GeometryNodeObjectInfo {As Instance: False, transform_space: RELATIVE} "
                           "(edge_ops.handback)"},
}
NODE_INPUTS = {
    "loft": {"v0": "runtime.loft_v0, the arguments as written (bridge mode; OCC modes on cad_loft.v0_occ_sections)",
             **_ISLAND,
             "constants": {"PERCENT": PERCENT, "CONFUSION": CONFUSION, "VTOL": VTOL, "WELD": WELD,
                           "PREC_REL": PREC_REL, "TIE_REL": TIE_REL,
                           "NA_AXIS": NA_AXIS,
                           "precision bands": "every discrete matching decision refused (tie) within the noise "
                                              "the sections' precision implies (cad_loft.SecPrec per section: "
                                              "PREC_REL x the section's largest coordinate, in-plane PREC_REL x its "
                                              "largest non-constant coordinate, normal NA_AXIS when axis-planar; "
                                              "cad_loft._band)",
                           "LOFT_TOL": LOFT_TOL, "MAX_DIV": MAX_DIV, "SMOOTH_MAX_SECTIONS": SMOOTH_MAX_SECTIONS,
                           "SMOOTH_MAX_ROWS": SMOOTH_MAX_ROWS, "smooth rows per gap": "max(1, int(samples)) (v0's reading) as a floor, 3+ sections only; grown to tol",
                           "mesh tol": "max(LOFT_TOL x diag, 0.5 x the sections' largest chord error)",
                           "planar quad test": "|T . n| / |n| <= 1e-9 x diag (else two triangles, diagonal a0-b1)"}},
    "solid": {"v0": "pf.shape.solid (draft = 0, twist_angle = 0: unchanged)", **_ISLAND,
              "caps": "one loop: one n-gon; holes: the section's Fill Curve N-gons (GeometryNodeFillCurve {Curve: "
                      "the cap loops as cyclic POLY splines, Mode: 'N-gons', Group ID: 0 (one group)}, evaluated "
                      "once: cad_loft._fill_ngons)",
              "constants": {"LOFT_TOL": LOFT_TOL, "DRAFT_MAX_ROWS": DRAFT_MAX_ROWS, "WELD": WELD,
                            "DRAFT_JOINS": DRAFT_JOINS,
                            "G1 junction": "turn <= 2e-3 rad", "round segments": "ceil(turn / (2 acos(1 - tol / "
                            "|d|max))), <= 256", "trim continuation steps": 16}},
}
SEMANTICS = {
    "loft": "v1 = v0 + OCC section resampling. v0 unchanged (delegated, the arguments as written) on every input "
            "v0 accepts: the bridge mode (neither ruled=True nor smooth=True: MeshCoder bridge_edge_loops replay; "
            "ruled=False written = not written) and the two OCC modes on sections v0 takes. The OCC modes on the "
            "sections v0 refuses (GN profiles of line / arc / circle pieces placed with gf.place, polylines of "
            "different counts): OCC BRepOffsetAPI_ThruSections(solid=caps, ruled) as CadQuery 2.8's Workplane.loft "
            "calls it -- each section ONE closed planar loop (a gf.circle = one circle edge, seam at its local +X; "
            "a polygon / point list = one line edge per side); BRepFill_CompatibleWires: different piece counts or "
            "all-C1 sections -> SameNumberByPolarMethod (rays from each section's barycentre through the other "
            "sections' vertices, 10 % snap to piece ends, else a split), else ComputeOrigin (start vertex and "
            "direction by summed vertex distances); ruled=True or two sections: straight rulings between equal "
            "normalised natural parameters (length on lines, angle on arcs) of matched pieces; smooth=True through "
            "3+ sections: every ruling's path OCC's B-spline fit of degree min(3, n - 1) at uniform parameters j / "
            "(n - 1) (CadQuery: SetMaxDegree 3, IsoParametric, C2): the interpolant (uniform knots), except that "
            "from 5 sections OCC keeps the first pole count from degree + 1 (uniform knots) that fits the sections "
            "within its absolute tolerance -- taken where the sections lie on a fewer-pole spline exactly or "
            "within OCC's pres3d 1e-6 applied to the word's own input values, refused (approx) where the "
            "realisation noise leaves that choice open and it changes the surface by more than 2.5e-5 x diag; at "
            "least max(1, int(samples)) rows per section gap (two sections: smooth=True = ruled=True, one surface, "
            "one mesh); every discrete matching decision taken at the sections' precision (per section: PREC_REL x "
            "its coordinates' magnitude, in-plane / along the normal; GN sections are float32), else refused "
            "(tie); mesh within max(LOFT_TOL = 2.5e-5 x diag, half the sections' own chord error) of that surface "
            "(curved pieces keep the profile's own vertices; twisted cells subdivided and verified); caps = the "
            "end sections as n-gons, faces outward, flip reverses them; labels gf_role side / start / end, gf_seg "
            "from section 1's pieces, gf_crv / gf_cax, smooth groups; refusals refuse:loft(sections | curve | open "
            "| loops | nonplanar | degenerate | tie | selfcross | ray_miss | ambiguous | compat | twist | rows | "
            "size: > MAX_CELLS = 2^21 mesh cells or > MAX_PIECES = 1024 pieces in a section); bridge keywords / "
            "samples with ruled=True, ruled with smooth, one-ended caps on this path: TypeError",
    "solid": "v1: draft = 0 -> v0 (pf.shape.solid); draft = a != 0 -> the section at signed distance s along the "
             "extrusion from the sketch plane is the profile region's exact distance offset by -s tan(a) (lines "
             "shifted, arcs r -+ d, trimmed where offset pieces overlap, a round of radius |d| about the vertex where "
             "they part: the cone LocOpe_DPrism builds; join='miter': extended to their intersection there instead, "
             "Fusion's sharp taper); faces = planes / cones (rows only where a trimmed corner "
             "with an arc sweeps a curve); holes drafted the same way (the region offset); caps n-gons, with holes the "
             "section's Fill Curve N-gons; refused: both sides of the "
             "sketch plane (split), topology changes, non-line / arc pieces, > DRAFT_MAX_ROWS rows (rows) or > "
             "MAX_CELLS mesh cells (size)",
}
