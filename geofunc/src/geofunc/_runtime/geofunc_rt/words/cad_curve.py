"""ellipse(rx, ry, *, at=(0, 0), angle=0, start=None, sweep=None)
    The parametric point list P(t) = at + R(angle) (rx cos t, ry sin t), t uniform: the whole ellipse (start = sweep =
    None, a cyclic curve: GN Curve Circle radius 1 -> Transform (scale (rx, ry, 1), rotation (0, 0, angle),
    translation (at, 0))) or the arc t in [start, start + sweep] (sweep < 0: clockwise; GN Curve Arc radius 1 ->
    the same Transform).  t is the ellipse's own parameter (eccentric anomaly), as OCC's gp_Elips / Onshape's
    elliptical arcs parameterise it.  Segments: n = ceil(|sweep| / (2 acos(1 - CURVE_TOL))) (235 for a whole ellipse:
    chord error <= CURVE_TOL x max(rx, ry)), at least ELLIPSE_MIN_SEGMENTS.  rx, ry > 0 (either may be the larger);
    refused: a non-positive radius, start without sweep (or sweep without start), sweep == 0 or |sweep| >= 2 pi, a 3-D
    at.  Absorbs MeshCoder's oval through the dual record `mc_oval_dual` (since geofunc_rt/runtime.py
    records the Spec on the plain call's value; its MeshCoder consumers realise pf.shape.oval).

text(s, size, *, at=(0, 0), angle=0, font='bfont', align='center')
    (`at` = the pen origin, `angle` = the baseline direction in radians: one Transform Geometry
    after Set Spline Resolution, only when either is not its default -- the default call builds exactly the nodes it
    built before.)
    `size` is the font's EM (units-per-em square), the size OCC / CadQuery (fontsize), Onshape (text height / 0.72) and
    OpenSCAD (size / 0.72) all scale glyphs by.  Blender's String to Curves scales a font by its bounding box instead
    (FreeType face->bbox = the 'head' table's yMax - yMin), so the node's Size is size x k, k = (yMax - yMin) /
    unitsPerEm read from the pinned file (font_em_factor; Bfont: k = 1, its Type 1 data has FontMatrix 0.001 and no
    FontBBox: measured, every Bfont glyph's outline at size 1 spans its PFB bounds / 1000).
    String to Curves (Size = size x k, spacings 1, Text Box Width / Height 0, align_x = LEFT / CENTER / RIGHT from align,
    align_y = TOP_BASELINE: the first line's baseline on y = 0, Overflow OVERFLOW, pivot BOTTOM_LEFT, font = the
    pinned font file) -> Realize Instances -> Set Spline Resolution (TEXT_RESOLUTION): the glyph outlines (Bezier
    curves) as a Profile; its consumer fills it (`solid` / `fill`: Fill Curve N-gons, even-odd holes).  `font` names a
    face of the font store (font_store(): $GF_FONT_STORE, else the package's fonts/ = FONT_STORE_DEFAULT; store.json:
    face -> sha1 of the file; the file's sha1 is checked when it is first loaded in a process) or 'bfont' (Blender's
    built-in Type 1 font, embedded in the binary).
    Characters: every character of s must have a glyph in the font -- a store face: a
    non-zero glyph id in the Unicode cmap FreeType selects (font_cmap: the last UCS-4 subtable (3, 10) / (0, 4), else
    the last Unicode one); Bfont: BFONT_RANGES (the PFB's glyph names by the Adobe Glyph List, as FreeType's Type 1
    driver maps them).  Blender silently DROPS a character the font lacks (a store face) or draws it from a fallback
    font of datafiles/fonts at another scale (Bfont), so such a string is refused, never approximated.  Control
    characters (C0 incl. tab / newline, DEL, C1) and the Unicode line / paragraph separators are refused: v1 text is
    one line (Blender's line advance / tab stops are not any source kernel's; no source line spacing is probed).
    Refused: a non-string / blank s, a control or line-break character, a character without a glyph, size <= 0, an
    unknown face / align, a store or pinned file that is missing, a store file whose sha1 differs.  Which source rows
    may use it is decided by a glyph probe (rows whose source
    font is not in the store stay refused).
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import struct
from .. import _names

VERSION = "gf_cad_curve-2026-10-20a"

CURVE_TOL = 9e-5          # chord error of every curve word's polyline <= CURVE_TOL x R (R: the curve's own radius;
#                           R <= the profile's diameter <= the solid's diagonal: the 1e-4 x diag probe line with 10 %
#                           margin for float32 and the reference's own discretisation)
SPLINE_RES_MAX = 256      # evaluated segments per Bezier piece (the cap; an event is recorded when it binds)
ELLIPSE_MIN_SEGMENTS = 2  # an elliptical arc keeps at least one interior point (edge twins: a curved segment)
TEXT_RESOLUTION = 48      # evaluated segments per glyph Bezier segment (measured: <= 4e-5 em)
PARAMS = ("centripetal", "chord")
ALIGN = {"left": "LEFT", "center": "CENTER", "right": "RIGHT"}
TEXT_ALIGN_Y = "TOP_BASELINE"
BFONT = "bfont"
# the font store is data of the runtime package, addressed relative to it: <payload>/fonts
# (this file is <payload>/geofunc_rt/words/cad_curve.py).  $GF_FONT_STORE still relocates it (the runner sets it to the
# same directory); no user path is a default.
#
FONT_STORE_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(_names.__file__))),
                                  "fonts")   # <payload>/fonts beside the runtime package
FONT_STORE_ENV = "GF_FONT_STORE"
ZERO_REL = 1e-12          # x R: a chord / tangent shorter than this is zero (refused)

EVENTS: list = []         # (word, kind, detail): cap bindings etc. (also forwarded to the gf recorder when present)
# keyword-only parameters an implementation takes beyond the registry signature; 
# none -- span= is in the registry signature
PROPOSED_PARAMS = {}


def reset():
    """per program (geofunc_rt/runtime.reset, ): the event list (it grew over every program of a worker before)"""
    EVENTS.clear()


# ===================================================================================================== helpers
def _event(word, kind, detail=None):
    EVENTS.append((word, kind, detail))
    try:
        from .. import runtime as _rt
        _rt.STATE.recorder.event(word, kind, detail)
    except Exception:  # noqa: BLE001  (conda interpreter / no runtime: the local list only)
        pass


def _num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def _vec(v, what, dims=(2, 3)):
    try:
        t = tuple(v)
    except TypeError:
        raise TypeError(f"{what}: a tuple of numbers, got {type(v).__name__}") from None
    if len(t) not in dims or not all(_num(c) for c in t):
        raise TypeError(f"{what}: {len(dims) == 1 and dims[0] or '2 or 3'} finite numbers, got {v!r}")
    return tuple(float(c) for c in t)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _mul(a, s):
    return tuple(x * s for x in a)


def _norm(a):
    return math.sqrt(sum(x * x for x in a))


def _dist(a, b):
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _l1(a):
    return sum(abs(x) for x in a)


def _radius(P):
    """the largest distance of the points from their centroid (rotation / translation invariant, scales with P)"""
    n = len(P)
    c = tuple(sum(p[k] for p in P) / n for k in range(len(P[0])))
    return max(_dist(p, c) for p in P)


# ===================================================================================================== spline math
def _lagrange_d1(ts, ps, x):
    """d/dt at x of the Lagrange polynomial through (ts[j], ps[j]) (OCC PLib::EvalLagrange's derivative)"""
    n = len(ts)
    d = len(ps[0])
    out = [0.0] * d
    for j in range(n):
        lj = 0.0
        for k in range(n):
            if k == j:
                continue
            term = 1.0 / (ts[j] - ts[k])
            for m in range(n):
                if m != j and m != k:
                    term *= (x - ts[m]) / (ts[j] - ts[m])
            lj += term
        for c in range(d):
            out[c] += lj * ps[j][c]
    return tuple(out)


def _thomas(a, b, c, r):
    """tridiagonal solve (pure Python, deterministic): a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = r[i] (vector r)"""
    n = len(b)
    cp = [0.0] * n
    rp = [None] * n
    cp[0] = c[0] / b[0] if n > 1 else 0.0
    rp[0] = _mul(r[0], 1.0 / b[0])
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i < n - 1 else 0.0
        rp[i] = _mul(_sub(r[i], _mul(rp[i - 1], a[i])), 1.0 / den)
    x = [None] * n
    x[-1] = rp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = _sub(rp[i], _mul(x[i + 1], cp[i]))
    return x


def _cyclic(a, b, c, r):
    """cyclic tridiagonal solve (Sherman-Morrison): row i couples x[i-1], x[i], x[i+1] modulo n"""
    n = len(b)
    if n == 1:
        return [_mul(r[0], 1.0 / (a[0] + b[0] + c[0]))]
    if n == 2:                          # x0 (b0) + x1 (a0 + c0) = r0 ; x0 (a1 + c1) + x1 b1 = r1
        A, B, C, D = b[0], a[0] + c[0], a[1] + c[1], b[1]
        det = A * D - B * C
        return [_mul(_sub(_mul(r[0], D), _mul(r[1], B)), 1.0 / det),
                _mul(_sub(_mul(r[1], A), _mul(r[0], C)), 1.0 / det)]
    gamma = -b[0]
    bb = list(b)
    bb[0] = b[0] - gamma
    bb[-1] = b[-1] - a[0] * c[-1] / gamma
    aa = [0.0] + list(a[1:])
    cc = list(c[:-1]) + [0.0]
    x = _thomas(aa, bb, cc, r)
    u = [(0.0,)] * n
    u[0] = (gamma,)
    u[-1] = (c[-1],)
    z = _thomas(aa, bb, cc, u)
    vx = _add(x[0], _mul(x[-1], a[0] / gamma))
    vz = z[0][0] + a[0] / gamma * z[-1][0]
    f = _mul(vx, 1.0 / (1.0 + vz))
    return [_sub(x[i], _mul(f, z[i][0])) for i in range(n)]


def _c2_rows(t, Q):
    """the C2 rows of a cubic spline in Hermite form (scipy's _cubic.py): h_i M_i-1 + 2 (h_i-1 + h_i) M_i + h_i-1 M_i+1
    = 3 (h_i S_i-1 + h_i-1 S_i) for the interior knots; returns h, slopes S"""
    h = [t[i + 1] - t[i] for i in range(len(t) - 1)]
    S = [_mul(_sub(Q[i + 1], Q[i]), 1.0 / h[i]) for i in range(len(h))]
    return h, S


def _clamped(t, Q, m0, m1):
    h, S = _c2_rows(t, Q)
    N = len(h)
    if N == 1:
        return [m0, m1]
    a, b, c, r = [], [], [], []
    for i in range(1, N):
        a.append(h[i])
        b.append(2.0 * (h[i - 1] + h[i]))
        c.append(h[i - 1])
        rhs = _mul(_add(_mul(S[i - 1], h[i]), _mul(S[i], h[i - 1])), 3.0)
        if i == 1:
            rhs = _sub(rhs, _mul(m0, h[i]))
        if i == N - 1:
            rhs = _sub(rhs, _mul(m1, h[i - 1]))
        r.append(rhs)
    a[0] = 0.0
    c[-1] = 0.0
    return [m0] + _thomas(a, b, c, r) + [m1]


def _natural(t, Q):
    """scipy CubicSpline(bc_type='natural'): zero second derivative at both ends (2 M_0 + M_1 = 3 S_0, M_N-1 + 2 M_N =
    3 S_N-1); 2 points: the line"""
    h, S = _c2_rows(t, Q)
    N = len(h)
    a, b, c, r = [0.0], [2.0], [1.0], [_mul(S[0], 3.0)]
    for i in range(1, N):
        a.append(h[i])
        b.append(2.0 * (h[i - 1] + h[i]))
        c.append(h[i - 1])
        r.append(_mul(_add(_mul(S[i - 1], h[i]), _mul(S[i], h[i - 1])), 3.0))
    a.append(1.0)
    b.append(2.0)
    c.append(0.0)
    r.append(_mul(S[-1], 3.0))
    return _thomas(a, b, c, r)


def _periodic(t, Q):
    """scipy CubicSpline(bc_type='periodic'): C2 everywhere; Q[-1] == Q[0]"""
    h, S = _c2_rows(t, Q)
    N = len(h)
    a, b, c, r = [], [], [], []
    for i in range(N):
        hp = h[i - 1]                    # h_{i-1}, cyclic
        sp = S[i - 1]
        a.append(h[i])
        b.append(2.0 * (hp + h[i]))
        c.append(hp)
        r.append(_mul(_add(_mul(sp, h[i]), _mul(S[i], hp)), 3.0))
    m = _cyclic(a, b, c, r)
    return m + [m[0]]


def spline_knots(P, closed, param):
    """the knot parameters of the spline through P (closed: + the closing chord back to P[0])"""
    Q = list(P) + ([P[0]] if closed else [])
    if param == "chord":
        t = [0.0]
        for i in range(len(Q) - 1):
            t.append(t[-1] + _dist(Q[i], Q[i + 1]))
        return t, Q
    d = [math.sqrt(_dist(Q[i], Q[i + 1])) for i in range(len(Q) - 1)]
    s = sum(d)
    t = [0.0]
    acc = 0.0
    for v in d:
        acc += v
        t.append(acc / s)
    return t, Q


def spline_hermite(points, closed=False, start_tangent=None, end_tangent=None, param="centripetal"):
    """(t, Q, M): knots, points (closed: the first point appended) and the derivative dQ/dt at every knot of the
    source kernel's spline (module doc).  Raises ValueError / TypeError on refused input."""
    if param not in PARAMS:
        raise ValueError(f"gf.spline: param must be one of {PARAMS}, got {param!r}")
    try:
        pts = list(points)
    except TypeError:
        raise TypeError("gf.spline: points must be a list of 2-D or 3-D points") from None
    P = [_vec(p, "gf.spline point") for p in pts]
    if len(P) < 2:
        raise ValueError("gf.spline: at least 2 points")
    dim = len(P[0])
    if any(len(p) != dim for p in P):
        raise ValueError("gf.spline: points mix 2-D and 3-D")
    R = _radius(P)
    if R <= 0.0:
        raise ValueError("gf.spline: every point coincides")
    for i in range(len(P) - 1):
        if _dist(P[i], P[i + 1]) <= ZERO_REL * R:
            raise ValueError(f"gf.spline: points {i} and {i + 1} coincide")
    closed = bool(closed)
    if closed:
        if len(P) < 3:
            raise ValueError("gf.spline(closed=True): at least 3 points")
        if _dist(P[0], P[-1]) <= ZERO_REL * R:
            raise ValueError("gf.spline(closed=True): the first point is repeated at the end (closed=True closes "
                             "the curve; drop the repeated point)")
    has0, has1 = start_tangent is not None, end_tangent is not None
    if (has0 or has1) and closed:
        raise ValueError("gf.spline: a closed spline takes no start_tangent / end_tangent")
    if has0 != has1:
        raise ValueError("gf.spline: give both start_tangent and end_tangent, or neither")
    T0 = T1 = None
    if has0:
        T0 = _vec(start_tangent, "gf.spline start_tangent", (dim,))
        T1 = _vec(end_tangent, "gf.spline end_tangent", (dim,))
        if _norm(T0) <= ZERO_REL * R or _norm(T1) <= ZERO_REL * R:
            raise ValueError("gf.spline: a zero tangent")
    t, Q = spline_knots(P, closed, param)
    if param == "centripetal":
        if closed:
            M = _periodic(t, Q)
        elif has0:
            M = _clamped(t, Q, T0, T1)
        else:
            M = _natural(t, Q)
        return t, Q, M
    # chord: OCC GeomAPI_Interpolate
    n = len(P)
    if closed:
        deg = 2 if n == 3 else 3
        m0 = _lagrange_d1(t[:deg + 1], Q[:deg + 1], t[0])           # BuildPeriodicTangent
        return t, Q, _clamped(t, Q, m0, m0)
    if has0:
        deg = 1 if n == 2 else 2                                     # ScaleTangents (L1 norms; first points)
        ts, ps = t[:deg + 1], P[:deg + 1]
        g0 = _lagrange_d1(ts, ps, t[0])
        g1 = _lagrange_d1(ts, ps, t[-1])
        m0 = _mul(T0, _l1(g0) / _l1(T0))
        m1 = _mul(T1, _l1(g1) / _l1(T1))
        return t, Q, _clamped(t, Q, m0, m1)
    if n == 2:
        s = _mul(_sub(P[1], P[0]), 1.0 / t[1])
        return t, Q, [s, s]
    if n == 3:
        return t, Q, [_lagrange_d1(t, P, x) for x in t]               # degree 2: the parabola
    m0 = _lagrange_d1(t[:4], P[:4], t[0])                             # BuildTangents
    m1 = _lagrange_d1(t[-4:], P[-4:], t[-1])
    return t, Q, _clamped(t, Q, m0, m1)


def bezier_pieces(t, Q, M):
    """the exact cubic Bezier pieces [(B0, B1, B2, B3)] of the Hermite spline (t, Q, M)"""
    out = []
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        out.append((Q[i], _add(Q[i], _mul(M[i], h / 3.0)), _sub(Q[i + 1], _mul(M[i + 1], h / 3.0)), Q[i + 1]))
    return out


def piece_resolution(piece, tol):
    """evaluated segments of one Bezier piece: the uniform-parameter polyline stays within tol (bound M / (8 n^2))"""
    B0, B1, B2, B3 = piece
    M = 6.0 * max(_norm(_add(_sub(B0, _mul(B1, 2.0)), B2)), _norm(_add(_sub(B1, _mul(B2, 2.0)), B3)))
    if M <= 0.0:
        return 1, False
    n = int(math.ceil(math.sqrt(M / (8.0 * tol)) - 1e-9))
    capped = n > SPLINE_RES_MAX
    return max(1, min(SPLINE_RES_MAX, n)), capped


def _split(piece, u):
    """de Casteljau subdivision of a cubic Bezier piece at u -> (left, right), both exact parts of the piece"""
    B0, B1, B2, B3 = piece

    def lerp(a, b):
        return tuple(x + u * (y - x) for x, y in zip(a, b))
    a, b, c = lerp(B0, B1), lerp(B1, B2), lerp(B2, B3)
    d, e = lerp(a, b), lerp(b, c)
    f = lerp(d, e)
    return (B0, a, d, f), (f, e, c, B3)


def _sub_piece(piece, u0, u1):
    """the piece restricted to [u0, u1] of its parameter"""
    if u1 < 1.0:
        piece = _split(piece, u1)[0]
        u0 = u0 / u1
    if u0 > 0.0:
        piece = _split(piece, u0)[1]
    return piece


def span_pieces(t, pieces, a, b, closed):
    """the Bezier pieces of the spline restricted to the span [a, b] of its parameter normalised to [0, 1]
    (t / t_end); a closed spline's span may wrap (a > b: from a through the closing point to b).  Returns
    [(piece, (lo, hi))] with each piece's normalised parameter range"""
    T = t[-1]
    ranges = [(a, 1.0), (0.0, b)] if (closed and a > b) else [(a, b)]
    out = []
    for lo, hi in ranges:
        for i, pc in enumerate(pieces):
            s0, s1 = t[i] / T, t[i + 1] / T
            lo_, hi_ = max(lo, s0), min(hi, s1)
            if hi_ - lo_ <= 1e-15:
                continue
            out.append((_sub_piece(pc, (lo_ - s0) / (s1 - s0), (hi_ - s0) / (s1 - s0)), (lo_, hi_)))
    return out


def _span_args(span, closed):
    if span is None:
        return None
    try:
        a, b = (float(v) for v in span)
    except (TypeError, ValueError):
        raise TypeError(f"gf.spline: span takes two numbers (a, b), got {span!r}") from None
    if not (_num(a) and _num(b)) or not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
        raise ValueError(f"gf.spline: span values are normalised parameters in [0, 1], got {span!r}")
    if closed:
        if a == b or a >= 1.0 or b >= 1.0:
            raise ValueError(f"gf.spline(closed=True): span (a, b) needs a != b in [0, 1) (a > b wraps), got {span!r}")
    elif not a < b:
        raise ValueError(f"gf.spline: span (a, b) needs a < b on an open spline, got {span!r}")
    return a, b


def spline_bezier(points, closed=False, start_tangent=None, end_tangent=None, param="centripetal", span=None):
    """the spline as data: {'pieces': [(B0, B1, B2, B3)], 'res': [n], 'R', 'dim', 't', 'capped', 'closed',
    'ranges'} (pure Python).  span=(a, b): only the part of the curve between the normalised parameters a and b
    (the registry keyword span=, since a sketch loop that runs along a piece of a spline)"""
    t, Q, M = spline_hermite(points, closed, start_tangent, end_tangent, param)
    sp_ = _span_args(span, bool(closed))
    P = Q[:-1] if closed else Q
    R = _radius(P)
    pieces = bezier_pieces(t, Q, M)
    ranges = [(t[i] / t[-1], t[i + 1] / t[-1]) for i in range(len(pieces))]
    if sp_ is not None:
        cut = span_pieces(t, pieces, sp_[0], sp_[1], bool(closed))
        pieces, ranges = [c[0] for c in cut], [c[1] for c in cut]
    res, capped = [], 0
    for pc in pieces:
        n, cap = piece_resolution(pc, CURVE_TOL * R)
        res.append(n)
        capped += cap
    return {"pieces": pieces, "res": res, "R": R, "dim": len(P[0]), "t": t, "capped": capped,
            "closed": bool(closed) and sp_ is None, "ranges": ranges}


def bezier_eval(piece, u):
    B0, B1, B2, B3 = piece
    v = 1.0 - u
    return tuple(v * v * v * a + 3 * v * v * u * b + 3 * v * u * u * c + u * u * u * d
                 for a, b, c, d in zip(B0, B1, B2, B3))


def spline_polyline(sp):
    """the evaluated points the GN lowering produces (double precision; Blender evaluates in float32)"""
    out = []
    for pc, n in zip(sp["pieces"], sp["res"]):
        pts = [bezier_eval(pc, k / n) for k in range(n + 1)]
        out.extend(pts if not out else pts[1:])
    if sp["closed"]:
        out = out[:-1]
    return out


# ===================================================================================================== ellipse math
def ellipse_segments(sweep):
    """evaluated segments of an ellipse (sweep = 2 pi) or an elliptical arc: chord error <= CURVE_TOL x max(rx, ry)"""
    step = 2.0 * math.acos(1.0 - CURVE_TOL)
    return max(ELLIPSE_MIN_SEGMENTS, int(math.ceil(abs(sweep) / step - 1e-9)))


def _ellipse_args(rx, ry, at, angle, start, sweep):
    for k, v in (("rx", rx), ("ry", ry), ("angle", angle)):
        if not _num(v):
            raise TypeError(f"gf.ellipse: {k} must be a number (PY expansion), got {v!r}")
    if rx <= 0 or ry <= 0:
        raise ValueError(f"gf.ellipse: radii must be > 0, got rx={rx!r}, ry={ry!r}")
    c = _vec(at, "gf.ellipse at", (2,))
    if (start is None) != (sweep is None):
        raise ValueError("gf.ellipse: give start and sweep together (an arc), or neither (the whole ellipse)")
    if start is not None:
        if not (_num(start) and _num(sweep)):
            raise TypeError("gf.ellipse: start / sweep must be numbers")
        if sweep == 0 or abs(sweep) >= 2.0 * math.pi:
            raise ValueError(f"gf.ellipse: 0 < |sweep| < 2 pi for an arc (the whole ellipse: no start / sweep), got "
                             f"{sweep!r}")
    return float(rx), float(ry), c, float(angle), (None if start is None else float(start)), \
        (None if sweep is None else float(sweep))


def ellipse_points(rx, ry, at=(0.0, 0.0), angle=0.0, start=None, sweep=None):
    """the parametric points the GN lowering produces (double precision): [(x, y)] in order (a whole ellipse: n points,
    cyclic; an arc: n + 1 points from start to start + sweep)"""
    rx, ry, c, angle, start, sweep = _ellipse_args(rx, ry, at, angle, start, sweep)
    ca, sa = math.cos(angle), math.sin(angle)
    if start is None:
        n = ellipse_segments(2.0 * math.pi)
        ts = [2.0 * math.pi * i / n for i in range(n)]
    else:
        n = ellipse_segments(sweep)
        ts = [start + sweep * i / n for i in range(n + 1)]
    out = []
    for t in ts:
        x, y = rx * math.cos(t), ry * math.sin(t)
        out.append((c[0] + ca * x - sa * y, c[1] + sa * x + ca * y))
    return out


def mc_oval_dual(rx, ry, at=(0.0, 0.0), angle=0.0, start=None, sweep=None):
    """dual value (spec 3, the runtime's dual-value record): the MeshCoder Spec("oval") arguments a MeshCoder island
    consumer realises for this gf.ellipse call, or None.  MeshCoder's oval(a, b, angle, center) is Blender's 4-point
    Bezier circle scaled by (a, b) and turned by angle; center=False puts its -x extreme on the origin, i.e. its centre
    at R(angle) (a, 0).  So a whole numeric ellipse centred on the origin is oval(rx, ry, angle, center=True) and one
    centred at R(angle) (rx, 0) is oval(rx, ry, angle, center=False); every other call has no dual (GN only)."""
    try:
        rx, ry, c, angle, start, sweep = _ellipse_args(rx, ry, at, angle, start, sweep)
    except (TypeError, ValueError):
        return None
    if start is not None:
        return None
    if c == (0.0, 0.0):
        return {"a": rx, "b": ry, "angle": angle, "center": True}
    pc = (rx * math.cos(angle), rx * math.sin(angle))
    if _dist(pc, c) <= 1e-12 * max(rx, ry):
        return {"a": rx, "b": ry, "angle": angle, "center": False}
    return None


# ===================================================================================================== fonts
_FONT_OK: dict = {}       # path -> (mtime, size) of a file whose sha1 was verified in this process


def font_store():
    """the font store directory: $GF_FONT_STORE, else FONT_STORE_DEFAULT = the runtime package's own fonts/ (no user path; executors relocate it through the environment)"""
    p = os.environ.get(FONT_STORE_ENV)
    if p:
        return p
    return FONT_STORE_DEFAULT


def font_table(store=None):
    """face -> {'sha1', 'version', 'licence', ...} of the pinned store (store.json); {}
    when the store has no store.json (every face then refuses with ValueError)"""
    p = os.path.join(store or font_store(), "store.json")
    try:
        with open(p) as f:
            return dict(json.load(f).get("faces", {}))
    except FileNotFoundError:
        return {}


def font_path(face, store=None):
    """the file of a pinned face, its sha1 verified once per process (and again if the file changes).  Refusals
    (ValueError): a face not in the store, a pinned file missing from the store, a file whose sha1 differs"""
    if face == BFONT:
        return "<builtin>"
    if not isinstance(face, str):
        raise TypeError(f"gf.text: font must be a face name, got {face!r}")
    root = store or font_store()
    tab = font_table(root)
    if face not in tab:
        raise ValueError(f"gf.text: font {face!r} is not in the font store {root} ({len(tab)} faces: "
                         f"{', '.join(sorted(tab)[:20])}); rows with an unavailable source font stay refused")
    rec = tab[face]
    p = os.path.join(root, "sha1", rec["sha1"] + ".ttf")
    try:
        st = os.stat(p)
    except OSError:
        raise ValueError(f"gf.text: font {face!r}: the store {root} lacks its pinned file sha1/{rec['sha1']}.ttf "
                         f"(${FONT_STORE_ENV} points at another store?)") from None
    key = (st.st_mtime_ns, st.st_size)
    if _FONT_OK.get(p) != key:
        with open(p, "rb") as f:
            h = hashlib.sha1(f.read()).hexdigest()
        if h != rec["sha1"]:
            raise ValueError(f"gf.text: font file {p} has sha1 {h}, the store pins {rec['sha1']}")
        _FONT_OK[p] = key
    return p


_EM: dict = {}
_CMAP: dict = {}

# Bfont (Blender's built-in Type 1 font, "Bfont 001.001", 228 glyphs + .notdef): the code points of its glyph names by
# the Adobe Glyph List (extracted from the Blender 5.0.1 binary).
# Inclusive ranges.
BFONT_RANGES = ((32, 126), (161, 172), (174, 255), (305, 305), (321, 322), (338, 339), (352, 353), (376, 376),
                (381, 382), (402, 402), (710, 711), (728, 733), (8211, 8212), (8216, 8218), (8220, 8222),
                (8224, 8226), (8230, 8230), (8240, 8240), (8249, 8250), (8260, 8260), (8482, 8482), (8722, 8722),
                (64257, 64258))
BFONT_CODEPOINTS = frozenset(c for lo, hi in BFONT_RANGES for c in range(lo, hi + 1))
LINE_BREAKS = frozenset((0x2028, 0x2029))


def _sfnt_tables(data, path):
    """tag -> offset of a TrueType / OpenType file's tables"""
    if len(data) < 12:
        raise ValueError(f"gf.text: {path} is not an sfnt font file")
    n = struct.unpack(">H", data[4:6])[0]
    out = {}
    for i in range(n):
        rec = data[12 + 16 * i:28 + 16 * i]
        out[bytes(rec[:4])] = struct.unpack(">I", rec[8:12])[0]
    return out


def font_em_factor(path):
    """k = (head.yMax - head.yMin) / head.unitsPerEm of a TrueType / OpenType file (Blender's String to Curves Size is
    size x k for an em of `size`); '<builtin>' (Bfont) -> 1.0"""
    if path == "<builtin>":
        return 1.0
    k = _EM.get(path)
    if k is None:
        with open(path, "rb") as f:
            data = f.read()
        off = _sfnt_tables(data, path).get(b"head")
        if off is None:
            raise ValueError(f"gf.text: {path} has no 'head' table")
        upem = struct.unpack(">H", data[off + 18:off + 20])[0]
        y0, y1 = struct.unpack(">hh", data[off + 38:off + 40] + data[off + 42:off + 44])
        k = (y1 - y0) / upem
        _EM[path] = k
    return k


def _cmap_subtable(data, off):
    """{code point: glyph id} of one cmap subtable (formats 0 / 4 / 6 / 12 / 13), glyph id 0 left out"""
    fmt = struct.unpack(">H", data[off:off + 2])[0]
    out = {}
    if fmt == 0:
        for c in range(256):
            g = data[off + 6 + c]
            if g:
                out[c] = g
    elif fmt == 4:
        segx2 = struct.unpack(">H", data[off + 6:off + 8])[0]
        nseg = segx2 // 2
        ends = struct.unpack(f">{nseg}H", data[off + 14:off + 14 + segx2])
        p = off + 16 + segx2
        starts = struct.unpack(f">{nseg}H", data[p:p + segx2])
        deltas = struct.unpack(f">{nseg}h", data[p + segx2:p + 2 * segx2])
        ro_at = p + 2 * segx2
        ros = struct.unpack(f">{nseg}H", data[ro_at:ro_at + segx2])
        for i in range(nseg):
            s, e, d, ro = starts[i], ends[i], deltas[i], ros[i]
            if s == 0xFFFF:
                continue
            for c in range(s, e + 1):
                if ro == 0:
                    g = (c + d) & 0xFFFF
                else:
                    a = ro_at + 2 * i + ro + 2 * (c - s)
                    g = struct.unpack(">H", data[a:a + 2])[0]
                    if g:
                        g = (g + d) & 0xFFFF
                if g:
                    out[c] = g
    elif fmt == 6:
        first, cnt = struct.unpack(">HH", data[off + 6:off + 10])
        gs = struct.unpack(f">{cnt}H", data[off + 10:off + 10 + 2 * cnt])
        for i, g in enumerate(gs):
            if g:
                out[first + i] = g
    elif fmt in (12, 13):
        ng = struct.unpack(">I", data[off + 12:off + 16])[0]
        for i in range(ng):
            s, e, g0 = struct.unpack(">III", data[off + 16 + 12 * i:off + 28 + 12 * i])
            for c in range(s, e + 1):
                g = g0 + (c - s) if fmt == 12 else g0
                if g:
                    out[c] = g
    else:
        raise ValueError(f"cmap format {fmt} not supported")
    return out


def font_cmap(path):
    """the code points with a glyph (id != 0) in the Unicode cmap FreeType selects for the file (FT_Select_Charmap
    (FT_ENCODING_UNICODE): the LAST UCS-4 subtable -- (3, 10) or (0, 4) -- else the last Unicode one -- (3, 1),
    (3, 10), (0, e != 5)); '<builtin>' (Bfont) -> BFONT_CODEPOINTS.  ValueError: no Unicode cmap"""
    if path == "<builtin>":
        return BFONT_CODEPOINTS
    cps = _CMAP.get(path)
    if cps is None:
        with open(path, "rb") as f:
            data = f.read()
        off = _sfnt_tables(data, path).get(b"cmap")
        if off is None:
            raise ValueError(f"gf.text: {path} has no 'cmap' table")
        n = struct.unpack(">H", data[off + 2:off + 4])[0]
        recs = [struct.unpack(">HHI", data[off + 4 + 8 * i:off + 12 + 8 * i]) for i in range(n)]
        ucs4 = [r for r in recs if (r[0], r[1]) in ((3, 10), (0, 4))]
        uni = [r for r in recs if (r[0] == 3 and r[1] in (1, 10)) or (r[0] == 0 and r[1] != 5)]
        pick = (ucs4 or uni or [None])[-1]
        if pick is None:
            raise ValueError(f"gf.text: {path} has no Unicode cmap")
        cps = frozenset(_cmap_subtable(data, off + pick[2]))
        _CMAP[path] = cps
    return cps


def text_char_issues(s, path):
    """the refusals of string `s` drawn with the font file `path` ('<builtin>' = Bfont): [] when every character is a
    printable character with a glyph (module doc); else readable reasons (gf.text raises ValueError with them)"""
    out = []
    ctrl = sorted({c for c in s if ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F or ord(c) in LINE_BREAKS})
    if ctrl:
        out.append("control / line-break characters " + ", ".join(f"U+{ord(c):04X}" for c in ctrl)
                   + " (v1 text is one line)")
    have = font_cmap(path)
    miss = sorted({c for c in s if ord(c) not in have and c not in ctrl})
    if miss:
        out.append("characters without a glyph in the font: " + ", ".join(f"{c!r} U+{ord(c):04X}" for c in miss[:12])
                   + (" ..." if len(miss) > 12 else ""))
    return out


def _vfont(face):
    import bpy
    p = font_path(face)
    return bpy.data.fonts.load(p, check_existing=True)


# ===================================================================================================== GN lowering
def _nt():
    from .._core.nodes import types as nt
    return nt


def _node(node_type, inputs, attrs=None):
    return _nt().ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=dict(attrs or {}))


def _v3(p):
    return (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)


def _concat_pieces(curves, closed):
    """concatenate the evaluated points of consecutive curve pieces (each piece's last point = the next piece's first,
    bit-identical) into ONE poly curve, in order: Join Geometry (procfunc links a list in order) -> Resample Curve
    (Evaluated: each piece a poly spline of its evaluated points) -> Delete Geometry (POINT) of the last point of every
    piece whose curve index < K (open: K = pieces - 1, the last piece keeps its end; closed: K = pieces, the closing
    point P_0 is the first piece's start) -> Curve to Points (Evaluated: the remaining points in curve order) -> Points
    to Curves (one group, Weight = Index: the order is the point order) -> closed: Set Spline Cyclic.  Nothing is
    welded (Merge by Distance in mode All would also merge a point the curve passes twice)."""
    n = len(curves)
    joined = _node("GeometryNodeJoinGeometry", {"Geometry": list(curves)})
    ev = _node("GeometryNodeResampleCurve", {"Curve": joined, "Selection": True, "Count": 10, "Length": 0.1},
               {"mode": "EVALUATED", "keep_last_segment": True})
    ci = _node("GeometryNodeCurveOfPoint", {"Point Index": _node("GeometryNodeInputIndex", {})})
    lt = _node("FunctionNodeCompare", {("A", 0): ci._output_socket("curve_index"), ("B", 0): n if closed else n - 1},
               {"data_type": "INT", "operation": "LESS_THAN", "mode": "ELEMENT"})
    last = _node("GeometryNodeCurveEndpointSelection", {"Start Size": 0, "End Size": 1})
    sel = _node("FunctionNodeBooleanMath", {("Boolean", 0): last, ("Boolean", 1): lt}, {"operation": "AND"})
    kept = _node("GeometryNodeDeleteGeometry", {"Geometry": ev, "Selection": sel}, {"domain": "POINT", "mode": "ALL"})
    pts = _node("GeometryNodeCurveToPoints", {"Curve": kept, "Count": 10, "Length": 0.1}, {"mode": "EVALUATED"})
    crv = _node("GeometryNodePointsToCurves", {"Points": pts._output_socket("points"), "Curve Group ID": 0,
                                                "Weight": _node("GeometryNodeInputIndex", {})})
    if not closed:
        return crv
    return _node("GeometryNodeSetSplineCyclic", {"Curve": crv, "Selection": True, "Cyclic": True})


def spline_v1(points, *, closed=False, start_tangent=None, end_tangent=None, param="centripetal", span=None):
    """gf.spline@v1 (module doc): the source kernel's cubic interpolating spline as its exact Bezier pieces, evaluated by GN Bezier Segment nodes and concatenated in order into one poly curve."""
    sp = spline_bezier(points, closed, start_tangent, end_tangent, param, span)
    if sp["capped"]:
        _event("spline", "resolution_cap", sp["capped"])
    segs = [_node("GeometryNodeCurvePrimitiveBezierSegment",
                  {"Resolution": int(n), "Start": _v3(B0), "Start Handle": _v3(B1), "End Handle": _v3(B2),
                   "End": _v3(B3)}, {"mode": "POSITION"})
            for (B0, B1, B2, B3), n in zip(sp["pieces"], sp["res"])]
    return _concat_pieces(segs, sp["closed"])


def ellipse_v1(rx, ry, *, at=(0.0, 0.0), angle=0.0, start=None, sweep=None):
    """gf.ellipse@v1 (module doc): the parametric points of the ellipse / elliptical arc as one GN curve"""
    rx, ry, c, angle, start, sweep = _ellipse_args(rx, ry, at, angle, start, sweep)
    if start is None:
        n = ellipse_segments(2.0 * math.pi)
        base = _node("GeometryNodeCurvePrimitiveCircle", {"Resolution": int(n), "Radius": 1.0}, {"mode": "RADIUS"})
    else:
        n = ellipse_segments(sweep)
        base = _node("GeometryNodeCurveArc",
                     {"Resolution": int(n + 1), "Radius": 1.0, "Start Angle": start, "Sweep Angle": sweep,
                      "Connect Center": False, "Invert Arc": False}, {"mode": "RADIUS"})
    return _node("GeometryNodeTransform",
                 {"Geometry": base, "Translation": (c[0], c[1], 0.0), "Rotation": (0.0, 0.0, angle),
                  "Scale": (rx, ry, 1.0)}, {"mode": "COMPONENTS"})


def _text_place(at, angle):
    """text(at=, angle=): ((x, y), a) checked; the defaults (0, 0) / 0 add no node"""
    if not isinstance(at, (tuple, list)) or len(at) != 2 or not all(_num(c) for c in at):
        raise TypeError(f"gf.text: at must be a 2-D point (x, y), got {at!r}")
    if not _num(angle):
        raise TypeError(f"gf.text: angle must be a number (radians), got {angle!r}")
    for v in tuple(at) + (angle,):
        if not math.isfinite(float(v)):
            raise ValueError(f"gf.text: at / angle must be finite, got {at!r} / {angle!r}")
    return (float(at[0]), float(at[1])), float(angle)


def text_v1(s, size, *, at=(0.0, 0.0), angle=0.0, font=BFONT, align="center"):
    """gf.text@v1 (module doc): String to Curves (every input explicit) -> Realize Instances -> Set Spline Resolution
    [-> Transform Geometry: translation (at, 0), rotation (0, 0, angle), when either is not its default:
    the pen origin and the baseline direction of Onshape skText / CadQuery valign / OpenSCAD valign offsets]"""
    if not isinstance(s, str):
        raise TypeError(f"gf.text: s must be a string, got {type(s).__name__}")
    if s.strip() == "":
        raise ValueError("gf.text: an empty string has no outline")
    if not _num(size):
        raise TypeError(f"gf.text: size must be a number, got {size!r}")
    if size <= 0:
        raise ValueError(f"gf.text: size must be > 0, got {size!r}")
    if align not in ALIGN:
        raise ValueError(f"gf.text: align must be one of {tuple(ALIGN)}, got {align!r}")
    pen, ang = _text_place(at, angle)
    path = font_path(font)
    bad = text_char_issues(s, path)
    if bad:
        raise ValueError(f"gf.text: {font!r} cannot draw {s[:40]!r}: " + "; ".join(bad)
                         + " (refused: Blender would drop the character or draw it from a fallback font)")
    vf = _vfont(font)
    k = font_em_factor(path)
    s2c = _node("GeometryNodeStringToCurves",
                {"String": s, "Size": float(size) * k, "Character Spacing": 1.0, "Word Spacing": 1.0,
                 "Line Spacing": 1.0, "Text Box Width": 0.0, "Text Box Height": 0.0},
                {"align_x": ALIGN[align], "align_y": TEXT_ALIGN_Y, "overflow": "OVERFLOW", "pivot_mode": "BOTTOM_LEFT",
                 "font": vf})
    inst = s2c._output_socket("curve_instances")
    real = _node("GeometryNodeRealizeInstances", {"Geometry": inst, "Selection": True, "Realize All": True,
                                                  "Depth": 0})
    res = _node("GeometryNodeSetSplineResolution", {"Curve": real, "Selection": True,
                                                    "Resolution": int(TEXT_RESOLUTION)})
    if pen == (0.0, 0.0) and ang == 0.0:
        return res
    return _node("GeometryNodeTransform", {"Geometry": res, "Translation": (pen[0], pen[1], 0.0),
                                           "Rotation": (0.0, 0.0, ang), "Scale": (1.0, 1.0, 1.0)},
                 {"mode": "COMPONENTS"})


for _w, _f in (("spline", spline_v1), ("ellipse", ellipse_v1), ("text", text_v1)):
    _f._gf_impl = f"cad_curve.{_w}_v1"
del _w, _f

IMPLEMENTATIONS = {"spline": {"v1": spline_v1}, "ellipse": {"v1": ellipse_v1}, "text": {"v1": text_v1}}

_JOIN = {
    "GeometryNodeJoinGeometry": {"Geometry": "the Bezier Segment nodes, in order"},
    "GeometryNodeResampleCurve": {"Curve": "joined", "Selection": True, "Mode": "Evaluated",
                                  "Count": "10 (unused in Evaluated)", "Length": "0.1 (unused in Evaluated)",
                                  "keep_last_segment": True},
    "GeometryNodeCurveOfPoint": {"Point Index": "GeometryNodeInputIndex"},
    "FunctionNodeCompare": {"data_type": "INT", "operation": "LESS_THAN", "mode": "ELEMENT",
                            "A": "Curve of Point.Curve Index", "B": "pieces - 1 (open) / pieces (closed)"},
    "GeometryNodeCurveEndpointSelection": {"Start Size": 0, "End Size": 1},
    "FunctionNodeBooleanMath": {"operation": "AND", "Boolean 0": "Endpoint Selection", "Boolean 1": "Compare"},
    "GeometryNodeDeleteGeometry": {"Geometry": "resampled", "Selection": "Boolean Math", "domain": "POINT",
                                   "mode": "ALL"},
    "GeometryNodeCurveToPoints": {"Curve": "kept", "Mode": "EVALUATED", "Count": "10 (unused)",
                                  "Length": "0.1 (unused)"},
    "GeometryNodePointsToCurves": {"Points": "Curve to Points.Points", "Curve Group ID": 0,
                                   "Weight": "GeometryNodeInputIndex"},
    "GeometryNodeSetSplineCyclic (closed only)": {"Curve": "Points to Curves", "Selection": True, "Cyclic": True},
}
NODE_INPUTS = {
    "spline": dict({"GeometryNodeCurvePrimitiveBezierSegment (one per piece)": {
        "mode": "POSITION", "Resolution": "ceil(sqrt(M / (8 x CURVE_TOL x R))) in [1, SPLINE_RES_MAX = 256]",
        "Start": "B0", "Start Handle": "B1", "End Handle": "B2", "End": "B3"}}, **_JOIN),
    "ellipse": {
        "GeometryNodeCurvePrimitiveCircle (whole ellipse)": {"mode": "RADIUS", "Resolution": "ellipse_segments(2 pi) "
                                                             "= 235", "Radius": 1.0},
        "GeometryNodeCurveArc (arc)": {"mode": "RADIUS", "Resolution": "ellipse_segments(sweep) + 1 points",
                                       "Radius": 1.0, "Start Angle": "start", "Sweep Angle": "sweep",
                                       "Connect Center": False, "Invert Arc": False},
        "GeometryNodeTransform": {"Mode": "Components", "Translation": "(at, 0)", "Rotation": "(0, 0, angle)",
                                  "Scale": "(rx, ry, 1)"}},
    "text": {
        "GeometryNodeStringToCurves": {"String": "s", "Size": "size x font_em_factor (head bbox height / unitsPerEm; "
                                                                "Bfont 1)", "Character Spacing": 1.0,
                                       "Word Spacing": 1.0,
                                       "Line Spacing": 1.0, "Text Box Width": 0.0, "Text Box Height": 0.0,
                                       "align_x": "LEFT / CENTER / RIGHT (align)", "align_y": TEXT_ALIGN_Y,
                                       "overflow": "OVERFLOW", "pivot_mode": "BOTTOM_LEFT",
                                       "font": "the store file (sha1-pinned) / Bfont"},
        "GeometryNodeRealizeInstances": {"Selection": True, "Realize All": True, "Depth": 0},
        "GeometryNodeSetSplineResolution": {"Selection": True, "Resolution": "TEXT_RESOLUTION"},
        "GeometryNodeTransform (at / angle not default)": {"Mode": "Components", "Translation": "(at, 0)",
                                                           "Rotation": "(0, 0, angle)", "Scale": (1.0, 1.0, 1.0)}},
}
SEMANTICS = {
    "spline": "cubic interpolating spline of the source kernel, exact Bezier pieces concatenated in order into one "
              "poly GN curve (no weld: a point passed twice stays one curve; cyclic only for closed=True; an open "
              "spline whose last point equals its first keeps both ends, a corner at the seam): "
              "param='centripetal' = Onshape skFitSpline (normalised centripetal parameters; natural / clamped "
              "d/dt / periodic C2), param='chord' = CadQuery spline() = OCC GeomAPI_Interpolate (chord-length "
              "parameters; Lagrange-cubic end derivatives / ScaleTangents L1 rescaling / C1 periodic seam); 3-D "
              "points give a Path; chord error <= CURVE_TOL x R per piece",
    "ellipse": "parametric points at + R(angle) (rx cos t, ry sin t), t uniform over [0, 2 pi) (one cyclic curve) or "
               "[start, start + sweep] (eccentric-anomaly parameter); chord error <= CURVE_TOL x max(rx, ry)",
    "text": "String to Curves (align_x from align = the advance width, align_y TOP_BASELINE: baseline of the first "
            "line on y = 0; size = the font's em: node Size = size x (head bbox height / unitsPerEm), Bfont 1 "
            "(measured); spacings 1, no pair kerning; every input explicit) -> Realize Instances -> Set Spline "
            "Resolution TEXT_RESOLUTION [-> Transform Geometry: the pen origin at = (x, y) and the baseline direction "
            "angle (radians, counter-clockwise), only when either is not its default]: the glyph outlines as a "
            "Profile, filled by the consumer (Fill Curve N-gons); "
            "font = a sha1-pinned face of the font store (or Bfont); one line of printable characters, each with a "
            "glyph in the font (else refused)",
}
REFUSALS = {
    "spline": ["< 2 points", "2-D and 3-D points mixed", "consecutive points coincide (chord <= 1e-12 R)",
               "closed with < 3 points", "closed with the first point repeated at the end",
               "a tangent on a closed spline", "only one of start_tangent / end_tangent", "a zero tangent",
               "param not 'centripetal' / 'chord'",
               "(translator) chord + tangents on a sketch plane whose axes are not a signed permutation of the world "
               "axes (OCC rescales in world L1 norms)",
               "(translator) CadQuery parameters= / scale=False / per-point tangents / periodic + tangents; "
               "splineApprox / parametricCurve (approximating); Onshape one-sided derivative; Fusion NURBS (nurbs, D)"],
    "ellipse": ["rx <= 0 or ry <= 0", "start without sweep or sweep without start",
                "sweep == 0 or |sweep| >= 2 pi", "a 3-D at", "non-numeric arguments"],
    "text": ["s not a string / blank", "at not a 2-D point / angle not a number (TypeError), not finite", "a control character (C0 incl. tab / newline, DEL, C1) or U+2028 / U+2029: "
             "v1 text is one line", "a character without a glyph in the font (store face: its Unicode cmap; Bfont: "
             "BFONT_RANGES)", "size <= 0", "align not left / center / right",
             "font not in the store (the source font is unavailable)", "the store lacks the pinned file",
             "store file sha1 mismatch",
             "(translator) the source font is not the probed face (glyph probe table) / its kernel verdict is not "
             "line 1 (store.json kernels.<kernel>.pass; line 2 pending until its gate rate is measured)",
             "(translator) a pair the source kernel kerns (OCC 'kern', OpenSCAD GPOS); multi-line source text"],
}
