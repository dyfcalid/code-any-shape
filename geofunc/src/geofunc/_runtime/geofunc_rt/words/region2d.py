"""    union2d(a, b)                                                                            -> Profile (5.1, NEW v1)
    cut2d(a, b)                                                                              -> Profile (5.1, NEW v1)
    intersect2d(a, b)                                                                        -> Profile (5.1, NEW v1)
    buffer2d(region, d)                                                                      -> Profile (5.1, NEW v1)
    distance2d(a, b)                                                                         -> float   (5.9, NEW v1)
    loops2d(region)                                                                          -> list    (5.9, NEW v1)

  union2d / cut2d / intersect2d   the set union / difference a - b / intersection of the two regions' areas.
  buffer2d(region, d)             the EXACT mitre buffer (shapely's buffer(d, join_style='mitre'), mitre_limit 5.0 =
                                  GEOS's default, WITHOUT GEOS's input simplification: GEOS first drops concavities
                                  shallower than 0.01 |d| from the input -- BufferParameters simplify factor -- so its
                                  outline can differ from the exact one by up to 0.01 |d| there; measured on the
                                  Countertop construct):
                                  every boundary edge moved d outward (d < 0: inward), convex corners of the moved
                                  side joined by the mitre (beyond 5 |d| from the corner: bevelled at 5 |d| across the
                                  bisector), the result = the points of positive winding of the moved loops (the
                                  Clipper / GEOS construction: loops that merge, holes that close and parts that vanish
                                  are resolved, unlike gf.offset2d, which refuses a topology change); d = 0 = the
                                  region normalised.  The closing of the source is buffer2d(buffer2d(r, d), -d).
  distance2d(a, b)                shapely's distance: 0 when the areas meet (overlap, touch, containment), else the
                                  smallest boundary-to-boundary distance -- itself 0 when it is at most the larger of
                                  SIMPLIFY_REL (1e-6) x the two operands' joint extent (the diagonal of their bounding
                                  box: the normal form's resolution) and the arrangement resolution tol of the two
                                  operands (below; regions closer than that meet, as union2d / cut2d see them).
                                  Immediate float.
  loops2d(region)                 the normalised region as data: [[outer, hole, ...], ...] -- one entry per connected
                                  part (a part touching another at a single point is its own part), each loop a list
                                  of (x, y) float tuples, outer counter-clockwise, holes clockwise, no repeated or
                                  collinear points, each loop starting at its lexicographically smallest point; parts
                                  ordered by their outer loop's first point, holes likewise.  [] for the empty region.
                                  Immediate value (for gf.mesh / gf.polygon of a part's outer loop, a test `if
                                  gf.loops2d(r):` for "non-empty").

Module level: stdlib + numpy (Blender's bundled Python); bpy / mathutils / procfunc lazily.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

VERSION = "gf_region2d-2026-10-29c"
WORDS = ("union2d", "cut2d", "intersect2d", "buffer2d", "distance2d", "loops2d")
MITRE_LIMIT = 5.0          # GEOS BufferParameters::DEFAULT_MITRE_LIMIT (shapely buffer(mitre_limit=5.0))
SNAP_REL = 1e-6
SIMPLIFY_REL = 1e-6        # collinear vertex tolerance (x extent): the source's simplify(p, 1e-6) at canon1 scale
CDT_EPS_REL = 1e-9         # delaunay_2d_cdt epsilon (x extent)
PLANE_REL = 1e-6           # |z| of a profile point above this (x extent): not in the sketch plane
SNAP_ULPS = 16             # arrangement resolution: SNAP_ULPS float32 ulps of the largest |coordinate| (the CDT
                           # holds float32 coordinates, so edges meant to coincide -- e.g. two buffered edges
                           # 0.65 + 0.15 and 0.95 - 0.15 -- land an ulp apart and leave a hairline crack)
RUN_SPAN = 2.0             # a snap run spanning more than RUN_SPAN x tol is refused
FRAME_MIN = 2.0            # arrangement frame cell: a power of two >= max(extent, FRAME_MIN)


class RegionRefused(ValueError):
    """a region the words refuse: an open boundary (row note refuse:region2d(open)) or a snap run beyond the
    arrangement resolution (refuse:region2d(resolution))"""

    def __init__(self, word, detail, kind="open"):
        super().__init__(f"gf.{word}: {detail} (refuse:region2d({kind}))")
        self.note = f"refuse:region2d({kind})"


# ================================================================================================ input
def _realise(x, word):
    """a Profile -> list of point arrays (n, 2) float64 per piece + cyclic flags; [] for the empty region"""
    from .. import _core as pf
    from .. import edge_ops
    from .. import rt_base
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    if x is None:
        raise TypeError(f"gf.{word}: a region must be a Profile (gf.polygon / gf.rect / ... or a piece list), got None")
    segs = _cad.loops(x if isinstance(x, (list, tuple)) else [x])
    if not segs:
        return []
    geo = pf.nodes.geo
    try:
        tagged = [geo.store_named_attribute(s, name="_gfr_pi", value=i + 1, domain="CURVE",
                                            data_type=edge_ops._dt("INT")) for i, s in enumerate(segs)]
        ob = rt_base.item(pf.nodes.execute.execute.to_mesh_object(geo.curve_to_mesh(geo.join_geometry(tagged))))
    except Exception as e:  # noqa: BLE001  (a number, a mesh value, a MeshCoder Spec: no GN curve to realise)
        raise TypeError(f"gf.{word}: a region must be a Profile of GN curve pieces (gf.polygon / gf.rect / gf.circle "
                        f"...), got {[type(s).__name__ for s in segs][:4]}: {type(e).__name__}: {e}"[:400]) from None
    try:
        md = edge_ops.MeshData(ob.data)
        pi = md.point_int("_gfr_pi")
        if pi is None or md.n_verts == 0:
            raise TypeError(f"gf.{word}: a region must be a Profile of GN curve pieces (gf.polygon / gf.rect / "
                            f"gf.circle ...): its {len(segs)} piece(s) realise no curve point")
        out = []
        for i in range(len(segs)):
            idx = np.flatnonzero(pi == i + 1)
            if len(idx) < 2:          # a mesh / point value joined as a piece: Curve to Mesh gives it no curve points
                raise TypeError(f"gf.{word}: piece {i} of the region is not a GN curve (gf.polygon / gf.rect / "
                                f"gf.circle ...): it realises {len(idx)} curve point(s)")
            inside = (pi[md.E[:, 0]] == i + 1) & (pi[md.E[:, 1]] == i + 1)
            pe = md.E[inside]
            k = len(idx)
            closing = {int(idx[0]), int(idx[-1])}
            cyclic = k > 2 and len(pe) == k and any({int(a), int(b)} == closing for a, b in pe)
            P = md.V[idx].astype(np.float64)
            out.append((P, cyclic))
        return out
    finally:
        edge_ops._drop_obj(ob)


def _segments(pieces, word, extent):
    """pieces -> (S (m, 2, 2) directed segments) after joining piece end points within SNAP_REL x extent"""
    if not pieces:
        return np.zeros((0, 2, 2))
    zmax = max(float(np.abs(P[:, 2]).max()) for P, _c in pieces)
    if zmax > PLANE_REL * max(extent, 1e-12):
        raise TypeError(f"gf.{word}: a region lies in the sketch plane z = 0 (a Profile; |z| up to {zmax:.3g})")
    ends = []
    for P, cyc in pieces:
        if not cyc:
            ends += [P[0, :2], P[-1, :2]]
    snap = SNAP_REL * max(extent, 1e-12)
    reps = []                                   # representative end points, in first-seen order
    for q in ends:
        if not any(abs(q[0] - r[0]) <= snap and abs(q[1] - r[1]) <= snap for r in reps):
            reps.append(q)

    def rep(q):
        for r in reps:
            if abs(q[0] - r[0]) <= snap and abs(q[1] - r[1]) <= snap:
                return r
        return q
    S = []
    for P, cyc in pieces:
        Q = P[:, :2].copy()
        if not cyc:
            Q[0], Q[-1] = rep(Q[0]), rep(Q[-1])
        else:
            Q = np.vstack([Q, Q[:1]])
        S.append(np.stack([Q[:-1], Q[1:]], axis=1))
    S = np.concatenate(S)
    keep = np.any(S[:, 0] != S[:, 1], axis=1)
    return S[keep]


def _extent(*seg_sets):
    pts = [s.reshape(-1, 2) for s in seg_sets if len(s)]
    if not pts:
        return 1.0
    P = np.concatenate(pts)
    return float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0


def _region_segments(x, word):
    pieces = _realise(x, word)
    if not pieces:
        return np.zeros((0, 2, 2))
    P = np.concatenate([p[:, :2] for p, _c in pieces])
    ext = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
    return _segments(pieces, word, ext)


# ================================================================================================ arrangement
def _frame(P, extent):
    """the arrangement frame: (c, tol).  c = the operands' bounding-box centre rounded to a multiple of G
    = the smallest power of two >= max(extent, FRAME_MIN) (c = 0 for every region centred within FRAME_MIN / 2 of the
    origin -- every canon1 region: the sketch frame itself, results unchanged), so the arrangement runs on P - c with
    |P - c| <= G; tol = SNAP_ULPS float32 ulps of the largest |P - c| (at least CDT_EPS_REL x extent) -- set by the
    extent and the frame cell, not by how far from the origin the region lies"""
    if not len(P):
        return np.zeros(2), CDT_EPS_REL * extent
    lo, hi = P.min(0), P.max(0)
    G = 2.0 ** math.ceil(math.log2(max(extent, FRAME_MIN)))
    c = np.round((lo + hi) / 2 / G) * G
    m = float(np.abs(P - c).max())
    return c, max(CDT_EPS_REL * extent, SNAP_ULPS * float(np.spacing(np.float32(max(m, 1e-30)))))


def _snap_axes(P, tol, word):
    """per axis: coordinate values whose sorted neighbour is within tol form one run -> the run's smallest value as
    float32 holds it (edges meant to coincide, computed a few float32 ulps apart, then coincide exactly).  A run is
    bounded: one spanning more than RUN_SPAN x tol (a chain of values each within tol of the next, e.g. a
    densely subdivided, nearly axis-parallel edge) is refused, never straightened"""
    Q = P.copy()
    for ax in (0, 1):
        v = Q[:, ax]
        order = np.argsort(v, kind="stable")
        sv = v[order]
        brk = np.concatenate([[True], np.diff(sv) > tol])
        rid = np.cumsum(brk) - 1
        first = sv[brk]
        last = np.concatenate([sv[np.flatnonzero(brk)[1:] - 1], sv[-1:]])
        span = last - first
        if len(span) and float(span.max()) > RUN_SPAN * tol:
            i = int(np.argmax(span))
            raise RegionRefused(word, f"resolution: {int(np.count_nonzero(rid == i))} {'xy'[ax]} values each within "
                                      f"tol = {tol:.3g} of the next span {float(span[i]):.3g} > {RUN_SPAN:g} tol "
                                      f"(a densely subdivided edge within the resolution of axis-parallel)", "resolution")
        Q[order, ax] = first.astype(np.float32).astype(np.float64)[rid]
    return Q


def _arrange(operands, word, extent):
    """operands: list of (S (m, 2, 2), rule 'evenodd' | 'positive').  -> (V (n, 2), tris (t, 3) CCW, member (t, k) bool,
    tri-edge structure) via delaunay_2d_cdt; ValueError(open) when an operand's winding is not consistent"""
    from mathutils import geometry as mg
    k = len(operands)
    segs = [S.reshape(-1, 2, 2) for S, _rule in operands]
    P = np.concatenate([S.reshape(-1, 2) for S in segs]) if segs else np.zeros((0, 2))
    if not len(P):
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, k), dtype=bool)
    c, tol = _frame(P, extent)
    P = _snap_axes(P - c, tol, word)            # coordinates within the resolution of one value: one value
    pts, edges, owner, j = [], [], [], 0
    for o, S in enumerate(segs):
        for _s in range(len(S)):
            p, q = P[j], P[j + 1]
            j += 2
            if p[0] == q[0] and p[1] == q[1]:
                continue
            i = len(pts)
            pts += [(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))]
            edges.append((i, i + 1))
            owner.append(o)
    if not edges:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, k), dtype=bool)
    Vo, Eo, Fo, _OV, OE, _OF = mg.delaunay_2d_cdt(pts, edges, [], 0, tol, True)
    V = np.array([(v[0], v[1]) for v in Vo], dtype=np.float64).reshape(-1, 2) + c
    T = [tuple(f) for f in Fo]
    if not T:
        return V, np.zeros((0, 3), dtype=np.int64), np.zeros((0, k), dtype=bool)
    T = np.array(T, dtype=np.int64)
    E = np.asarray(owner, dtype=np.int64)
    # signed operand counts per output edge, oriented low -> high vertex id.  The orientation of a sub-edge along its
    # input edge is read COMBINATORIALLY (the walk along the input edge's sub-edges from the output vertex of its start
    # to that of its end): float32 output coordinates can coincide for distinct CDT vertices
    out_of = {}
    for ov, ins in enumerate(_OV):
        for iv in ins:
            out_of[iv] = ov
    subs = {}
    for (u, v), orig in zip(Eo, OE):
        for ie in orig:
            if ie < len(edges):
                subs.setdefault(ie, []).append((u, v))
    cnt = {}
    for ie, lst in subs.items():
        s0, s1 = out_of.get(2 * ie), out_of.get(2 * ie + 1)
        adj = {}
        for u, v in lst:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        x, prev, steps = s0, None, 0
        while x != s1:
            nx = [y for y in adj.get(x, []) if y != prev]
            if len(nx) != 1 or steps > len(lst):
                raise RegionRefused(word, "an operand edge is not a chain in the arrangement")
            y = nx[0]
            key = (x, y) if x < y else (y, x)
            c = cnt.setdefault(key, np.zeros(k, dtype=np.int64))
            c[E[ie]] += 1 if x < y else -1
            prev, x, steps = x, y, steps + 1
    # triangle adjacency
    side = {}
    for t, (x, y, z) in enumerate(T.tolist()):
        for u, v in ((x, y), (y, z), (z, x)):
            side.setdefault((min(u, v), max(u, v)), []).append((t, u, v))
    zero = np.zeros(k, dtype=np.int64)

    def c_into(u, v):                   # count change entering the triangle LEFT of u -> v
        a, b = (u, v) if u < v else (v, u)
        c = cnt.get((a, b), zero)
        return c if u == a else -c
    W = np.zeros((len(T), k), dtype=np.int64)
    seen = np.zeros(len(T), dtype=bool)
    stack = []
    for key, lst in side.items():
        if len(lst) == 1:
            t, u, v = lst[0]
            w = c_into(u, v)
            if seen[t]:
                if np.any(W[t] != w):
                    raise RegionRefused(word, "a region boundary is not closed")
                continue
            W[t], seen[t] = w, True
            stack.append(t)
    while stack:
        t = stack.pop()
        x, y, z = T[t].tolist()
        for u, v in ((x, y), (y, z), (z, x)):
            for (t2, u2, v2) in side[(min(u, v), max(u, v))]:
                if t2 == t:
                    continue
                w = W[t] + c_into(u2, v2)
                if seen[t2]:
                    if np.any(W[t2] != w):
                        raise RegionRefused(word, "a region boundary is not closed")
                    continue
                W[t2], seen[t2] = w, True
                stack.append(t2)
    M = np.zeros((len(T), k), dtype=bool)
    for o, (_S, rule) in enumerate(operands):
        M[:, o] = (W[:, o] % 2 == 1) if rule == "evenodd" else (W[:, o] > 0)
    return V, T, M


def _boundary(V, T, inside, extent):
    """the boundary loops of the member triangles (module docstring): [loop (n, 2) float64] in normal form"""
    if not len(T) or not inside.any():
        return []
    side = {}
    for t, (x, y, z) in enumerate(T.tolist()):
        for u, v in ((x, y), (y, z), (z, x)):
            side.setdefault((min(u, v), max(u, v)), []).append((t, u, v))
    D = []                                             # directed boundary edges, member triangle on the LEFT
    for lst in side.values():
        ins = [(t, u, v) for t, u, v in lst if inside[t]]
        if len(ins) == 1:
            D.append((ins[0][1], ins[0][2]))
    outs = {}
    for u, v in D:
        outs.setdefault(u, []).append(v)
    succ = {}
    for u, v in D:                                     # clockwise-first from the way back (parts touching at a point
        cand = outs[v]                                 # come apart; a bijection at every vertex of a valid boundary)
        if len(cand) == 1:
            succ[(u, v)] = (v, cand[0])
            continue
        b = V[u] - V[v]
        ab = math.atan2(b[1], b[0])

        def cw(w):
            o = V[w] - V[v]
            x = (ab - math.atan2(o[1], o[0])) % (2 * math.pi)
            return x if x > 0 else 2 * math.pi
        succ[(u, v)] = (v, min(cand, key=lambda w: (cw(w), w)))
    used = set()
    loops = []
    for e in sorted(D, key=lambda e: (V[e[0], 0], V[e[0], 1], V[e[1], 0], V[e[1], 1])):
        if e in used:
            continue
        lp, x = [], e
        while x not in used:
            used.add(x)
            lp.append(x[0])
            x = succ[x]
        loops.append(V[lp])
    tol = SIMPLIFY_REL * extent
    res = []
    for L in loops:
        L = _simplify(L, tol)
        if len(L) >= 3 and _area(L) != 0.0:
            res.append(L)
    return res


def _area(L):
    x, y = L[:, 0], L[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _simplify(L, tol):
    """drop repeated points and vertices within tol of the line through their neighbours, a zero-width spike's tip
    included (a turn back within tol: an edge walked both ways) (repeat until stable)"""
    pts = [tuple(p) for p in L]
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        q = [p for i, p in enumerate(pts) if p != pts[i - 1]]
        if len(q) != len(pts):
            pts, changed = q, True
            continue
        n = len(pts)
        for i in range(n):
            a, b, c = np.array(pts[i - 1]), np.array(pts[i]), np.array(pts[(i + 1) % n])
            ac = c - a
            L2 = float(ac @ ac)
            if L2 == 0.0:
                d = float(np.linalg.norm(b - a))
            else:
                d = abs(float(ac[0] * (b - a)[1] - ac[1] * (b - a)[0])) / math.sqrt(L2)
            if d <= tol:
                del pts[i]
                changed = True
                break
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def _start_min(L):
    i = min(range(len(L)), key=lambda j: (L[j, 0], L[j, 1]))
    return np.roll(L, -i, axis=0)


def _inside_pt(p, L):
    """even-odd point in polygon"""
    x, y = p
    xs, ys = L[:, 0], L[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (yn > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = xs + (y - ys) * (xn - xs) / (yn - ys)
    return bool(np.count_nonzero(cond & (x < xc)) % 2)


def _parts(loops, extent):
    """loops -> [[outer, holes...]] in the normal order (module docstring)"""
    outers = [_start_min(L) for L in loops if _area(L) > 0]
    holes = [_start_min(L) for L in loops if _area(L) < 0]
    parts = [[o] for o in outers]
    areas = [_area(o) for o in outers]
    for h in holes:
        # a probe inside the region just off the hole's first edge (the region is on the left of a boundary edge),
        # in the smallest outer loop that contains it
        p0, p1 = h[0], h[1]
        dd = p1 - p0
        ln = float(np.linalg.norm(dd)) or 1.0
        probe = (p0 + p1) / 2 + np.array([-dd[1], dd[0]]) / ln * min(0.25 * ln, 1e-7 * extent)
        best = None
        for i, o in enumerate(outers):
            if _inside_pt(probe, o) and (best is None or areas[i] < areas[best]):
                best = i
        if best is None and outers:
            best = int(np.argmax(areas))
        if best is not None:
            parts[best].append(h)
    for pr in parts:
        pr[1:] = sorted(pr[1:], key=lambda L: (L[0, 0], L[0, 1]))
    parts.sort(key=lambda pr: (pr[0][0, 0], pr[0][0, 1]))
    return parts


def _normal(operands, op, word, extent):
    """operands -> the op's region in normal form (list of parts)"""
    V, T, M = _arrange(operands, word, extent)
    if not len(T):
        return []
    if op == "union":
        ins = M.any(axis=1)
    elif op == "cut":
        ins = M[:, 0] & ~M[:, 1:].any(axis=1)
    elif op == "intersect":
        ins = M.all(axis=1)
    else:                                   # 'one': the single operand
        ins = M[:, 0]
    return _parts(_boundary(V, T, ins, extent), extent)


def _emit(parts):
    """normal form -> one flat Profile piece list (gf.polygon per loop, loops2d order)"""
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    out = []
    for pr in parts:
        for L in pr:
            out += _cad.polygon([(float(x), float(y)) for x, y in L])
    return out


def _data(parts):
    return [[[(float(x), float(y)) for x, y in L] for L in pr] for pr in parts]


# ================================================================================================ buffer
def _offset_loop(L, d):
    """the moved loop of buffer2d (Clipper / GEOS construction): every edge moved d to the RIGHT of travel (outward for
    a counter-clockwise outer and a clockwise hole), mitre joins on the moved side (limited at MITRE_LIMIT |d|), the
    corner itself inserted on the other side (positive winding resolves it)"""
    n = len(L)
    out = []
    for i in range(n):
        p0, v, p1 = L[i - 1], L[i], L[(i + 1) % n]
        u1 = v - p0
        u2 = p1 - v
        u1 = u1 / np.linalg.norm(u1)
        u2 = u2 / np.linalg.norm(u2)
        n1 = np.array([u1[1], -u1[0]]) * d          # moved-side offsets
        n2 = np.array([u2[1], -u2[0]]) * d
        z = float(u1[0] * u2[1] - u1[1] * u2[0])
        c = float(u1 @ u2)
        if abs(z) <= 1e-12 and c > 0:                # straight on
            out.append(v + n1)
            continue
        if z * d < 0 and not (abs(z) <= 1e-12):      # the moved side is the inside of the turn: insert the corner
            out += [v + n1, v.copy(), v + n2]
            continue
        # mitre on the moved side (z * d > 0, or a turn back)
        s = n1 + n2
        den = 1.0 + float((n1 / abs(d)) @ (n2 / abs(d)))
        if den > 1e-12:
            m = s / den
            if float(np.linalg.norm(m)) <= MITRE_LIMIT * abs(d) * (1 + 1e-12):
                out.append(v + m)
                continue
        bl = float(np.linalg.norm(s))
        b = s / bl if bl > 1e-12 * abs(d) else u1          # bisector (a turn back: along the incoming edge)
        Lm = MITRE_LIMIT * abs(d)
        t1 = (Lm - float(n1 @ b)) / float(u1 @ b)
        t2 = (Lm - float(n2 @ b)) / float(u2 @ b) if abs(float(u2 @ b)) > 1e-12 else -t1
        out += [v + n1 + t1 * u1, v + n2 + t2 * u2]
    return np.array(out)


# ================================================================================================ the words
def _num(word, name, v):
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise TypeError(f"gf.{word}: {name} takes a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"gf.{word}: {name} must be finite, got {v!r}")
    return v


def _binary(word, op, a, b):
    Sa, Sb = _region_segments(a, word), _region_segments(b, word)
    ext = _extent(Sa, Sb)
    return _emit(_normal([(Sa, "evenodd"), (Sb, "evenodd")], op, word, ext))


def union2d(a, b):
    """gf.union2d (spec 5.1): the union of two regions (module docstring)"""
    return _binary("union2d", "union", a, b)


def cut2d(a, b):
    """gf.cut2d (spec 5.1): region a minus region b (module docstring)"""
    return _binary("cut2d", "cut", a, b)


def intersect2d(a, b):
    """gf.intersect2d (spec 5.1): the intersection of two regions (module docstring)"""
    return _binary("intersect2d", "intersect", a, b)


def _normal_of(x, word):
    S = _region_segments(x, word)
    ext = _extent(S)
    return _normal([(S, "evenodd")], "one", word, ext), ext


def buffer2d(region, d):
    """gf.buffer2d (spec 5.1): the mitre buffer of a region (module docstring)"""
    w = "buffer2d"
    d = _num(w, "d", d)
    parts, ext = _normal_of(region, w)
    if d == 0.0 or not parts:
        return _emit(parts)
    raw = []
    for pr in parts:
        for L in pr:
            M = _offset_loop(L, d)
            raw.append(np.stack([M, np.roll(M, -1, axis=0)], axis=1))
    S = np.concatenate(raw)
    S = S[np.any(S[:, 0] != S[:, 1], axis=1)]
    ext2 = max(ext, _extent(S))
    return _emit(_normal([(S, "positive")], "one", w, ext2))


def loops2d(region):
    """gf.loops2d (spec 5.9): the normalised region as nested point lists (module docstring)"""
    parts, _ext = _normal_of(region, "loops2d")
    return _data(parts)


def _seg_pt_dist(P, A, B):
    """min distance of points P (n, 2) to segments A -> B (m, 2) -> (n,) """
    AB = B - A
    L2 = (AB * AB).sum(1)
    L2 = np.where(L2 == 0, 1.0, L2)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None, :] - Q) ** 2).sum(2)).min(1)


def distance2d(a, b):
    """gf.distance2d (spec 5.9): shapely's distance between two regions (module docstring)"""
    w = "distance2d"
    pa, _ea = _normal_of(a, w)
    pb, _eb = _normal_of(b, w)
    if not pa or not pb:
        raise ValueError("gf.distance2d: the distance to an empty region is undefined")
    La = [L for pr in pa for L in pr]
    Lb = [L for pr in pb for L in pr]

    def segs(Ls):
        A = np.concatenate([L for L in Ls])
        B = np.concatenate([np.roll(L, -1, axis=0) for L in Ls])
        return A, B
    Aa, Ba = segs(La)
    Ab, Bb = segs(Lb)
    # an area overlap (proper crossing or containment): distance 0
    Sa, Sb = np.stack([Aa, Ba], 1), np.stack([Ab, Bb], 1)
    ext = _extent(Sa, Sb)
    V, T, M = _arrange([(Sa, "evenodd"), (Sb, "evenodd")], w, ext)
    if len(T) and np.any(M[:, 0] & M[:, 1]):
        return 0.0
    dmin = float(min(_seg_pt_dist(Aa, Ab, Bb).min(), _seg_pt_dist(Ab, Aa, Ba).min()))
    # the zero snap = the arrangement's own resolution (so cut2d / union2d and distance2d agree on "apart")
    snap = max(SIMPLIFY_REL * ext, _frame(np.concatenate([Sa.reshape(-1, 2), Sb.reshape(-1, 2)]), ext)[1])
    return dmin if dmin > snap else 0.0


# ================================================================================================ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.region2d.{word}_v1"
    return fn


IMPLEMENTATIONS = {w: {"v1": _label(f, w)} for w, f in (("union2d", union2d), ("cut2d", cut2d),
                                                          ("intersect2d", intersect2d), ("buffer2d", buffer2d),
                                                          ("distance2d", distance2d), ("loops2d", loops2d))}

_ARR = {"mathutils.geometry.delaunay_2d_cdt": {"output_type": 0, "epsilon": "tol = max(CDT_EPS_REL x extent, "
                                               "SNAP_ULPS float32 ulps of the largest |coordinate - c|)",
                                               "frame": "c = bounding-box centre rounded to a multiple of the smallest "
                                               "power of two >= max(extent, FRAME_MIN) (0 within FRAME_MIN / 2 of the "
                                               "origin); CDT on P - c, output + c",
                                               "input snap": "per axis: values within tol of their sorted neighbour "
                                               "-> the run's smallest (float32); a run spanning > RUN_SPAN x tol "
                                               "refused (refuse:region2d(resolution))",
                                               "need_ids": True, "faces": "[]"},
        "membership": "winding walk from the convex hull over orig edges; even-odd (input region) / positive (moved "
                      "loops)",
        "normal form": {"SIMPLIFY_REL": SIMPLIFY_REL, "SNAP_REL": SNAP_REL, "CDT_EPS_REL": CDT_EPS_REL,
                        "SNAP_ULPS": SNAP_ULPS, "RUN_SPAN": RUN_SPAN, "FRAME_MIN": FRAME_MIN, "PLANE_REL": PLANE_REL, "zero-width spikes": "dropped", "loops": "outer CCW, holes CW, start at the smallest (x, y)",
                        "emit": "gf.polygon per loop (line pieces), one flat piece list"}}
NODE_INPUTS = {
    "union2d": {"arrangement": _ARR, "member": "a or b"},
    "cut2d": {"arrangement": _ARR, "member": "a and not b"},
    "intersect2d": {"arrangement": _ARR, "member": "a and b"},
    "buffer2d": {"arrangement": _ARR, "member": "positive winding of the moved loops",
                 "offset": {"join": "mitre", "MITRE_LIMIT": MITRE_LIMIT, "limited mitre": "bevel across the "
                            "bisector at MITRE_LIMIT |d| from the corner", "other side": "corner inserted"}},
    "distance2d": {"arrangement": _ARR, "value": "0 on an area overlap, else min point-segment distance of the two "
                                                 "normalised boundaries (<= max(SIMPLIFY_REL x extent, the arrangement tol): 0)"},
    "loops2d": {"arrangement": _ARR, "value": "[[outer, hole, ...], ...] of (x, y) float tuples"},
}

_REG = ("a region = a Profile (closed loops in z = 0, holes even-odd; arcs at their GN points; [] empty); result in "
        "normal form (outer CCW, holes CW, collinear / repeated points and zero-width spikes dropped at 1e-6 x extent, "
        "loops2d order) as one flat gf.polygon piece list, [] when empty; Blender delaunay_2d_cdt arrangement at a "
        "resolution tol of 16 float32 ulps of the largest |coordinate - c| (c = the bounding-box centre rounded to a multiple "
        "of the smallest power of two >= max(extent, 2), 0 for a region centred within 1 of the origin: "
        "translation-invariant; edges meant to coincide coincide; a gap or "
        "neck within tol of a tie may resolve either way), deterministic, no shapely; an open boundary raises "
        "(refuse:region2d(open)), a per-axis snap run spanning more than 2 tol (a densely subdivided, nearly "
        "axis-parallel edge) raises (refuse:region2d(resolution)), never straightened; words/region2d.py")
SEMANTICS = {
    "union2d": "union2d(a, b) -> Profile: the union of the two regions' areas (shapely union); " + _REG,
    "cut2d": "cut2d(a, b) -> Profile: region a minus region b (shapely difference); " + _REG,
    "intersect2d": "intersect2d(a, b) -> Profile: the intersection of the two regions (shapely intersection); " + _REG,
    "buffer2d": "buffer2d(region, d) -> Profile: the exact mitre buffer of a region = shapely's buffer(d, "
                "join_style='mitre') without GEOS's input simplification (GEOS drops concavities shallower than 0.01 |d| "
                "first, so it can differ by up to 0.01 |d| there) (mitre_limit 5: "
                "beyond 5 |d| bevelled across the bisector): edges moved d outward (d < 0 inward), the positive "
                "winding of the moved loops (merges, closing holes and vanishing parts resolved -- gf.offset2d refuses "
                "a topology change); d = 0 = the region normalised; closing = buffer2d(buffer2d(r, d), -d); " + _REG,
    "distance2d": "distance2d(a, b) -> float: shapely's distance between two regions -- 0 when their areas meet "
                  "(overlap, touch, containment), else the smallest boundary-to-boundary distance, itself 0 when it is "
                  "<= max(1e-6 x the operands' joint extent (bounding-box diagonal: the normal form's resolution), the "
                  "arrangement resolution tol: regions union2d / cut2d see as meeting); an empty "
                  "operand raises; immediate; " + _REG,
    "loops2d": "loops2d(region) -> list: the normalised region as data [[outer, hole, ...], ...]: one entry per "
               "connected part (parts touching at a point are separate), loops of (x, y) floats, outer CCW, holes CW, "
               "each starting at its smallest (x, y), parts and holes ordered by that point; [] when empty; "
               "immediate; " + _REG,
}
