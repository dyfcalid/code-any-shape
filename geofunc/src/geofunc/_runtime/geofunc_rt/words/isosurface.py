"""    isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None)                -> Mesh   (5.4, NEW v1)

  inside      the samples with grid > level (strict); a sample equal to level is outside.
  vertices    one per lattice edge whose two samples are on different sides, at the linear interpolation
              p + t e_a, t = (f(p) - level) / (f(p) - f(p + e_a)) (float64, then the mesh's float32) -- the vertex set of
              skimage's marching_cubes on the same grid; numbered by edge: axis 0 edges, then axis 1, then axis 2, each in
              C order of the edge's lower sample.  A sample exactly at level puts the vertices of its edges on the sample
              (they are not merged: skimage's allow_degenerate=True).
  faces       per cube the surface loops are walked on the cube's six faces: a face with two crossings has one
              segment; a face with four (the ambiguous face) is resolved by the asymptotic decider -- the inside corners
              are joined iff f_a f_c > f_b f_d (f = grid - level, a / c the inside diagonal; equality: separated) --
              the same test on both cubes that share the face, so the surface has no crack.  Each loop (starting at its
              lowest edge id) is cut into the fan of triangles from its first vertex, unless a fan diagonal would join
              two vertices of one cube face (the neighbour cube can use the same pair: a non-manifold edge) -- then
              the first triangulation in a fixed search order whose diagonals join no two vertices of one face;
              a loop that has none (the 9-vertex tunnel loop of two joined ambiguous faces) is fanned around one
              centre vertex, the mean of its vertices (Lewiner's vertex 12), numbered after the edge vertices in cube
              order; triangles in cube C order, then loop, then triangulation order.  No cube-interior test
              (skimage's Lewiner tables also test the cube interior, and their tunnels / centre vertices sit in other
              configurations: the vertex sets differ only there).
  orientation every triangle wound counter-clockwise seen from the outside (normal toward LOWER values: outward of
              the inside region, positive signed volume), for any positive spacing.  skimage's raw triangles wind the
              other way (negative signed volume); the source re-orients them outward (normals_make_consistent(
              inside=False)), which is the word's orientation.
  closed      every edge of the mesh is in exactly two triangles when the inside region does not touch the grid's
              border -- pad the grid (np.pad(grid, 1)) to close it, as the source does; otherwise the surface is open
              along the border.  No crossing at all: the empty Mesh.

Deterministic (numpy only, no skimage: Blender's Python has none); a vectorised table walk: the loop table of each (cube
case, ambiguous-face decisions) is derived at first use from the face rule above (no hand-copied 256-row table).
Refused: a grid that is not 3-D / has an axis < 2 / a non-finite value (ValueError), a non-number level, spacing not 3
positive finite numbers, origin not 3 finite numbers (TypeError / ValueError).  Lowering: the mesh is built with
Mesh.vertices / loops / polygons foreach_set (= from_pydata(V, [], F) order) and handed back as a GN value (Object Info,
RELATIVE).  tag= (a 5.4 construct: the runtime front end names the faces, spec 6) is popped before the module is
called.  Export to plain bpy (spec 9): this module's marching_cubes() + from_pydata.

Module level: stdlib + numpy (Blender's bundled Python); bpy lazily.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

VERSION = "gf_isosurface-2026-10-29a"
WORDS = ("isosurface",)
GRID_MAX = 2 ** 27          # samples: a guard against a runaway grid (512^3 = 2^27)

# cube corners c = dx + 2 dy + 4 dz; edges e = 4 a + (o1 + 2 o2), (o1, o2) = the offsets on the other two axes in order
_CORNER = np.array([(c & 1, (c >> 1) & 1, (c >> 2) & 1) for c in range(8)])
_OTHER = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def _edge_corners(e):
    a, r = divmod(e, 4)
    o1, o2 = r & 1, r >> 1
    lo = [0, 0, 0]
    u, v = _OTHER[a]
    lo[u], lo[v] = o1, o2
    hi = list(lo)
    hi[a] = 1
    return (lo[0] + 2 * lo[1] + 4 * lo[2]), (hi[0] + 2 * hi[1] + 4 * hi[2])


EDGES = tuple(_edge_corners(e) for e in range(12))
_EDGE_OF = {frozenset(p): e for e, p in enumerate(EDGES)}
_EDGE_MID = np.array([(_CORNER[a] + _CORNER[b]) / 2.0 for a, b in EDGES])


def _face_cycle(a, s):
    """the four corners of face (axis a, side s) in cyclic order, its outward normal"""
    u, v = _OTHER[a]
    cyc = []
    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
        p = [0, 0, 0]
        p[a], p[u], p[v] = s, du, dv
        cyc.append(p[0] + 2 * p[1] + 4 * p[2])
    n = np.zeros(3)
    n[a] = 1.0 if s else -1.0
    return tuple(cyc), n


FACES = tuple(_face_cycle(a, s) for a in range(3) for s in (0, 1))     # face f = 2 a + s


def _orient(s, e, c, inside_c, n):
    """segment between cube edges s, e on a face (outward normal n): ordered so the INSIDE corners are on its right
    seen from outside the cube (so the loops come out counter-clockwise seen from the outside region; the final
    triangles are checked by the tests)"""
    ps, pe, pc = _EDGE_MID[s], _EDGE_MID[e], _CORNER[c].astype(float)
    side = float(np.dot(np.cross(pe - ps, pc - ps), n))       # > 0: c on the left
    want_left = not inside_c
    return (s, e) if (side > 0) == want_left else (e, s)


def _loops(case, decide):
    """surface loops of one cube (lists of cube edge ids, each starting at its lowest id, in order of that id); `decide`
    = 6-bit word: bit f set = face f's inside corners joined (read only on ambiguous faces)"""
    ins = [(case >> c) & 1 for c in range(8)]
    nxt = {}
    for f, (cyc, n) in enumerate(FACES):
        fi = [ins[c] for c in cyc]
        cross = [k for k in range(4) if fi[k] != fi[(k + 1) % 4]]      # edge k joins cyc[k] and cyc[k+1]
        eid = [_EDGE_OF[frozenset((cyc[k], cyc[(k + 1) % 4]))] for k in range(4)]
        if not cross:
            continue
        if len(cross) == 2:
            k0, k1 = cross
            segs = [(_orient(eid[k0], eid[k1], cyc[0], fi[0], n))]
        else:                                                          # ambiguous: alternating corners
            joined = (decide >> f) & 1
            # cut off corner cyc[k] (between edges k-1 and k): the outside corners when the inside ones are joined
            segs = []
            for k in range(4):
                if fi[k] == (0 if joined else 1):
                    segs.append(_orient(eid[(k - 1) % 4], eid[k], cyc[k], fi[k], n))
        for s, e in segs:
            if s in nxt:
                raise AssertionError(f"isosurface table: edge {s} starts two segments (case {case}, {decide})")
            nxt[s] = e
    if sorted(nxt) != sorted(nxt.values()):
        raise AssertionError(f"isosurface table: open loop (case {case}, decide {decide})")
    loops, seen = [], set()
    for s in sorted(nxt):
        if s in seen:
            continue
        lp, x = [], s
        while x not in seen:
            seen.add(x)
            lp.append(x)
            x = nxt[x]
        loops.append(lp)
    return loops


_TABLE = {}
_FACES_OF_EDGE = tuple(frozenset(f for f, (cyc, _n) in enumerate(FACES) if set(EDGES[e]) <= set(cyc))
                       for e in range(12))


def _share(e1, e2):
    """two cube edges on one cube face (a diagonal between them would lie in that face, where the neighbour cube's
    surface can use the same vertex pair: a non-manifold edge)"""
    return bool(_FACES_OF_EDGE[e1] & _FACES_OF_EDGE[e2])


def _tri_search(P):
    """the first triangulation of polygon P (search order: the triangle on side P[0]-P[-1] with apex P[1], P[2] ...)
    whose diagonals join no two vertices of one cube face; None when there is none"""
    n = len(P)
    if n == 3:
        return [tuple(P)]
    for k in range(1, n - 1):
        if (k > 1 and _share(P[0], P[k])) or (k < n - 2 and _share(P[k], P[-1])):
            continue
        left = _tri_search(P[:k + 1]) if k > 1 else []
        if left is None:
            continue
        right = _tri_search(P[k:]) if k < n - 2 else []
        if right is None:
            continue
        return left + [(P[0], P[k], P[-1])] + right
    return None


def _triangulate(lp, centre_id):
    """the loop's triangles, wound as the loop: the fan from lp[0] unless one of its diagonals joins two vertices of one
    cube face, then _tri_search (every diagonal then belongs to this cube alone: each mesh edge in exactly two
    triangles on a closed surface); a loop with no such triangulation (the 9-vertex tunnel loops of two joined
    ambiguous faces) is fanned around one centre vertex `centre_id` (Lewiner's vertex 12: the mean of the loop's
    vertices).  -> (triangles, used the centre)"""
    if all(not _share(lp[0], lp[i]) for i in range(2, len(lp) - 1)):
        return [(lp[0], lp[i], lp[i + 1]) for i in range(1, len(lp) - 1)], False
    t = _tri_search(lp)
    if t is not None:
        return t, False
    return [(centre_id, lp[i], lp[(i + 1) % len(lp)]) for i in range(len(lp))], True


_CENTRES = {}


def _ambiguous_faces(case):
    out = 0
    for f, (cyc, _n) in enumerate(FACES):
        fi = [(case >> c) & 1 for c in cyc]
        if fi[0] == fi[2] and fi[1] == fi[3] and fi[0] != fi[1]:
            out |= 1 << f
    return out


AMBIG = tuple(_ambiguous_faces(c) for c in range(256))


def triangles(case, decide):
    """(m, 3) int array: the triangles of the cube's loops (decide masked to the ambiguous faces) as cube edge ids
    0 .. 11 and 12 + j = the centre vertex of centre loop j (centre_loops(case, decide)[j])"""
    key = (case, decide & AMBIG[case])
    t = _TABLE.get(key)
    if t is None:
        tris, cen = [], []
        for lp in _loops(*key):
            tt, used = _triangulate(lp, 12 + len(cen))
            tris += tt
            if used:
                cen.append(tuple(lp))
        t = np.array(tris, dtype=np.int64).reshape(-1, 3)
        _TABLE[key] = t
        _CENTRES[key] = tuple(cen)
    return t


def centre_loops(case, decide):
    """the loops of (case, decide) that are fanned around a centre vertex (cube edge ids), in loop order"""
    triangles(case, decide)
    return _CENTRES[(case, decide & AMBIG[case])]


# ================================================================================================ core
def _finite3(name, v, positive=False):
    try:
        vals = [float(x) for x in v]
    except TypeError:
        raise TypeError(f"gf.isosurface: {name} takes 3 numbers, got {v!r}") from None
    if len(vals) != 3 or any(isinstance(x, bool) for x in v):
        raise TypeError(f"gf.isosurface: {name} takes 3 numbers, got {v!r}")
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"gf.isosurface: {name} must be finite, got {v!r}")
    if positive and not all(x > 0 for x in vals):
        raise ValueError(f"gf.isosurface: {name} must be > 0 on every axis, got {v!r}")
    return np.array(vals, dtype=np.float64)


def marching_cubes(grid, level, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    """(V float64 (n, 3), F int64 (m, 3)) of the word (module docstring); pure numpy"""
    try:
        g = np.asarray(grid, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError("gf.isosurface: grid must be a 3-D array of numbers") from None
    if g.ndim != 3:
        raise ValueError(f"gf.isosurface: grid must be 3-D, got shape {g.shape}")
    if min(g.shape) < 2:
        raise ValueError(f"gf.isosurface: every grid axis needs >= 2 samples, got shape {g.shape}")
    if g.size > GRID_MAX:
        raise ValueError(f"gf.isosurface: {g.size} samples > {GRID_MAX}")
    if not np.all(np.isfinite(g)):
        raise ValueError("gf.isosurface: grid holds a non-finite value")
    if isinstance(level, bool) or not isinstance(level, numbers.Real) or not math.isfinite(float(level)):
        raise TypeError(f"gf.isosurface: level takes a finite number, got {level!r}")
    sp = _finite3("spacing", spacing, positive=True)
    org = _finite3("origin", origin)
    f = g - float(level)
    ins = f > 0
    nx, ny, nz = g.shape
    # ---- vertices, one per crossing lattice edge (axis-major, C order)
    vid, V, n = [], [], 0
    for a in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[a], sl1[a] = slice(0, -1), slice(1, None)
        f0, f1 = f[tuple(sl0)], f[tuple(sl1)]
        cr = ins[tuple(sl0)] != ins[tuple(sl1)]
        idx = np.full(cr.shape, -1, dtype=np.int64)
        k = int(cr.sum())
        idx[cr] = np.arange(n, n + k)
        n += k
        p = np.argwhere(cr).astype(np.float64)                         # C order
        a0, a1 = f0[cr], f1[cr]
        t = a0 / (a0 - a1)
        p[:, a] += t
        V.append(p)
        vid.append(idx)
    V = np.concatenate(V) * sp + org if n else np.zeros((0, 3))
    if n == 0:
        return V, np.zeros((0, 3), dtype=np.int64)
    # ---- active cubes
    case = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int64)
    fc = []
    for c in range(8):
        dx, dy, dz = _CORNER[c]
        sl = (slice(dx, nx - 1 + dx), slice(dy, ny - 1 + dy), slice(dz, nz - 1 + dz))
        case |= ins[sl].astype(np.int64) << c
        fc.append(sl)
    act = np.flatnonzero((case != 0) & (case != 255))
    ci = np.array(np.unravel_index(act, case.shape)).T                # (k, 3) cube lower corners, C order
    cs = case.reshape(-1)[act]
    fv = np.stack([f[fc[c]].reshape(-1)[act] for c in range(8)], axis=1)     # (k, 8)
    decide = np.zeros(len(act), dtype=np.int64)
    amb = np.array(AMBIG, dtype=np.int64)[cs]
    for fi, (cyc, _n) in enumerate(FACES):
        on = (amb >> fi) & 1 == 1
        if not on.any():
            continue
        q = fv[on][:, list(cyc)]
        in0 = q[:, 0] > 0                                               # inside diagonal (0, 2) else (1, 3)
        pin = np.where(in0, q[:, 0] * q[:, 2], q[:, 1] * q[:, 3])
        pout = np.where(in0, q[:, 1] * q[:, 3], q[:, 0] * q[:, 2])
        decide[on] |= (pin > pout).astype(np.int64) << fi
    # cube edge -> global vertex id
    EV = np.empty((len(act), 12), dtype=np.int64)
    for e in range(12):
        a, r = divmod(e, 4)
        o = [0, 0, 0]
        u, v = _OTHER[a]
        o[u], o[v] = r & 1, r >> 1
        EV[:, e] = vid[a][ci[:, 0] + o[0], ci[:, 1] + o[1], ci[:, 2] + o[2]]
    keys = cs * 64 + (decide & amb)
    uk, inv = np.unique(keys, return_inverse=True)
    parts, order, cpos, cord = [], [], [], []
    ncen = 0
    for j, k in enumerate(uk.tolist()):
        T = triangles(k // 64, k % 64)
        if not len(T):
            continue
        rows = np.flatnonzero(inv == j)
        cl = centre_loops(k // 64, k % 64)
        EVx = EV[rows]
        if cl:                      # centre vertices: placeholder ids -(1 + running index), renumbered in cube order below
            ext = np.empty((len(rows), len(cl)), dtype=np.int64)
            for c, lp in enumerate(cl):
                cpos.append(V[EVx[:, list(lp)]].mean(axis=1))
                cord.append(np.stack([rows, np.full(len(rows), c)], axis=1))
                ext[:, c] = -(1 + ncen + np.arange(len(rows)))
                ncen += len(rows)
            EVx = np.concatenate([EVx, ext], axis=1)
        tri = EVx[:, T]                                                 # (r, m, 3)
        parts.append(tri.reshape(-1, 3))
        order.append(np.stack([np.repeat(rows, len(T)), np.tile(np.arange(len(T)), len(rows))], axis=1))
    F = np.concatenate(parts)
    o = np.concatenate(order)
    F = F[np.lexsort((o[:, 1], o[:, 0]))]
    if ncen:                        # centre vertices after the edge vertices, in (cube C order, centre loop) order
        cp, co = np.concatenate(cpos), np.concatenate(cord)
        rank = np.empty(ncen, dtype=np.int64)
        srt = np.lexsort((co[:, 1], co[:, 0]))
        rank[srt] = np.arange(ncen)
        neg = F < 0
        F[neg] = len(V) + rank[-F[neg] - 1]
        V = np.concatenate([V, cp[srt]])
    if np.any(F < 0):
        raise AssertionError("gf.isosurface: a triangle references an edge without a crossing")
    return V, F


# ================================================================================================ the word
def isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0)):
    """gf.isosurface (spec 5.4): marching cubes of a scalar grid (module docstring)"""
    V, F = marching_cubes(grid, level, spacing, origin)
    import bpy
    from .. import edge_ops
    me = bpy.data.meshes.new(edge_ops._nm("isom"))
    nv, nf = len(V), len(F)
    me.vertices.add(nv)
    me.loops.add(3 * nf)
    me.polygons.add(nf)
    if nv:
        me.vertices.foreach_set("co", V.astype(np.float32).reshape(-1))
    if nf:
        me.loops.foreach_set("vertex_index", F.astype(np.int32).reshape(-1))
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * nf, 3, dtype=np.int32))
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(edge_ops._nm("iso"), me)
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(False)
    return edge_ops.handback(ob, like=None)


# ================================================================================================ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.isosurface.{word}_v1"
    return fn


IMPLEMENTATIONS = {"isosurface": {"v1": _label(isosurface, "isosurface")}}

NODE_INPUTS = {
    "isosurface": {
        "marching cubes (numpy, this module)": {"inside": "grid > level", "ambiguous face": "asymptotic decider "
                                                "f_a f_c > f_b f_d (joined)", "triangulation": "fan from the loop's "
                                                "first vertex (its lowest cube edge id) unless a fan diagonal joins two "
                                                "vertices of one cube face, then the first triangulation with no "
                                                "diagonal on a cube face (_tri_search)", "interior test": "none",
                                                "centre vertex": "only a loop with no such triangulation (the 9-vertex "
                                                "tunnel loop of two joined ambiguous faces): fanned around the mean of "
                                                "its vertices (Lewiner's vertex 12)"},
        "Mesh (foreach_set)": {"vertices": "<V float32>", "polygons": "<F triangles>", "calc_edges": True},
        "handback": {"node": "GeometryNodeObjectInfo", "transform_space": "RELATIVE", "As Instance": False},
    },
}

SEMANTICS = {
    "isosurface": "isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None) -> Mesh: the level "
                  "set grid = level of a 3-D scalar grid (every axis >= 2 samples; grid[i, j, k] at origin + (i, "
                  "j, k) * spacing) by marching cubes in numpy: inside = grid > level; one vertex per crossing "
                  "lattice edge at the linear interpolation (skimage's vertex set), numbered axis 0 / 1 / 2 edges "
                  "in C order; ambiguous faces by the asymptotic decider (inside corners joined iff f_a f_c > f_b "
                  "f_d), no interior test; each cube loop triangulated without a diagonal on a cube face (the fan "
                  "from its first vertex when no fan diagonal lies on a face, else the first such triangulation; a "
                  "loop with none -- the 9-vertex tunnel loop of two joined ambiguous faces -- fanned around one "
                  "centre vertex = the mean of its vertices, Lewiner's vertex 12), counter-clockwise seen from the "
                  "lower values (normals outward of the inside: the source's re-oriented skimage mesh); closed "
                  "(each edge in two triangles) wherever the inside does not touch the grid border (pad the grid "
                  "to close it); no crossing = the empty Mesh; deterministic, no skimage. Refused: a non-3-D grid, "
                  "an axis < 2, a non-finite sample, level / spacing (3 positive) / origin (3) not finite numbers. "
                  "words/isosurface.py",
}
