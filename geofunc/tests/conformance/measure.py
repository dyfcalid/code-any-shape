# SPDX-License-Identifier: Apache-2.0
"""What the conformance suite measures on a GLB, and the one tolerance comparison it allows -- standard library only.

``measure(path)`` reads a GLB with ``tests/meshsig.py`` (world positions in Blender's Z-up frame, triangles in scene
order) and returns:

  h_geo, h_pos, n_pos, n_tris, n_glb_verts   the order-independent digest of meshsig.py and its counts
  bbox                                       [xmin, ymin, zmin, xmax, ymax, zmax] of the world positions
  area                                       the sum of the triangle areas
  volume                                     the signed volume (divergence theorem; > 0 for outward faces)
  varea                                      the vector area (sum of the triangle area vectors)
  boundary, nonmanifold                      edges on one triangle / on more than two (positions welded by value)
  oriented                                   every edge is used once in each direction (or its use counts agree)
  closed                                     no boundary edge, no non-manifold edge, oriented, at least one triangle
  comp, euler, genus                         connected components (by shared positions), the Euler characteristic,
                                             the genus of a closed oriented result ((2 comp - euler) / 2), else None
  degenerate                                 triangles with two equal positions (left out of the topology)

The two tolerance relations of docs/spec.md 12.3:

  ``tol_equal(a, b)``       the distinct vertex sets lie within 1e-6 of the joint bounding-box diagonal of each other
                            both ways, the areas agree within 1e-6 relative, the orientation agrees (signed volume
                            within 1e-6 relative + 1e-6 x area x diagonal, vector area within 1e-6 x area); the
                            triangle counts may differ (one triangle can split where two texts build the same
                            surface): the relation for TEXT equivalence (the suite's ``close``)
  ``tol_equal_tris(a, b)``  tol_equal and the same number of triangles: the relation a runtime reproduces a
                            tolerance-class program within (the multi-section bridge loft) -- its golden check

``pack_mesh`` / ``unpack_mesh`` keep a reference mesh in a golden file (zlib + base64 of little-endian float64
positions and int32 triangles).
"""
from __future__ import annotations

import base64
import math
import os
import struct
import sys
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_HERE) not in sys.path:                 # tests/: meshsig.py
    sys.path.insert(0, os.path.dirname(_HERE))
import meshsig  # noqa: E402

TOL_VERT = 1e-6
TOL_AREA = 1e-6
TOL_ORIENT = 1e-6


def _weld(V, T):
    """-> (unique positions sorted, triangle position ids) with -0.0 read as 0.0"""
    W = [(x + 0.0, y + 0.0, z + 0.0) for x, y, z in V]
    uniq = sorted(set(W))
    rank = {v: k for k, v in enumerate(uniq)}
    return uniq, [(rank[W[i]], rank[W[j]], rank[W[k]]) for i, j, k in T]


def _tri_vectors(V, T):
    """yield (a, b, c) position triples (float) of every triangle"""
    for i, j, k in T:
        yield V[i], V[j], V[k]


def area_volume(V, T):
    """-> (area, signed volume, vector area) of the triangle soup"""
    area = vol = 0.0
    vx = vy = vz = 0.0
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in _tri_vectors(V, T):
        ux, uy, uz = bx - ax, by - ay, bz - az
        wx, wy, wz = cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
        area += 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
        vx += 0.5 * nx
        vy += 0.5 * ny
        vz += 0.5 * nz
        vol += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6.0
    return area, vol, [vx, vy, vz]


def measure(path) -> dict:
    """the measures of the module doc, for the GLB at `path`"""
    sig = meshsig.signature(path)
    V, T, _counts = meshsig.soup(path)
    out = {k: sig[k] for k in ("h_geo", "h_pos", "n_pos", "n_tris", "n_glb_verts")}
    if V:
        xs, ys, zs = zip(*V)
        out["bbox"] = [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]
    else:
        out["bbox"] = None
    out["area"], out["volume"], out["varea"] = area_volume(V, T)
    if not T:
        out.update(boundary=0, nonmanifold=0, oriented=True, closed=False, comp=0, euler=None, genus=None,
                   degenerate=0)
        return out
    uniq, tri = _weld(V, T)
    good = [t for t in tri if t[0] != t[1] and t[1] != t[2] and t[0] != t[2]]
    out["degenerate"] = len(tri) - len(good)
    directed, undirected = {}, {}
    for a, b, c in good:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected[key] = undirected.get(key, 0) + 1
    out["boundary"] = sum(1 for n in undirected.values() if n == 1)
    out["nonmanifold"] = sum(1 for n in undirected.values() if n > 2)
    oriented = all(directed.get((v, u), 0) == n for (u, v), n in directed.items())
    out["oriented"] = oriented
    out["closed"] = bool(out["boundary"] == 0 and out["nonmanifold"] == 0 and oriented and good)
    parent = list(range(len(uniq)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    used = set()
    for a, b, c in good:
        used.update((a, b, c))
        ra = find(a)
        for q in (b, c):
            rq = find(q)
            if rq != ra:
                parent[rq] = ra
    out["comp"] = len({find(v) for v in used})
    out["euler"] = len(used) - len(undirected) + len(good)
    out["genus"] = (2 * out["comp"] - out["euler"]) // 2 if out["closed"] else None
    return out


# ------------------------------------------------------------------------------------------- the tolerance class
def _cells(points, h):
    grid = {}
    for k, (x, y, z) in enumerate(points):
        grid.setdefault((math.floor(x / h), math.floor(y / h), math.floor(z / h)), []).append(k)
    return grid


def _max_nn(src, dst, tol):
    """the largest nearest-neighbour distance from `src` to `dst` when it is <= tol, else a value > tol"""
    if not src:
        return 0.0
    if not dst:
        return float("inf")
    h = tol if tol > 0 else 1e-12
    grid = _cells(dst, h)
    worst = 0.0
    for x, y, z in src:
        cx, cy, cz = math.floor(x / h), math.floor(y / h), math.floor(z / h)
        best = float("inf")
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                for k in (cz - 1, cz, cz + 1):
                    for q in grid.get((i, j, k), ()):
                        px, py, pz = dst[q]
                        d = math.sqrt((px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2)
                        if d < best:
                            best = d
        if best > tol:
            return best if best != float("inf") else 2 * tol + 1.0
        worst = max(worst, best)
    return worst


def tol_equal(a, b) -> tuple:
    """(ok, stats) for two meshes given as (positions, triangles): the module doc's tol_equal (no count clause)"""
    VA, TA = a
    VB, TB = b
    st = {"n_tris": [len(TA), len(TB)]}
    if not VA or not VB:
        return (not VA and not VB), st
    ua, ub = sorted(set((x + 0.0, y + 0.0, z + 0.0) for x, y, z in VA)), sorted(
        set((x + 0.0, y + 0.0, z + 0.0) for x, y, z in VB))
    lo = [min(min(p[i] for p in ua), min(p[i] for p in ub)) for i in range(3)]
    hi = [max(max(p[i] for p in ua), max(p[i] for p in ub)) for i in range(3)]
    diag = math.sqrt(sum((h - l) ** 2 for l, h in zip(lo, hi))) or 1.0
    tol = TOL_VERT * diag
    aa, va, wa = area_volume(VA, TA)
    ab, vb, wb = area_volume(VB, TB)
    amax = max(aa, ab, 1e-12)
    st["diag"] = diag
    st["vert_dev"] = max(_max_nn(ua, ub, tol), _max_nn(ub, ua, tol)) / diag
    st["area_rel"] = abs(aa - ab) / amax
    st["vol"] = [va, vb]
    st["vol_dev"] = abs(va - vb) / (TOL_ORIENT * max(abs(va), abs(vb)) + TOL_VERT * amax * diag + 1e-300)
    st["varea_dev"] = math.sqrt(sum((p - q) ** 2 for p, q in zip(wa, wb))) / (TOL_ORIENT * amax)
    ok = (st["vert_dev"] <= TOL_VERT and st["area_rel"] <= TOL_AREA and st["vol_dev"] <= 1.0
          and st["varea_dev"] <= 1.0)
    return ok, st


def tol_equal_tris(a, b) -> tuple:
    """(ok, stats): tol_equal(a, b) and the same number of triangles (the tolerance class's relation)"""
    ok, st = tol_equal(a, b)
    return bool(ok and len(a[1]) == len(b[1])), st


def mesh_of(path):
    """(positions, triangles) of a GLB, world frame, scene order"""
    V, T, _counts = meshsig.soup(path)
    return V, T


def pack_mesh(V, T) -> dict:
    pos = struct.pack(f"<{3 * len(V)}d", *(c for v in V for c in v))
    tri = struct.pack(f"<{3 * len(T)}i", *(i for t in T for i in t))
    return {"n_pos": len(V), "n_tris": len(T),
            "pos": base64.b64encode(zlib.compress(pos, 9)).decode("ascii"),
            "tri": base64.b64encode(zlib.compress(tri, 9)).decode("ascii")}


def unpack_mesh(d) -> tuple:
    pos = zlib.decompress(base64.b64decode(d["pos"]))
    tri = zlib.decompress(base64.b64decode(d["tri"]))
    p = struct.unpack(f"<{3 * d['n_pos']}d", pos)
    t = struct.unpack(f"<{3 * d['n_tris']}i", tri)
    return ([tuple(p[k:k + 3]) for k in range(0, len(p), 3)], [tuple(t[k:k + 3]) for k in range(0, len(t), 3)])
