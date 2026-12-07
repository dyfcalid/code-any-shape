# SPDX-License-Identifier: Apache-2.0
"""The order-independent triangle digest of a GLB, with the standard library alone.

``h_geo`` is equal for two files iff they hold the same oriented triangles on the same vertex
positions, whatever the order of vertices, triangles and objects and however normals split the
vertices:

  1. the file is read in scene order (roots, depth first; node by node, primitive by primitive)
     and every position is taken to world space, in Blender's Z-up frame
     ((x, y, z) = (x, -z, y) of the file's Y-up frame);
  2. -0.0 becomes 0.0; the distinct positions are sorted (x, then y, then z) and numbered;
  3. every triangle is written with its positions' numbers, rotated to start at its smallest
     number (the winding kept), and the triangles are sorted;
  4. sha1 over the sorted positions (little-endian float64), ``|``, the sorted triangles
     (little-endian int64); the first 20 hex digits.

This is the rule of the reference signature the golden digests were recorded with.  The two
agree bit for bit whenever every node transform of the file is a translation, an axis flip /
permutation or a scale -- world positions are then exact in any order of the arithmetic --
which holds for the files the runtime writes (its meshes are exported in world coordinates).
A rotated node is taken to world space here with plain double arithmetic, left to right.
"""
import hashlib
import json
import struct

_CT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_I4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
# glTF Y-up -> Blender Z-up: (x, y, z)_b = (x, -z, y)_g
_YUP = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, _ver, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path}: not a GLB")
    off, js, bin_ = 12, None, b""
    while off < min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_ = chunk
        off += 8 + clen
    if js is None:
        raise ValueError(f"{path}: GLB without a JSON chunk")
    return js, bin_


def accessor(js, bin_, i):
    """-> (flat tuple of numbers, components per element)"""
    acc = js["accessors"][i]
    code, size = _CT[acc["componentType"]]
    nc, n = _NC[acc["type"]], int(acc["count"])
    if "sparse" in acc:
        raise ValueError("sparse accessor")
    if "bufferView" not in acc:
        return (0,) * (n * nc), nc
    bv = js["bufferViews"][acc["bufferView"]]
    if bv.get("buffer", 0) != 0:
        raise ValueError("GLB with an external buffer")
    start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0) or 0)
    if stride and stride != size * nc:
        out = []
        for k in range(n):
            out.extend(struct.unpack_from(f"<{nc}{code}", bin_, start + k * stride))
        return tuple(out), nc
    return struct.unpack_from(f"<{n * nc}{code}", bin_, start), nc


def _mul(a, b):
    return [[a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j] for j in range(4)]
            for i in range(4)]


def _local(node):
    if "matrix" in node:
        m = [float(c) for c in node["matrix"]]                 # column-major
        return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    M = [row[:] for row in _I4]
    if "scale" in node:
        s = [float(c) for c in node["scale"]] + [1.0]
        M = _mul([[s[i] if i == j else 0.0 for j in range(4)] for i in range(4)], M)
    if "rotation" in node:
        x, y, z, w = (float(c) for c in node["rotation"])
        R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
             [0.0, 0.0, 0.0, 1.0]]
        M = _mul(R, M)
    if "translation" in node:
        t = [float(c) for c in node["translation"]]
        T = [row[:] for row in _I4]
        T[0][3], T[1][3], T[2][3] = t
        M = _mul(T, M)
    return M


def soup(path):
    """-> (world positions [(x, y, z)], triangles [(i, j, k)] indexing them, counts) in scene order"""
    js, bin_ = read_glb(path)
    nodes, scenes = js.get("nodes", []), js.get("scenes", [])
    roots = scenes[js.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))
    V, T, counts = [], [], {"n_prims": 0, "n_nodes": 0, "n_points": 0, "n_lines": 0}
    stack = [(r, _YUP) for r in reversed(roots)]
    while stack:
        ni, parent = stack.pop()
        node = nodes[ni]
        M = _mul(parent, _local(node))
        if "mesh" in node:
            counts["n_nodes"] += 1
            for prim in js["meshes"][node["mesh"]]["primitives"]:
                mode = prim.get("mode", 4)
                pos, nc = accessor(js, bin_, prim["attributes"]["POSITION"])
                if nc != 3:
                    raise ValueError("POSITION is not VEC3")
                idx = accessor(js, bin_, prim["indices"])[0] if "indices" in prim else tuple(range(len(pos) // 3))
                if mode == 0:
                    counts["n_points"] += len(idx)
                    continue
                if mode in (1, 2, 3):
                    counts["n_lines"] += len(idx)
                    continue
                if mode != 4:
                    raise ValueError(f"primitive mode {mode} (strip / fan) not supported")
                off = len(V)
                (a, b, c, tx), (d, e, f, ty), (g, h, i, tz) = M[0], M[1], M[2]
                for k in range(0, len(pos), 3):
                    x, y, z = pos[k], pos[k + 1], pos[k + 2]
                    V.append((x * a + y * b + z * c + tx, x * d + y * e + z * f + ty, x * g + y * h + z * i + tz))
                T.extend((idx[k] + off, idx[k + 1] + off, idx[k + 2] + off) for k in range(0, len(idx) - 2, 3))
                counts["n_prims"] += 1
        for child in reversed(node.get("children", [])):
            stack.append((child, M))
    return V, T, counts


def signature(path) -> dict:
    """``h_geo`` (module doc), ``h_pos`` (the positions alone) and the counts of a GLB."""
    V, T, out = soup(path)
    out.update(n_glb_verts=len(V), n_tris=len(T))
    if not V:
        out.update(n_pos=0, h_geo="empty", h_pos="empty")
        return out
    W = [tuple(c + 0.0 for c in v) for v in V]                # -0.0 + 0.0 = 0.0: the same point
    uniq = sorted(set(W))
    rank = {v: k for k, v in enumerate(uniq)}
    out["n_pos"] = len(uniq)
    h = hashlib.sha1(struct.pack(f"<{3 * len(uniq)}d", *(c for v in uniq for c in v)))
    out["h_pos"] = h.hexdigest()[:20]
    if T:
        tris = []
        for i, j, k in T:
            a, b, c = rank[W[i]], rank[W[j]], rank[W[k]]
            if b < a and b <= c:                               # start at the FIRST smallest number
                a, b, c = b, c, a
            elif c < a and c < b:
                a, b, c = c, a, b
            tris.append((a, b, c))
        tris.sort()
        h.update(b"|")
        h.update(struct.pack(f"<{3 * len(tris)}q", *(c for t in tris for c in t)))
    out["h_geo"] = h.hexdigest()[:20]
    return out
