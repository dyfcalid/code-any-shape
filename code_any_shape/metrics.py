"""Geometry metrics of the paper: Chamfer distance, F-score and voxel IoU.

Both meshes are normalized the same way first, with no alignment: centred on the midpoint of their bounding box and
scaled so that the longest side is 1.  The Chamfer distance is the mean of the two directional mean distances, each
from 8,192 surface samples of one mesh to 32 x 8,192 samples of the other (close to the point-to-surface distance).
The F-score at tau = 0.02 comes from the same distances.  The voxel IoU compares solid occupancies on a shared 64^3
grid.  A prediction succeeds when its Chamfer distance is below 0.02.
"""
from __future__ import annotations

import io
import os

import numpy as np

N_SAMPLES = 8192
DENSE_FACTOR = 32
TAU = 0.02
SUCCESS = 0.02
IOU_RES = 64
MAX_MESH_MB = 1024     # a larger prediction is a miss
MAX_IOU_MB = 60        # no IoU when either mesh file is larger
SOURCES = (str, os.PathLike, bytes, bytearray)     # a mesh file, or the bytes of a GLB


def _nbytes(src) -> int:
    return len(src) if isinstance(src, (bytes, bytearray)) else os.path.getsize(src)


def load_normalized(src):
    """A mesh file (or the bytes of a GLB) -> one trimesh, centred and scaled to a unit longest side."""
    import trimesh

    raw = isinstance(src, (bytes, bytearray))
    mesh = trimesh.load(io.BytesIO(src), file_type="glb", force="mesh") if raw else trimesh.load(src, force="mesh")
    if mesh.is_empty or len(mesh.faces) == 0:
        raise ValueError("empty mesh" + ("" if raw else f": {src}"))
    mesh = mesh.copy()
    lo, hi = mesh.bounds
    scale = float(max(hi - lo))
    if not scale > 1e-9:
        scale = 1.0
    mesh.apply_translation([-(float(a) + float(b)) / 2.0 for a, b in zip(lo, hi)])
    mesh.apply_scale(1.0 / scale)
    return mesh


def chamfer_stats(pred, ref, n_samples: int = N_SAMPLES, seed: int = 0, tau: float = TAU) -> dict:
    """Chamfer distance and F-score at `tau` between two meshes (files, GLB bytes or normalized meshes)."""
    import trimesh
    from scipy.spatial import cKDTree

    pred = load_normalized(pred) if isinstance(pred, SOURCES) else pred
    ref = load_normalized(ref) if isinstance(ref, SOURCES) else ref
    rng = np.random.default_rng(seed)
    s = [int(rng.integers(2 ** 31)) for _ in range(4)]

    def sample(mesh, n, k):
        return np.asarray(trimesh.sample.sample_surface(mesh, n, seed=s[k])[0])

    d_pr, _ = cKDTree(sample(ref, n_samples * DENSE_FACTOR, 3)).query(sample(pred, n_samples, 0), k=1)
    d_rp, _ = cKDTree(sample(pred, n_samples * DENSE_FACTOR, 2)).query(sample(ref, n_samples, 1), k=1)
    p, r = float((d_pr < tau).mean()), float((d_rp < tau).mean())
    return {"chamfer": float(d_pr.mean() + d_rp.mean()) / 2.0,
            "precision": p, "recall": r, "fscore": 2 * p * r / (p + r) if p + r > 0 else 0.0,
            "mean_pred_to_ref": float(d_pr.mean()), "mean_ref_to_pred": float(d_rp.mean())}


def _occupancy(mesh, res: int) -> np.ndarray:
    """Solid occupancy of a normalized mesh at the cell centres of the shared [-0.5, 0.5]^3 grid."""
    voxels = mesh.voxelized(1.0 / res).fill()
    lin = (np.arange(res) + 0.5) / res - 0.5
    centers = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.asarray(voxels.is_filled(centers)).reshape(res, res, res)


def voxel_iou(pred, ref, res: int = IOU_RES) -> float:
    a = _occupancy(load_normalized(pred), res)
    b = _occupancy(load_normalized(ref), res)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def score(pred, ref) -> dict:
    """A predicted mesh against the reference (files or GLB bytes): ``{"chamfer", "fscore", "iou", "success"}``.

    The Chamfer distance is rounded to 6 decimals before the success test; the IoU is None for files over 60 MB."""
    if _nbytes(pred) > MAX_MESH_MB * 1e6:
        raise ValueError(f"mesh too large: {_nbytes(pred) / 1e6:.0f} MB")
    st = chamfer_stats(pred, ref)
    chamfer = round(st["chamfer"], 6)
    iou = None
    if max(_nbytes(pred), _nbytes(ref)) <= MAX_IOU_MB * 1e6:
        try:
            iou = round(voxel_iou(pred, ref), 6)
        except Exception:  # noqa: BLE001  (an IoU that cannot be computed counts as 0)
            iou = None
    return {"chamfer": chamfer, "fscore": round(st["fscore"], 5), "iou": iou, "success": chamfer < SUCCESS}
