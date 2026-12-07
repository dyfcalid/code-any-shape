# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `ops/attr.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)

import numpy as np

from .. import types as t










def _transform_points(points_N3: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points_homogeneous = np.empty((points_N3.shape[0], 4), dtype=points_N3.dtype)
    points_homogeneous[:, :3] = points_N3
    points_homogeneous[:, 3] = 1
    points = points_homogeneous @ matrix.T
    return points[:, :3]


def local_to_world(obj: t.Object, points_N3: np.ndarray) -> np.ndarray:
    mat = np.array(obj.item().matrix_world)
    return _transform_points(points_N3, mat)




def vertex_positions(obj: t.MeshObject, global_coords: bool = False) -> np.ndarray:
    """
    Read vertex positions from a Blender object.

    Args:
        obj: Blender mesh object
        global_coords: If True, return global coordinates, otherwise return local coordinates
    """

    pos = np.zeros(len(obj.item().data.vertices) * 3)
    obj.item().data.vertices.foreach_get("co", pos)
    pos = pos.reshape(-1, 3)
    if global_coords:
        pos = local_to_world(obj, pos)
    return pos




def edge_indices(obj: t.MeshObject) -> np.ndarray:
    arr = np.zeros(len(obj.item().data.edges) * 2, dtype=int)
    obj.item().data.edges.foreach_get("vertices", arr)
    return arr.reshape(-1, 2)


def polygon_centers(obj: t.MeshObject) -> np.ndarray:
    arr = np.zeros(len(obj.item().data.polygons) * 3)
    obj.item().data.polygons.foreach_get("center", arr)
    return arr.reshape(-1, 3)


def polygon_normals(obj: t.MeshObject) -> np.ndarray:
    arr = np.zeros(len(obj.item().data.polygons) * 3)
    obj.item().data.polygons.foreach_get("normal", arr)
    return arr.reshape(-1, 3)




































__all__ = [
    'local_to_world',
    'vertex_positions',
    'edge_indices',
    'polygon_centers',
    'polygon_normals',
]
