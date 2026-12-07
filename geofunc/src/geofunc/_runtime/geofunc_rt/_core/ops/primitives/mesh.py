# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `ops/primitives/mesh.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)

import bpy
import numpy as np

from ... import types as t


def mesh_single_vertex() -> t.MeshObject:
    mesh = bpy.data.meshes.new(mesh_single_vertex.__name__)
    mesh.vertices.add(1)
    mesh.vertices[0].co = (0, 0, 0)
    obj = bpy.data.objects.new(mesh_single_vertex.__name__, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return t.MeshObject(obj)


"""
def point_cloud(
    points: list[Vector],
    edges: list[tuple[int, int]] | None = None,
) -> t.MeshObject:
    mesh = bpy.data.meshes.new(point_cloud.__name__)
    mesh.from_pydata(points, edges, [])
    obj = bpy.data.objects.new(point_cloud.__name__, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return t.MeshObject(obj)
"""


def mesh_from_numpy(
    vertices: np.ndarray | None = None,
    edges: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> t.MeshObject:
    if vertices is None:
        vertices = np.array([])
    if edges is None:
        edges = np.array([])
    if faces is None:
        faces = np.array([])

    mesh = bpy.data.meshes.new(mesh_from_numpy.__name__)
    mesh.from_pydata(vertices, edges, faces)
    obj = bpy.data.objects.new(mesh_from_numpy.__name__, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return t.MeshObject(obj)
























