# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `ops/object.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)

import bpy

from .. import types as t

from ._util import execute_object_op













    # mutates_obj_1.extend_dependencies(mutates_obj_2)
    # mutates_obj_2.invalidate()




def shade_smooth(
    mutates_obj: t.MeshObject,
    keep_sharp_edges: bool = True,
) -> None:
    """
    Render faces of object with smooth shading

    Based on bpy.ops.object.shade_smooth
    """
    execute_object_op(
        bpy.ops.object.shade_smooth,
        objs=mutates_obj,
        keep_sharp_edges=keep_sharp_edges,
        description=shade_smooth.__name__,
    )


# TODO: convert() for POINTCLOUD, CURVES, GREASEPENCIL ?




def mesh_to_curve(
    mesh: t.MeshObject,
) -> t.CurveObject:
    """
    Convert mesh to curve
    """
    execute_object_op(
        bpy.ops.object.convert,
        active=mesh,
        target="CURVE",
        keep_original=True,
        description=mesh_to_curve.__name__,
    )
    return t.CurveObject(bpy.context.active_object)


