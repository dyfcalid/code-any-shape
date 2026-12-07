# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `ops/mesh.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
from typing import Literal

import bpy

from .. import types as t
from ..ops._util import execute_object_op

TProportionalEditFalloff = Literal[
    "SMOOTH",
    "SPHERE",
    "ROOT",
    "INVERSE_SQUARE",
    "SHARP",
    "LINEAR",
    "CONSTANT",
    "RANDOM",
]


def transform_apply(
    mutates_obj: t.MeshObject,
    location: bool = True,
    rotation: bool = True,
    scale: bool = True,
):
    execute_object_op(
        bpy.ops.object.transform_apply,
        objs=mutates_obj,
        location=location,
        rotation=rotation,
        scale=scale,
    )












# Conversion functions moved to ops.object.py
























































































