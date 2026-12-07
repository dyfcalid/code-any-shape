# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/__init__.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
# geofunc core: no pandas, no tracer registration, no compositor; NODES_MANIFEST is not loaded
from . import color, func, geo, math, shader, texture
from .util.bpy_node_info import NodeDataType, NodeGroupType, SocketType

# ruff: noqa: E402

from .execute.execute import (
    as_nodegroup,
    to_aliases,
    to_curve_object,
    to_environment,
    to_light,
    to_mesh_object,
    to_mesh_object_with_attributes,
    to_objects_multi,
)
from .execute.util import NODE_OPERATOR_TABLE
from .types import (
    ProcNode,
    Shader,
    SocketOrVal,
)
from .util.node_function import function_to_compute_graph, node_function


__all__ = [
    'color',
    'func',
    'geo',
    'math',
    'shader',
    'texture',
    'ProcNode',
    'Shader',
    'SocketOrVal',
    'NodeDataType',
    'NodeGroupType',
    'SocketType',
    'as_nodegroup',
    'to_aliases',
    'to_curve_object',
    'to_environment',
    'to_light',
    'to_mesh_object',
    'to_mesh_object_with_attributes',
    'to_objects_multi',
    'node_function',
    'function_to_compute_graph',
]
