# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/math.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
"""
Math and Vector Math Node bindings for Blender.

Also hosts general-purpose value/vector utilities (mix, map_range,
combine/separate xyz, curves, constant) that work
across shader and geometry trees - they live here rather than in shader.py
or func.py to avoid implying they are specific to those contexts.
"""

from typing import Literal, NamedTuple, TypeVar

import numpy as np

from .. import types as pt
from ..nodes import types as nt
from ..nodes.util.bindings_util import ContextualNode, RuntimeResolveDataType
from ..nodes.util.bpy_node_info import NodeDataType


def clamp(
    value: nt.SocketOrVal[float],
    min: nt.SocketOrVal[float] = 0.0,
    max: nt.SocketOrVal[float] = 1.0,
    clamp_type: Literal["MINMAX", "RANGE"] = "MINMAX",
) -> nt.ProcNode[float]:
    """
    Uses a Clamp Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/clamp.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeClamp",
        inputs={"Value": value, "Min": min, "Max": max},
        attrs={"clamp_type": clamp_type},
    )


# Math Nodes


def _math(
    *operands: nt.SocketOrVal[float],
    operation: str = "ADD",
) -> nt.ProcNode[float]:
    """
    Uses a Math Shader Node.

    Procfunc does NOT support the inline clamp option - use pf.nodes.math.clamp() on the output instead.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/math.html
    """

    # only mention the sockets this operation uses; an explicit None operand
    # still propagates and is rejected by the strict-None policy
    inputs = {("Value", i): v for i, v in enumerate(operands)}
    return nt.ProcNode.from_nodetype(
        node_type=ContextualNode.MATH.value,
        inputs=inputs,
        attrs={
            "operation": operation,
            "use_clamp": False,  # not supported by procfunc
        },
    )


# Basic Math Operations
def add(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='ADD'."""
    return _math(a, b, operation="ADD")


def subtract(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='SUBTRACT'."""
    return _math(a, b, operation="SUBTRACT")


def multiply(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='MULTIPLY'."""
    return _math(a, b, operation="MULTIPLY")


def multiply_add(
    a: nt.SocketOrVal[float],
    b: nt.SocketOrVal[float],
    addend: nt.SocketOrVal[float],
) -> nt.ProcNode[float]:
    """Uses a Math node with operation='MULTIPLY_ADD'."""
    return _math(a, b, addend, operation="MULTIPLY_ADD")


def divide(
    numerator: nt.SocketOrVal[float], denominator: nt.SocketOrVal[float]
) -> nt.ProcNode[float]:
    """Uses a Math node with operation='DIVIDE'."""
    return _math(numerator, denominator, operation="DIVIDE")


def power(
    base: nt.SocketOrVal[float], exponent: nt.SocketOrVal[float]
) -> nt.ProcNode[float]:
    """Uses a Math node with operation='POWER'."""
    return _math(base, exponent, operation="POWER")








def absolute(value: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='ABSOLUTE'."""
    return _math(value, operation="ABSOLUTE")


def exponent(value: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='EXPONENT'."""
    return _math(value, operation="EXPONENT")


# Comparison Operations
def minimum(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='MINIMUM'."""
    return _math(a, b, operation="MINIMUM")


def maximum(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='MAXIMUM'."""
    return _math(a, b, operation="MAXIMUM")


def less_than(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='LESS_THAN'."""
    return _math(a, b, operation="LESS_THAN")


def greater_than(
    a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]
) -> nt.ProcNode[float]:
    """Uses a Math node with operation='GREATER_THAN'."""
    return _math(a, b, operation="GREATER_THAN")


def sign(value: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='SIGN'."""
    return _math(value, operation="SIGN")


def compare(
    a: nt.SocketOrVal[float],
    b: nt.SocketOrVal[float],
    epsilon: nt.SocketOrVal[float] = 0.001,
) -> nt.ProcNode[float]:
    """Uses a Math node with operation='COMPARE'."""
    return _math(a, b, epsilon, operation="COMPARE")






def round(value: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='ROUND'."""
    return _math(value, operation="ROUND")










def modulo(a: nt.SocketOrVal[float], b: nt.SocketOrVal[float]) -> nt.ProcNode[float]:
    """Uses a Math node with operation='MODULO'."""
    return _math(a, b, operation="MODULO")










# Trigonometric Operations




















# Conversion Operations




# Vector Math Operations
def vector_add(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='ADD'."""

    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "ADD"},
    )


def vector_subtract(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='SUBTRACT'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "SUBTRACT"},
    )


def vector_multiply(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='MULTIPLY'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "MULTIPLY"},
    )




def vector_divide(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='DIVIDE'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "DIVIDE"},
    )


def vector_cross_product(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='CROSS_PRODUCT'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "CROSS_PRODUCT"},
    )










def vector_dot_product(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[float]:
    """Uses a VectorMath Shader Node with operation='DOT_PRODUCT'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "DOT_PRODUCT"},
    )


def vector_distance(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[float]:
    """Uses a VectorMath Shader Node with operation='DISTANCE'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "DISTANCE"},
    )




def vector_scale(
    vector: nt.SocketOrVal[pt.Vector], scale: nt.SocketOrVal[float]
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='SCALE'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): vector, ("Scale", 0): scale},
        attrs={"operation": "SCALE"},
    )


def vector_normalize(
    vector: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='NORMALIZE'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): vector},
        attrs={"operation": "NORMALIZE"},
    )










def vector_modulo(
    a: nt.SocketOrVal[pt.Vector],
    b: nt.SocketOrVal[pt.Vector],
) -> nt.ProcNode[pt.Vector]:
    """Uses a VectorMath Shader Node with operation='MODULO'."""
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorMath",
        inputs={("Vector", 0): a, ("Vector", 1): b},
        attrs={"operation": "MODULO"},
    )
















def vector_rotate_axis_angle(
    vector: nt.SocketOrVal[pt.Vector],
    center: nt.SocketOrVal[pt.Vector] = (0, 0, 0),
    axis: nt.SocketOrVal[pt.Vector] = (0, 0, 1),
    angle: nt.SocketOrVal[float] = 0.0,
    invert: bool = False,
) -> nt.ProcNode[pt.Vector]:
    """
    Uses a VectorRotate Shader Node with rotation_type='AXIS_ANGLE'.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/vector/vector_rotate.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeVectorRotate",
        inputs={"Vector": vector, "Center": center, "Axis": axis, "Angle": angle},
        attrs={"invert": invert, "rotation_type": "AXIS_ANGLE"},
    )




# NOTE: mode XYZ have been dropped. transpiler specialcases will map these back to vector_rotate_euler calls.




# ---- Constants / inputs ----------------------------------------------------

TConstant = TypeVar("TConstant", int, float, bool, str, pt.Vector, pt.Euler, pt.Color)

_CONSTANT_CONTEXTUAL_BY_TYPE = [
    # bool before int: bool is a subclass of int
    (bool, ContextualNode.BOOLEAN),
    (int, ContextualNode.INT),
    (float, ContextualNode.VALUE),
    (pt.Euler, ContextualNode.ROTATION),
    (pt.Vector, ContextualNode.VECTOR),
    (tuple, ContextualNode.VECTOR),
    (pt.Color, ContextualNode.RGB),
    (str, ContextualNode.STRING),
]


def constant(
    value: TConstant,
) -> nt.ProcNode[TConstant]:
    """
    Replaces all nodes which just store a constant
    e.g. ShaderNodeValue, ShaderNodeRGB, FunctionNodeInput*, etc

    Dispatches on python type to a contextual node, resolved per tree type at
    execution time (e.g. vector -> FunctionNodeInputVector in geometry trees,
    a CombineXYZ with component socket defaults elsewhere).
    """
    for py_type, contextual in _CONSTANT_CONTEXTUAL_BY_TYPE:
        if isinstance(value, py_type):
            return nt.ProcNode.from_nodetype(
                node_type=contextual.value, inputs={}, attrs={"value": value}
            )
    raise ValueError(f"Unsupported constant type: {type(value)}")


# ---- Mix -------------------------------------------------------------------

TMix = TypeVar(
    "TMix",
    nt.SocketOrVal[float],
    nt.SocketOrVal[pt.Vector],
    nt.SocketOrVal[pt.Color],
)




# ---- Curves ----------------------------------------------------------------


def float_curve(
    factor: nt.SocketOrVal[float],
    value: nt.SocketOrVal[float],
    curve: np.ndarray | None = None,
    handle_type: str = "AUTO",
    use_clip: bool = True,
) -> nt.ProcNode[float]:
    """
    Uses a FloatCurve Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/float_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeFloatCurve",
        inputs={"Factor": factor, "Value": value},
        attrs={"mapping": curve, "handle_type": handle_type, "use_clip": use_clip},
    )




# ---- Combine / Separate ------------------------------------


def combine_xyz(
    x: nt.SocketOrVal[float] = 0.0,
    y: nt.SocketOrVal[float] = 0.0,
    z: nt.SocketOrVal[float] = 0.0,
) -> nt.ProcNode[pt.Vector]:
    """
    Uses a CombineXYZ Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/combine_xyz.html
    """
    return nt.ProcNode.from_nodetype(
        node_type=ContextualNode.COMBINE_XYZ.value,
        inputs={"X": x, "Y": y, "Z": z},
        attrs={},
    )


class SeparateXyzResult(NamedTuple):
    x: nt.ProcNode[float]
    y: nt.ProcNode[float]
    z: nt.ProcNode[float]


def separate_xyz(vector: nt.SocketOrVal[pt.Vector]) -> SeparateXyzResult:
    """
    Uses a SeparateXYZ Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/separate_xyz.html
    """
    node = nt.ProcNode.from_nodetype(
        node_type="ShaderNodeSeparateXYZ",
        inputs={"Vector": vector},
        attrs={},
    )
    return SeparateXyzResult(
        node._output_socket("x"), node._output_socket("y"), node._output_socket("z")
    )


# ---- MapRange --------------------------------------------------------------


TInterpolationType = Literal["LINEAR", "STEPPED_LINEAR", "SMOOTHSTEP", "SMOOTHERSTEP"]


def map_range(
    value: nt.SocketOrVal[float],
    from_max: nt.SocketOrVal[float] = 1.0,
    from_min: nt.SocketOrVal[float] = 0.0,
    to_max: nt.SocketOrVal[float] = 1.0,
    to_min: nt.SocketOrVal[float] = 0.0,
    clamp: bool = True,
    interpolation_type: TInterpolationType = "LINEAR",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode:
    """
    Uses a MapRange Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/converter/map_range.html
    """

    if data_type is None:
        data_type = RuntimeResolveDataType(
            [NodeDataType.FLOAT, NodeDataType.FLOAT_VECTOR],
            ["From Max", "From Min", "To Max", "To Min", "Value"],
        )

    # interpolation_type / data_type only exist on ShaderNodeMapRange. The
    # wrapper omits interpolation_type at default so a compositor call with
    # all defaults doesn't trip _set_node_attribute. RuntimeResolveDataType
    # is dropped at construct time when the target lacks the attr; an
    # explicit NodeDataType in compositor context will reach setattr and
    # raise naturally.
    attrs: dict[str, object] = {"clamp": clamp, "data_type": data_type}
    if interpolation_type != "LINEAR":
        attrs["interpolation_type"] = interpolation_type

    return nt.ProcNode.from_nodetype(
        node_type=ContextualNode.MAP_RANGE.value,
        inputs={
            "From Max": from_max,
            "From Min": from_min,
            "To Max": to_max,
            "To Min": to_min,
            "Value": value,
        },
        attrs=attrs,
    )
