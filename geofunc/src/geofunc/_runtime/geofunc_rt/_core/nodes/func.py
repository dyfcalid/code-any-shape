# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/func.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from typing import Literal, TypeVar

from .. import types as pt
from ..nodes import types as nt
from ..nodes.util.bindings_util import ContextualNode, RuntimeResolveDataType
from ..nodes.util.bpy_node_info import NodeDataType

logger = logging.getLogger(__name__)


def align_euler_to_vector(
    factor: nt.SocketOrVal[float],
    vector: nt.SocketOrVal[pt.Vector],
    rotation: nt.SocketOrVal[pt.Vector] = (0, 0, 0),
    axis: Literal["X", "Y", "Z"] = "X",
    pivot_axis: Literal["AUTO", "X", "Y", "Z"] = "AUTO",
) -> nt.ProcNode[pt.Vector]:
    """
    Uses a AlignEulerToVector Function Node.

    See: http://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/utilities/rotation/align_euler_to_vector.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="FunctionNodeAlignEulerToVector",
        inputs={"Rotation": rotation, "Factor": factor, "Vector": vector},
        attrs={"axis": axis, "pivot_axis": pivot_axis},
    )








def boolean_or(
    a: nt.SocketOrVal[bool],
    b: nt.SocketOrVal[bool],
) -> nt.ProcNode[bool]:
    """Uses a BooleanMath Function Node with operation='OR'."""
    return nt.ProcNode.from_nodetype(
        node_type="FunctionNodeBooleanMath",
        inputs={("Boolean", 0): a, ("Boolean", 1): b},
        attrs={"operation": "OR"},
    )


def boolean_and(
    a: nt.SocketOrVal[bool],
    b: nt.SocketOrVal[bool],
) -> nt.ProcNode[bool]:
    """Uses a BooleanMath Function Node with operation='AND'."""
    return nt.ProcNode.from_nodetype(
        node_type="FunctionNodeBooleanMath",
        inputs={("Boolean", 0): a, ("Boolean", 1): b},
        attrs={"operation": "AND"},
    )




def boolean_not(
    a: nt.SocketOrVal[bool],
) -> nt.ProcNode[bool]:
    """
    Uses a BooleanMath Function Node with operation='NOT'.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/utilities/math/boolean_math.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="FunctionNodeBooleanMath",
        inputs={("Boolean", 0): a},
        attrs={"operation": "NOT"},
    )






TCompare = TypeVar(
    "TCompare",
    nt.SocketOrVal[int],
    nt.SocketOrVal[pt.Color],
    nt.SocketOrVal[str],
    nt.SocketOrVal[float],
    nt.SocketOrVal[pt.Vector],
)

TCompareOperation = Literal[
    "LESS_THAN", "LESS_EQUAL", "GREATER_THAN", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL"
]

# RGBA-only Compare operations, valid only when data_type is RGBA
TCompareColorOperation = Literal["EQUAL", "NOT_EQUAL", "BRIGHTER", "DARKER"]

# matches Blender's FunctionNodeCompare Epsilon socket default
COMPARE_EPSILON_DEFAULT = 0.001


def _compare(
    a: TCompare,
    b: TCompare,
    epsilon: nt.SocketOrVal[float] = COMPARE_EPSILON_DEFAULT,
    operation: TCompareOperation | TCompareColorOperation = "EQUAL",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode[bool]:
    """
    Compares two values, context-dispatching to FunctionNodeCompare in geometry
    trees (full data_type support incl. INT) and Math nodes elsewhere. Outside
    geometry, LESS_THAN / GREATER_THAN map to a single Math node, while
    EQUAL / NOT_EQUAL / LESS_EQUAL / GREATER_EQUAL lower to a small Math
    composition (see construct_operator._lower_compare_outside_geometry). The `data_type` option and
    non-float operands remain geometry-only. `epsilon` defaults to Blender's own
    Compare node default (0.001) and only applies to EQUAL / NOT_EQUAL.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/utilities/math/compare.html
    """

    if data_type is None:
        # FLOAT_VECTOR before RGBA: ambiguous tuple operands resolve to the
        # element-wise vector compare (matching the convention in geo.py)
        data_type = RuntimeResolveDataType(
            [
                NodeDataType.INT,
                NodeDataType.FLOAT,
                NodeDataType.FLOAT_VECTOR,
                NodeDataType.RGBA,
                NodeDataType.STRING,
            ],
            ["A", "B"],
        )
    # tuple keys let inline operator dispatch (`<`, `>`) bind positional args.
    inputs: dict[tuple[str, int], nt.SocketOrVal] = {
        ("A", 0): a,
        ("B", 0): b,
        ("Epsilon", 0): epsilon,
    }
    return nt.ProcNode.from_nodetype(
        node_type=ContextualNode.COMPARE.value,
        inputs=inputs,
        attrs={
            "operation": operation,
            "data_type": data_type,
        },
    )


TCompareNumeric = TypeVar("TCompareNumeric", nt.SocketOrVal[int], nt.SocketOrVal[float])


def less_than(
    a: TCompareNumeric,
    b: TCompareNumeric,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='LESS_THAN'."""
    return _compare(a, b, operation="LESS_THAN")


def less_equal(
    a: TCompareNumeric,
    b: TCompareNumeric,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='LESS_EQUAL'."""
    return _compare(a, b, operation="LESS_EQUAL")


def greater_than(
    a: TCompareNumeric,
    b: TCompareNumeric,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='GREATER_THAN'."""
    return _compare(a, b, operation="GREATER_THAN")


def greater_equal(
    a: TCompareNumeric,
    b: TCompareNumeric,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='GREATER_EQUAL'."""
    return _compare(a, b, operation="GREATER_EQUAL")


TCompareEqual = TypeVar(
    "TCompareEqual",
    nt.SocketOrVal[int],
    nt.SocketOrVal[float],
)


def equal(
    a: TCompareEqual,
    b: TCompareEqual,
    epsilon: nt.SocketOrVal[float] = COMPARE_EPSILON_DEFAULT,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='EQUAL'."""
    return _compare(a, b, epsilon, operation="EQUAL")


def not_equal(
    a: TCompareEqual,
    b: TCompareEqual,
    epsilon: nt.SocketOrVal[float] = COMPARE_EPSILON_DEFAULT,
) -> nt.ProcNode[bool]:
    """Uses a Compare Function Node with operation='NOT_EQUAL'."""
    return _compare(a, b, epsilon, operation="NOT_EQUAL")


# FunctionNodeCompare's ELEMENT-mode VECTOR and RGBA variants gate the Epsilon
# socket on the operation (enabled only for EQUAL/NOT_EQUAL), so each operation
# is a separate binding that routes through _compare; the helper omits Epsilon
# unless it differs from the Blender default, keeping disabled sockets unwired.
























def float_to_int(
    float: nt.SocketOrVal[float],
    rounding_mode: Literal["ROUND", "FLOOR", "CEILING", "TRUNCATE"] = "ROUND",
) -> nt.ProcNode[int]:
    """
    Uses a FloatToInt Function Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/utilities/math/float_to_integer.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="FunctionNodeFloatToInt",
        inputs={"Float": float},
        attrs={"rounding_mode": rounding_mode},
    )


'''
def input_bool(boolean: bool = False) -> t.ProcNode[bool]:
    """
    Uses a InputBool Function Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/constant/boolean.html
    """

    return t.ProcNode.from_nodetype(
        node_type="FunctionNodeInputBool",
        inputs={},
        attrs={"boolean": boolean},
    )


def input_color(value: tuple = (0.5, 0.5, 0.5, 1.0)) -> t.ProcNode[pt.Color]:
    """
    Uses a InputColor Function Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/constant/color.html
    """

    return t.ProcNode.from_nodetype(
        node_type="FunctionNodeInputColor",
        inputs={},
        attrs={"value": value},
    )


def input_int(integer: int = 0) -> t.ProcNode[int]:
    """
    Uses a InputInt Function Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/constant/integer.html
    """

    return t.ProcNode.from_nodetype(
        node_type="FunctionNodeInputInt",
        inputs={},
        attrs={"integer": integer},
    )


def input_rotation(rotation_euler: tuple = (0.0, 0.0, 0.0)) -> t.ProcNode[pt.Vector]:
    """
    Uses a InputRotation Function Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/constant/rotation.html
    """

    return t.ProcNode.from_nodetype(
        node_type="FunctionNodeInputRotation",
        inputs={},
        attrs={"rotation_euler": rotation_euler},
    )
'''






















TRandomValue = TypeVar("TRandomValue", int, float, pt.Vector, pt.Color)












































TIndexSwitch = TypeVar(
    "TIndexSwitch",
    nt.SocketOrVal[bool],
    nt.SocketOrVal[int],
    nt.SocketOrVal[pt.Color],
    nt.SocketOrVal[str],
    nt.SocketOrVal[float],
    nt.SocketOrVal[nt.pt.Vector],
)




TSwitchArgType = TypeVar(
    "TAnyDataVal",
    int,
    float,
    bool,
    str,
    pt.Vector,
    pt.Color,
    pt.Matrix,
    pt.Quaternion,
    nt.Geometry,
)

_SWITCH_DATA_TYPES = [
    NodeDataType.BOOLEAN,
    NodeDataType.INT,
    NodeDataType.FLOAT,
    NodeDataType.FLOAT_VECTOR,
    NodeDataType.ROTATION,
    NodeDataType.FLOAT_MATRIX,
    NodeDataType.STRING,
    NodeDataType.RGBA,
    NodeDataType.OBJECT,
    NodeDataType.IMAGE,
    NodeDataType.GEOMETRY,
    NodeDataType.COLLECTION,
    NodeDataType.MATERIAL,
]


def switch(
    switch: nt.SocketOrVal[bool] = False,
    a: nt.SocketOrVal[TSwitchArgType] | None = None,
    b: nt.SocketOrVal[TSwitchArgType] | None = None,
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode[TSwitchArgType]:
    """
    Uses a Switch Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/utilities/switch.html
    """

    if data_type is None:
        data_type = RuntimeResolveDataType(
            _SWITCH_DATA_TYPES,
            ["False", "True"],
        )

    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSwitch",
        inputs={"Switch": switch, "False": a, "True": b},
        attrs={"input_type": data_type},
    )
