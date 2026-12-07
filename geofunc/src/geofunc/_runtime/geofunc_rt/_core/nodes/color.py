# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/color.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
from typing import Literal


from .. import types as pt
from ..nodes import types as nt
from ..nodes.util.bindings_util import ContextualNode
from ..nodes.util.bpy_node_info import NodeDataType

TColorMixType = Literal[
    "MIX",
    "DARKEN",
    "MULTIPLY",
    "BURN",
    "LIGHTEN",
    "SCREEN",
    "DODGE",
    "ADD",
    "OVERLAY",
    "SOFT_LIGHT",
    "LINEAR_LIGHT",
    "DIFFERENCE",
    "EXCLUSION",
    "SUBTRACT",
    "DIVIDE",
    "HUE",
    "SATURATION",
    "COLOR",
    "VALUE",
]


def mix_rgb(
    factor: nt.SocketOrVal[float],
    a: nt.SocketOrVal[pt.Color],
    b: nt.SocketOrVal[pt.Color],
    blend_type: TColorMixType = "MIX",
    clamp_result: bool = False,
    clamp_factor: bool = True,
) -> nt.ProcNode[pt.Color]:
    """
    Uses a Mix Shader Node with data_type='RGBA'.

    NOTE: separated from float/vector mix() due to extra arguments

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/color/mix.html
    """
    return nt.ProcNode.from_nodetype(
        node_type=ContextualNode.MIX_RGB.value,
        inputs={"Factor": factor, "A": a, "B": b},
        attrs={
            "blend_type": blend_type,
            "clamp_result": clamp_result,
            "clamp_factor": clamp_factor,
            "data_type": NodeDataType.RGBA,
        },
    )






















# ---- ColorRamp -------------------------------------------------------------




TRampInterpolationType = Literal["EASE", "CARDINAL", "LINEAR", "B_SPLINE", "CONSTANT"]












