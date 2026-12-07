# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/shader.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from typing import Literal, NamedTuple

from .. import types as pt
from ..nodes import types as nt

TBlendType = Literal[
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
TRenderTarget = Literal["ALL", "EEVEE", "CYCLES"]

logger = logging.getLogger(__name__)








class AttributeResult(NamedTuple):
    color: nt.ProcNode[pt.Color]
    vector: nt.ProcNode[pt.Vector]
    fac: nt.ProcNode[float]
    alpha: nt.ProcNode[float]


def attribute(
    attribute_name: str = "",
    attribute_type: Literal[
        "GEOMETRY", "OBJECT", "INSTANCER", "VIEW_LAYER"
    ] = "GEOMETRY",
) -> AttributeResult:
    """
    Uses a Attribute Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/input/attribute.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="ShaderNodeAttribute",
        inputs={},
        attrs={"attribute_name": attribute_name, "attribute_type": attribute_type},
    )
    return AttributeResult(
        color=res._output_socket("color"),
        vector=res._output_socket("vector"),
        fac=res._output_socket("fac"),
        alpha=res._output_socket("alpha"),
    )
















TSubsurfaceMethod = Literal["BURLEY", "RANDOM_WALK", "RANDOM_WALK_SKIN"]


def principled_bsdf(
    base_color: nt.SocketOrVal[pt.Color] = (0.8, 0.8, 0.8, 1),
    metallic: nt.SocketOrVal[float] = 0.0,
    roughness: nt.SocketOrVal[float] = 0.5,
    ior: nt.SocketOrVal[float] = 1.5,
    alpha: nt.SocketOrVal[float] = 1.0,
    normal: nt.SocketOrVal[pt.Vector] | None = None,
    # subsurface scattering
    subsurface_method: TSubsurfaceMethod = "RANDOM_WALK",
    subsurface_weight: nt.SocketOrVal[float] = 0.0,
    subsurface_radius: nt.SocketOrVal[pt.Vector] = (1, 0.2, 0.1),
    subsurface_scale: nt.SocketOrVal[float] = 0.05,
    subsurface_ior: nt.SocketOrVal[float] | None = None,
    subsurface_anisotropy: nt.SocketOrVal[float] | None = None,
    # specular
    distribution: Literal["GGX", "MULTI_GGX"] = "MULTI_GGX",
    specular_ior_level: nt.SocketOrVal[float] = 0.5,
    specular_tint: nt.SocketOrVal[pt.Color] = (1, 1, 1, 1),
    anisotropic: nt.SocketOrVal[float] = 0.0,
    anisotropic_rotation: nt.SocketOrVal[float] = 0.0,
    tangent: nt.SocketOrVal[pt.Vector] | None = None,
    transmission_weight: nt.SocketOrVal[float] = 0.0,
    coat_weight: nt.SocketOrVal[float] = 0.0,
    coat_roughness: nt.SocketOrVal[float] = 0.03,
    coat_ior: nt.SocketOrVal[float] = 1.5,
    coat_tint: nt.SocketOrVal[pt.Color] = (1, 1, 1, 1),
    coat_normal: nt.SocketOrVal[pt.Vector] | None = None,
    sheen_weight: nt.SocketOrVal[float] = 0.0,
    sheen_roughness: nt.SocketOrVal[float] = 0.5,
    sheen_tint: nt.SocketOrVal[pt.Color] = (1, 1, 1, 1),
    emission_color: nt.SocketOrVal[pt.Color] = (1, 1, 1, 1),
    emission_strength: nt.SocketOrVal[float] = 0.0,
    thin_film_thickness: nt.SocketOrVal[float] = 0.0,
    thin_film_ior: nt.SocketOrVal[float] = 1.33,
) -> nt.ProcNode[nt.Shader]:
    """
    Uses a BsdfPrincipled Shader Node.

    Args:
        normal: Avoid using this input. We recommend using the shader's Displacement output instead, which supports bumpmapping OR real mesh render/export.
        subsurface_ior: Only supported if subsurface_method is RANDOM_WALK_SKIN.
        distribution: configurs specular shading

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/shader/principled.html
    """

    inputs = {
        "Base Color": base_color,
        "Metallic": metallic,
        "Roughness": roughness,
        "IOR": ior,
        "Alpha": alpha,
        "Subsurface Weight": subsurface_weight,
        "Subsurface Radius": subsurface_radius,
        "Subsurface Scale": subsurface_scale,
        "Specular IOR Level": specular_ior_level,
        "Specular Tint": specular_tint,
        "Anisotropic": anisotropic,
        "Anisotropic Rotation": anisotropic_rotation,
        "Transmission Weight": transmission_weight,
        "Coat Weight": coat_weight,
        "Coat Roughness": coat_roughness,
        "Coat IOR": coat_ior,
        "Coat Tint": coat_tint,
        "Sheen Weight": sheen_weight,
        "Sheen Roughness": sheen_roughness,
        "Sheen Tint": sheen_tint,
        "Emission Color": emission_color,
        "Emission Strength": emission_strength,
        "Thin Film Thickness": thin_film_thickness,
        "Thin Film IOR": thin_film_ior,
    }

    if normal is not None:
        inputs["Normal"] = normal
    if coat_normal is not None:
        inputs["Coat Normal"] = coat_normal
    if tangent is not None:
        inputs["Tangent"] = tangent
    if subsurface_ior is not None:
        assert subsurface_method == "RANDOM_WALK_SKIN"
        inputs["Subsurface IOR"] = subsurface_ior
    if subsurface_anisotropy is not None:
        assert subsurface_method in ["RANDOM_WALK", "RANDOM_WALK_SKIN"]
        inputs["Subsurface Anisotropy"] = subsurface_anisotropy

    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeBsdfPrincipled",
        inputs=inputs,
        attrs={"distribution": distribution, "subsurface_method": subsurface_method},
    )




















































class NormalResult(NamedTuple):
    normal: nt.ProcNode[pt.Vector]
    dot: nt.ProcNode[float]


def normal(normal: nt.SocketOrVal[pt.Vector] = (0, 0, 1)) -> NormalResult:
    """
    Uses a Normal Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/vector/normal.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="ShaderNodeNormal",
        inputs={"Normal": normal},
        attrs={},
    )
    return NormalResult(
        normal=res._output_socket("normal"),
        dot=res._output_socket("dot"),
    )








# NOTE: procfunc expects python code to `return LightResult()` instead
'''

def output_aov(
    color: t.SocketOrVal[pt.Color] = (0, 0, 0, 1),
    value: t.SocketOrVal[float] = 0.0,
    aov_name: str = "",
) -> t.ProcNode:
    """
    Uses a OutputAOV Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/output/aov.html
    """

    return t.ProcNode.from_nodetype(
        node_type="ShaderNodeOutputAOV",
        inputs={"Color": color, "Value": value},
        attrs={"aov_name": aov_name},
    )

def output_light(
    surface: t.ProcNode[t.Shader] = None,
    is_active_output: bool = True,
    target: TRenderTarget = "ALL",
) -> t.ProcNode:
    """
    Uses a OutputLight Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/output/light.html
    """

    return t.ProcNode.from_nodetype(
        node_type="ShaderNodeOutputLight",
        inputs={"Surface": surface},
        attrs={"is_active_output": is_active_output, "target": target},
    )

def output_line_style(
    color: t.SocketOrVal[pt.Color] = (1, 0, 1, 1),
    color_fac: t.SocketOrVal[float] = 1.0,
    alpha: t.SocketOrVal[float] = 1.0,
    alpha_fac: t.SocketOrVal[float] = 1.0,
    blend_type: TBlendType = "MIX",
    is_active_output: bool = True,
    target: TRenderTarget = "ALL",
    use_alpha: bool = False,
) -> t.ProcNode:
    """
    Uses a OutputLineStyle Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/output/aov.html
    """

    return t.ProcNode.from_nodetype(
        node_type="ShaderNodeOutputLineStyle",
        inputs={
            "Color": color,
            "Color Fac": color_fac,
            "Alpha": alpha,
            "Alpha Fac": alpha_fac,
        },
        attrs={
            "blend_type": blend_type,
            "is_active_output": is_active_output,
            "target": target,
            "use_alpha": use_alpha,
        },
    )

def output_material(
    surface: t.ProcNode[t.Shader] = None,
    volume: t.ProcNode[t.Shader] = None,
    displacement: t.SocketOrVal[pt.Vector] = (0, 0, 0),
    thickness: t.SocketOrVal[float] = 0.0,
    is_active_output: bool = True,
    target: TRenderTarget = "ALL",
) -> t.ProcNode:
    """
    Uses a OutputMaterial Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/output/material.html
    """

    return t.ProcNode.from_nodetype(
        node_type="ShaderNodeOutputMaterial",
        inputs={
            "Surface": surface,
            "Volume": volume,
            "Displacement": displacement,
            "Thickness": thickness,
        },
        attrs={"is_active_output": is_active_output, "target": target},
    )
'''

'''
def output_world(
    surface: t.ProcNode[t.Shader] = None,
    volume: t.ProcNode[t.Shader] = None,
    is_active_output: bool = True,
    target: TRenderTarget = "ALL",
) -> t.ProcNode:
    """
    Uses a OutputWorld Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/output/world.html
    """
    return t.ProcNode.from_nodetype(
        node_type="ShaderNodeOutputWorld",
        inputs={"Surface": surface, "Volume": volume},
        attrs={"is_active_output": is_active_output, "target": target},
    )
'''




















def tangent(
    axis: Literal["X", "Y", "Z"] = "Z",
    direction_type: Literal["RADIAL", "UV_MAP"] = "RADIAL",
    uv_map: str = "",
) -> nt.ProcNode[pt.Vector]:
    """
    Uses a Tangent Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/input/tangent.html
    """

    if uv_map != "" and direction_type != "UV_MAP":
        raise ValueError("uv_map is only available when direction_type is UV_MAP")

    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeTangent",
        inputs={},
        attrs={"axis": axis, "direction_type": direction_type, "uv_map": uv_map},
    )












def uv_map(from_instancer: bool = False, uv_map: str = "") -> nt.ProcNode[pt.Vector]:
    """
    Uses a UVMap Shader Node.

    See: https://docs.blender.org/manual/en/4.2/render/shader_nodes/input/uv_map.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="ShaderNodeUVMap",
        inputs={},
        attrs={"from_instancer": from_instancer, "uv_map": uv_map},
    )




















