# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/geo.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from dataclasses import dataclass
from typing import Generic, Literal, NamedTuple, TypeVar

from .. import types as pt
from ..nodes import types as nt
from ..nodes.util.bindings_util import RuntimeResolveDataType
from ..nodes.util.bpy_node_info import NodeDataType
from ..util import pytree

logger = logging.getLogger(__name__)

TDomain = Literal["POINT", "EDGE", "FACE", "CORNER", "CURVE", "INSTANCE", "LAYER"]

TAttribute = TypeVar("TAttribute", int, float, bool)

# data_type values the generic attribute nodes (Store/Input Named Attribute,
# Sample Curve, ...) genuinely support, for runtime data-type resolution.
# FLOAT_VECTOR precedes RGBA so an ambiguous tuple resolves to a vector, not a color.
_ATTRIBUTE_NODE_DATA_TYPES = [
    NodeDataType.BOOLEAN,
    NodeDataType.INT,
    NodeDataType.FLOAT,
    NodeDataType.FLOAT_VECTOR,
    NodeDataType.RGBA,
    NodeDataType.FLOAT_VECTOR_2D,
    NodeDataType.ROTATION,
    NodeDataType.FLOAT_MATRIX,
    NodeDataType.STRING,
]

# data_type values the geometry sample/transfer nodes (Sample Index/Nearest
# Surface/UV Surface, Field at Index, Evaluate on Domain, Raycast) genuinely
# support. Unlike the named-attribute nodes these omit FLOAT2 and STRING.
# FLOAT_VECTOR precedes RGBA so an ambiguous tuple resolves to a vector.
_SAMPLE_NODE_DATA_TYPES = [
    NodeDataType.BOOLEAN,
    NodeDataType.INT,
    NodeDataType.FLOAT,
    NodeDataType.FLOAT_VECTOR,
    NodeDataType.RGBA,
    NodeDataType.ROTATION,
    NodeDataType.FLOAT_MATRIX,
]

TMeshOrCurve = TypeVar(
    "TMeshOrCurve",
    pt.MeshObject,
    pt.CurveObject,
)
TAnyGeometry = TypeVar(
    "TAnyGeometry",
    pt.MeshObject,
    pt.CurveObject,
    pt.VolumeObject,
    nt.Instances,
)










class AttributeStatisticResult(NamedTuple, Generic[TAttribute]):
    max: nt.ProcNode[TAttribute]
    mean: nt.ProcNode[TAttribute]
    median: nt.ProcNode[TAttribute]
    min: nt.ProcNode[TAttribute]
    range: nt.ProcNode[TAttribute]
    standard_deviation: nt.ProcNode[TAttribute]
    sum: nt.ProcNode[TAttribute]
    variance: nt.ProcNode[TAttribute]


def attribute_statistic(
    geometry: nt.ProcNode[nt.Geometry] | None,
    attribute: nt.ProcNode[TAttribute] | None = None,
    selection: nt.SocketOrVal[bool] = True,
    domain: TDomain = "POINT",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> AttributeStatisticResult[TAttribute]:
    """
    Uses a AttributeStatistic Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/attribute/attribute_statistic.html
    """

    if data_type is None:
        data_type = RuntimeResolveDataType(
            [
                NodeDataType.INT,
                NodeDataType.FLOAT,
                NodeDataType.FLOAT_VECTOR,
                NodeDataType.RGBA,
            ],
            ["Attribute"],
        )

    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeAttributeStatistic",
        inputs={"Attribute": attribute, "Geometry": geometry, "Selection": selection},
        attrs={"domain": domain, "data_type": data_type},
    )
    return AttributeStatisticResult(
        max=res._output_socket("max"),
        mean=res._output_socket("mean"),
        median=res._output_socket("median"),
        min=res._output_socket("min"),
        range=res._output_socket("range"),
        standard_deviation=res._output_socket("standard_deviation"),
        sum=res._output_socket("sum"),
        variance=res._output_socket("variance"),
    )




class BoundBoxResult(NamedTuple):
    bounding_box: nt.ProcNode[pt.MeshObject]
    min: nt.ProcNode[pt.Vector]
    max: nt.ProcNode[pt.Vector]


def bound_box(geometry: nt.ProcNode[nt.Geometry] | None) -> BoundBoxResult:
    """
    Uses a BoundBox Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/operations/bounding_box.html
    """
    node = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeBoundBox",
        inputs={"Geometry": geometry},
        attrs={},
    )
    return BoundBoxResult(
        node._output_socket("bounding_box"),
        node._output_socket("min"),
        node._output_socket("max"),
    )


@dataclass
class CaptureAttributeResult(Generic[TAnyGeometry]):
    geometry: nt.ProcNode[TAnyGeometry]
    attributes: dict[str, nt.ProcNode]

    def __getattr__(self, name: str) -> nt.ProcNode:
        if name in self.attributes:
            return self.attributes[name]
        else:
            return object.__getattribute__(self, name)


# CaptureAttribute has one fixed output (geometry) plus a dynamic set of captured
# attribute outputs keyed by user-chosen names, so it can't be a NamedTuple like
# the other multi-output bindings. Register it as a pytree container instead so
# the computegraph builder flattens it into its geometry + attribute sockets.
def _capture_result_flatten(
    obj: CaptureAttributeResult,
) -> tuple[list[nt.ProcNode], list[str]]:
    return [obj.geometry, *obj.attributes.values()], list(obj.attributes.keys())


def _capture_result_unflatten(
    children: list[nt.ProcNode], spec: pytree.PyTreeDef
) -> CaptureAttributeResult:
    geometry, *attrs = children
    return CaptureAttributeResult(
        geometry=geometry, attributes=dict(zip(spec.aux, attrs))
    )


def _capture_result_names(obj: CaptureAttributeResult) -> list[str]:
    return ["geometry", *obj.attributes.keys()]


pytree.register_pytree_container(
    CaptureAttributeResult,
    flatten_func=_capture_result_flatten,
    unflatten_func=_capture_result_unflatten,
    names_func=_capture_result_names,
)


def capture_attribute(
    geometry: nt.ProcNode[TAnyGeometry] | None,
    # active_index: int = 0, # TODO unsure how active_* function
    # active_item: pt.NodeItem | None = None,
    domain: TDomain = "POINT",
    **attributes: nt.SocketOrVal[TAttribute],
) -> CaptureAttributeResult[TAnyGeometry]:
    """
    Uses a CaptureAttribute Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/attribute/capture_attribute.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCaptureAttribute",
        inputs={"Geometry": geometry, **attributes},
        attrs={
            "domain": domain,
        },
    )
    return CaptureAttributeResult(
        geometry=res._output_socket("geometry"),
        attributes={k: res._output_socket(k) for k in attributes.keys()},
    )






















def curve_length(curve: nt.ProcNode[pt.CurveObject] | None) -> nt.ProcNode[float]:
    """
    Uses a CurveLength Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/read/curve_length.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurveLength",
        inputs={"Curve": curve},
        attrs={},
    )






def curve_bezier_segment(
    start: nt.SocketOrVal[nt.pt.Vector],
    start_handle: nt.SocketOrVal[nt.pt.Vector],
    end_handle: nt.SocketOrVal[nt.pt.Vector],
    end: nt.SocketOrVal[nt.pt.Vector],
    resolution: nt.SocketOrVal[int] = 16,
    mode: Literal["POSITION", "OFFSET"] = "POSITION",
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurvePrimitiveBezierSegment Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/bezier_segment.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurvePrimitiveBezierSegment",
        inputs={
            "Resolution": resolution,
            "Start": start,
            "Start Handle": start_handle,
            "End Handle": end_handle,
            "End": end,
        },
        attrs={"mode": mode},
    )


def curve_circle(
    resolution: nt.SocketOrVal[int] = 32,
    radius: nt.SocketOrVal[float] = 1.0,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurvePrimitiveCircle Geometry Node in RADIUS mode (the circle is
    defined by a radius and produces a single curve output).

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/curve_circle.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurvePrimitiveCircle",
        inputs={"Resolution": resolution, "Radius": radius},
        attrs={"mode": "RADIUS"},
    )






def curve_line(
    start: nt.SocketOrVal[nt.pt.Vector],
    end: nt.SocketOrVal[nt.pt.Vector],
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurvePrimitiveLine Geometry Node in POINTS mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/curve_line.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurvePrimitiveLine",
        inputs={"Start": start, "End": end},
        attrs={"mode": "POINTS"},
    )


def curve_line_from_direction(
    start: nt.SocketOrVal[nt.pt.Vector],
    direction: nt.SocketOrVal[nt.pt.Vector],
    length: nt.SocketOrVal[float] = 1.0,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurvePrimitiveLine Geometry Node in DIRECTION mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/curve_line.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurvePrimitiveLine",
        inputs={"Start": start, "Direction": direction, "Length": length},
        attrs={"mode": "DIRECTION"},
    )


def curve_quadrilateral(
    width: nt.SocketOrVal[float] = 2.0,
    height: nt.SocketOrVal[float] = 2.0,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurvePrimitiveQuadrilateral Geometry Node in RECTANGLE mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/quadrilateral.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurvePrimitiveQuadrilateral",
        inputs={"Width": width, "Height": height},
        attrs={"mode": "RECTANGLE"},
    )










def curve_bezier(
    start: nt.SocketOrVal[nt.pt.Vector],
    middle: nt.SocketOrVal[nt.pt.Vector],
    end: nt.SocketOrVal[nt.pt.Vector],
    resolution: nt.SocketOrVal[int] = 16,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurveQuadraticBezier Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/primitives/quadratic_bezier.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurveQuadraticBezier",
        inputs={"Resolution": resolution, "Start": start, "Middle": middle, "End": end},
        attrs={},
    )


def curve_set_handles(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    handle_type: Literal["FREE", "AUTO", "VECTOR", "ALIGN"] = "AUTO",
    mode: set[str] = frozenset({"LEFT", "RIGHT"}),
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurveSetHandles Geometry Node.

    `mode` is a flag set whose members are any of "LEFT", "RIGHT" (which curve
    handles to affect); defaults to both, matching Blender's default.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/write/set_handle_type.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurveSetHandles",
        inputs={"Curve": curve, "Selection": selection},
        attrs={"handle_type": handle_type, "mode": mode},
    )




def curve_spline_type(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    spline_type: Literal["CATMULL_ROM", "POLY", "BEZIER", "NURBS"] = "POLY",
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a CurveSplineType Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/write/set_spline_type.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurveSplineType",
        inputs={"Curve": curve, "Selection": selection},
        attrs={"spline_type": spline_type},
    )






def curve_to_mesh(
    curve: nt.ProcNode[pt.CurveObject] | None,
    profile_curve: nt.ProcNode[pt.CurveObject] | None = None,
    fill_caps: nt.SocketOrVal[bool] = False,
) -> nt.ProcNode[pt.MeshObject]:
    """
    Uses a CurveToMesh Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/operations/curve_to_mesh.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeCurveToMesh",
        inputs={"Curve": curve, "Profile Curve": profile_curve, "Fill Caps": fill_caps},
        attrs={},
    )














TDeleteGeometry = TypeVar(
    "TDeleteGeometry",
    nt.ProcNode[pt.MeshObject],
    nt.ProcNode[pt.CurveObject],
)


def delete_geometry(
    geometry: nt.ProcNode[TDeleteGeometry] | None,
    selection: nt.SocketOrVal[bool] = True,
    domain: Literal["POINT", "EDGE", "FACE", "CURVE", "INSTANCE", "LAYER"] = "POINT",
    mode: Literal["ALL", "EDGE_FACE", "ONLY_FACE"] = "ALL",
) -> nt.ProcNode[TDeleteGeometry]:
    """
    Uses a DeleteGeometry Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/operations/delete_geometry.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeDeleteGeometry",
        inputs={"Geometry": geometry, "Selection": selection},
        attrs={"domain": domain, "mode": mode},
    )
































class ExtrudeMeshResult(NamedTuple):
    mesh: nt.ProcNode[pt.MeshObject]
    top: nt.ProcNode[bool]
    side: nt.ProcNode[bool]


def extrude_mesh(
    mesh: nt.ProcNode[pt.MeshObject] | None,
    offset: nt.SocketOrVal[nt.pt.Vector] | None = None,
    selection: nt.SocketOrVal[bool] = True,
    offset_scale: nt.SocketOrVal[float] = 1.0,
    individual: nt.SocketOrVal[bool] = True,
    mode: Literal["VERTICES", "EDGES", "FACES"] = "FACES",
) -> ExtrudeMeshResult:
    # The node's Individual socket only exists in FACES mode; in other modes a
    # passed value would be silently ignored, so reject it loudly.
    if mode != "FACES" and individual is not True:
        raise ValueError(
            f"individual is only meaningful with mode='FACES', got {mode=}"
        )
    inputs = {
        "Mesh": mesh,
        "Selection": selection,
        "Offset Scale": offset_scale,
    }
    # A disconnected Offset extrudes along the normal (implicit field), so we
    # omit the input entirely when None rather than passing None to a value socket.
    if offset is not None:
        inputs["Offset"] = offset
    if mode == "FACES":
        inputs["Individual"] = individual
    node = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeExtrudeMesh",
        inputs=inputs,
        attrs={"mode": mode},
    )
    return ExtrudeMeshResult(
        node._output_socket("mesh"),
        node._output_socket("top"),
        node._output_socket("side"),
    )








TFieldOnDomain = TypeVar(
    "TFieldOnDomain", nt.SocketOrVal[bool], nt.SocketOrVal[int], nt.SocketOrVal[float]
)








def fillet_curve_poly(
    curve: nt.ProcNode[pt.CurveObject] | None,
    radius: nt.SocketOrVal[float] = 0.25,
    count: nt.SocketOrVal[int] = 1,
    limit_radius: nt.SocketOrVal[bool] = False,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a FilletCurve Geometry Node in POLY mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/operations/fillet_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeFilletCurve",
        inputs={
            "Curve": curve,
            "Radius": radius,
            "Limit Radius": limit_radius,
            "Count": count,
        },
        attrs={"mode": "POLY"},
    )


def flip_faces(
    mesh: nt.ProcNode[pt.MeshObject] | None, selection: nt.SocketOrVal[bool] = True
) -> nt.ProcNode[pt.MeshObject]:
    """
    Uses a FlipFaces Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/operations/flip_faces.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeFlipFaces",
        inputs={"Mesh": mesh, "Selection": selection},
        attrs={},
    )










'''
def group(node_tree=None) -> t.ProcNode:
    """
    Uses a Group Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/group.html
    """
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeGroup",
        inputs={},
        attrs={"node_tree": node_tree},
    )
'''




























def input_index() -> nt.ProcNode[int]:
    """
    Uses a InputIndex Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/input_index.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInputIndex",
        inputs={},
        attrs={},
    )




































class InputNamedAttributeResult(NamedTuple):
    attribute: nt.ProcNode
    exists: nt.ProcNode[bool]


def input_named_attribute(
    name: nt.SocketOrVal[str] = "",
    data_type: NodeDataType | None = None,
) -> InputNamedAttributeResult:
    """
    Uses a InputNamedAttribute Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/named_attribute.html
    """
    assert data_type is not NodeDataType.FLOAT_VECTOR_2D, (
        "GeometryNodeInputNamedAttribute does not support FLOAT_VECTOR_2D; use FLOAT_VECTOR instead"
    )
    node = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInputNamedAttribute",
        inputs={"Name": name},
        attrs={"data_type": data_type},
    )
    return InputNamedAttributeResult(
        node._output_socket("attribute"), node._output_socket("exists")
    )




def input_normal() -> nt.ProcNode[pt.Vector]:
    """
    Uses a InputNormal Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/normal.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInputNormal",
        inputs={},
        attrs={},
    )


def input_position() -> nt.ProcNode[pt.Vector]:
    """
    Uses a InputPosition Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/position.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInputPosition",
        inputs={},
        attrs={},
    )


















def input_tangent() -> nt.ProcNode[pt.Vector]:
    """
    Uses a InputTangent Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/read/curve_tangent.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInputTangent",
        inputs={},
        attrs={},
    )


def instance_on_points(
    points: nt.ProcNode[nt.Geometry] | None,
    instance: nt.ProcNode[nt.Geometry] | None,
    rotation: nt.SocketOrVal[pt.Euler] = (0, 0, 0),
    scale: nt.SocketOrVal[pt.Vector] = (1, 1, 1),
    selection: nt.SocketOrVal[bool] = True,
    pick_instance: nt.SocketOrVal[bool] = False,
    instance_index: nt.SocketOrVal[int] = 0,
) -> nt.ProcNode[nt.Instances]:
    """
    Uses a InstanceOnPoints Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/instances/instance_on_points.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeInstanceOnPoints",
        inputs={
            "Points": points,
            "Selection": selection,
            "Instance": instance,
            "Pick Instance": pick_instance,
            "Instance Index": instance_index,
            "Rotation": rotation,
            "Scale": scale,
        },
        attrs={},
    )












def join_geometry(
    geometries: list[nt.ProcNode[TAnyGeometry]],
) -> nt.ProcNode[TAnyGeometry]:
    """
    Uses a JoinGeometry Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/join_geometry.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeJoinGeometry",
        inputs={"Geometry": geometries},
        attrs={},
    )




"""
TMenuSwitch = TypeVar(
    "TMenuSwitch",
    nt.SocketOrVal[bool],
    nt.SocketOrVal[int],
    nt.SocketOrVal[pt.Color],
    nt.SocketOrVal[str],
    nt.SocketOrVal[float],
    nt.SocketOrVal[nt.pt.Vector],
)


def menu_switch(
    a: TMenuSwitch = 0,
    b: TMenuSwitch = 0,
    menu: nt.SocketOrVal[str] = "A",
    active_index: int = 1,
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode[TMenuSwitch]:
    
    if data_type is None:
        data_type = RuntimeResolveDataType(
            [
                NodeDataType.BOOLEAN,
                NodeDataType.INT,
                NodeDataType.RGBA,
                NodeDataType.STRING,
                NodeDataType.FLOAT,
                NodeDataType.FLOAT_VECTOR,
            ],
            ["A", "B"],
        )
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMenuSwitch",
        inputs={"A": a, "B": b, "Menu": menu},
        attrs={
            "active_index": active_index,
            "data_type": data_type,
        },
    )
"""


def merge_by_distance(
    geometry: nt.ProcNode[nt.Geometry] | None,
    selection: nt.SocketOrVal[bool] = True,
    distance: nt.SocketOrVal[float] = 0.001,
    mode: Literal["ALL", "CONNECTED"] = "ALL",
) -> nt.ProcNode[nt.Geometry]:
    """
    Uses a MergeByDistance Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/operations/merge_by_distance.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMergeByDistance",
        inputs={"Geometry": geometry, "Selection": selection, "Distance": distance},
        attrs={"mode": mode},
    )












class MeshResult(NamedTuple):
    mesh: nt.ProcNode[pt.MeshObject]
    uv_map: nt.ProcNode[pt.MeshObject]


class MeshConeResult(NamedTuple):
    mesh: nt.ProcNode[pt.MeshObject]
    uv_map: nt.ProcNode[pt.MeshObject]
    top: nt.ProcNode[pt.MeshObject]
    bottom: nt.ProcNode[pt.MeshObject]
    side: nt.ProcNode[pt.MeshObject]


def mesh_cone(
    vertices: nt.SocketOrVal[int] = 32,
    side_segments: nt.SocketOrVal[int] = 1,
    fill_segments: nt.SocketOrVal[int] = 1,
    radius_top: nt.SocketOrVal[float] = 0.0,
    radius_bottom: nt.SocketOrVal[float] = 1.0,
    depth: nt.SocketOrVal[float] = 2.0,
    fill_type: Literal["NONE", "NGON", "TRIANGLE_FAN"] = "NGON",
) -> MeshConeResult:
    """
    Uses a MeshCone Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/primitives/cone.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshCone",
        inputs={
            "Vertices": vertices,
            "Side Segments": side_segments,
            "Fill Segments": fill_segments,
            "Radius Top": radius_top,
            "Radius Bottom": radius_bottom,
            "Depth": depth,
        },
        attrs={"fill_type": fill_type},
    )
    return MeshConeResult(
        mesh=res._output_socket("mesh"),
        uv_map=res._output_socket("uv_map"),
        top=res._output_socket("top"),
        bottom=res._output_socket("bottom"),
        side=res._output_socket("side"),
    )




class MeshCylinderResult(NamedTuple):
    mesh: nt.ProcNode[pt.MeshObject]
    top: nt.ProcNode[pt.MeshObject]
    side: nt.ProcNode[pt.MeshObject]
    bottom: nt.ProcNode[pt.MeshObject]
    uv_map: nt.ProcNode[pt.MeshObject]


def mesh_cylinder(
    vertices: nt.SocketOrVal[int] = 32,
    side_segments: nt.SocketOrVal[int] = 1,
    fill_segments: nt.SocketOrVal[int] = 1,
    radius: nt.SocketOrVal[float] = 1.0,
    depth: nt.SocketOrVal[float] = 2.0,
    fill_type: Literal["NONE", "NGON", "TRIANGLE_FAN"] = "NGON",
) -> MeshCylinderResult:
    """
    Uses a MeshCylinder Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/primitives/cylinder.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshCylinder",
        inputs={
            "Vertices": vertices,
            "Side Segments": side_segments,
            "Fill Segments": fill_segments,
            "Radius": radius,
            "Depth": depth,
        },
        attrs={"fill_type": fill_type},
    )
    return MeshCylinderResult(
        mesh=res._output_socket("mesh"),
        top=res._output_socket("top"),
        side=res._output_socket("side"),
        bottom=res._output_socket("bottom"),
        uv_map=res._output_socket("uv_map"),
    )




def mesh_grid(
    size_x: nt.SocketOrVal[float] = 1.0,
    size_y: nt.SocketOrVal[float] = 1.0,
    vertices_x: nt.SocketOrVal[int] = 3,
    vertices_y: nt.SocketOrVal[int] = 3,
) -> MeshResult:
    """
    Uses a MeshGrid Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/primitives/grid.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshGrid",
        inputs={
            "Size X": size_x,
            "Size Y": size_y,
            "Vertices X": vertices_x,
            "Vertices Y": vertices_y,
        },
        attrs={},
    )
    return MeshResult(
        mesh=res._output_socket("mesh"),
        uv_map=res._output_socket("uv_map"),
    )


def mesh_icosphere(
    radius: nt.SocketOrVal[float] = 1.0, subdivisions: nt.SocketOrVal[int] = 1
) -> MeshResult:
    """
    Uses a MeshIcoSphere Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/primitives/icosphere.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshIcoSphere",
        inputs={"Radius": radius, "Subdivisions": subdivisions},
        attrs={},
    )
    return MeshResult(
        mesh=res._output_socket("mesh"),
        uv_map=res._output_socket("uv_map"),
    )






def mesh_to_curve(
    mesh: nt.ProcNode[pt.MeshObject] | None, selection: nt.SocketOrVal[bool] = True
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a MeshToCurve Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/operations/mesh_to_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeMeshToCurve",
        inputs={"Mesh": mesh, "Selection": selection},
        attrs={},
    )












TObjectInfo = TypeVar("TObjectInfo", pt.MeshObject, pt.CurveObject, pt.VolumeObject)


class ObjectInfoResult(NamedTuple, Generic[TObjectInfo]):
    geometry: nt.ProcNode[TObjectInfo]
    transform: nt.ProcNode[pt.Vector]
    location: nt.ProcNode[pt.Vector]
    rotation: nt.ProcNode[pt.Vector]
    scale: nt.ProcNode[pt.Vector]


def object_info(
    object: nt.SocketOrVal[TObjectInfo],
    as_instance: nt.SocketOrVal[bool] = False,
    transform_space: Literal["ORIGINAL", "RELATIVE"] = "ORIGINAL",
) -> ObjectInfoResult[TObjectInfo]:
    """
    Uses a ObjectInfo Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/scene/object_info.html
    """
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeObjectInfo",
        inputs={"Object": object, "As Instance": as_instance},
        attrs={"transform_space": transform_space},
    )
    return ObjectInfoResult(
        geometry=res._output_socket("geometry"),
        transform=res._output_socket("transform"),
        location=res._output_socket("location"),
        rotation=res._output_socket("rotation"),
        scale=res._output_socket("scale"),
    )








def points(
    position: nt.SocketOrVal[nt.pt.Vector],
    count: nt.SocketOrVal[int] = 1,
    radius: nt.SocketOrVal[float] = 0.1,
) -> nt.ProcNode[nt.Points]:
    """
    Uses a Points Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/point/points.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodePoints",
        inputs={"Count": count, "Position": position, "Radius": radius},
        attrs={},
    )


















TRaycast = TypeVar(
    "TRaycast", nt.SocketOrVal[bool], nt.SocketOrVal[int], nt.SocketOrVal[float]
)






def realize_instances(
    geometry: nt.ProcNode[nt.Geometry] | None | nt.ProcNode[nt.Instances],
    selection: nt.SocketOrVal[bool] = True,
    realize_all: nt.SocketOrVal[bool] = True,
    depth: nt.SocketOrVal[int] = 0,
) -> nt.ProcNode[nt.Geometry]:
    """
    Uses a RealizeInstances Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/instances/realize_instances.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeRealizeInstances",
        inputs={
            "Geometry": geometry,
            "Selection": selection,
            "Realize All": realize_all,
            "Depth": depth,
        },
        attrs={},
    )








def resample_curve_count(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    count: nt.SocketOrVal[int] = 10,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a ResampleCurve Geometry Node with mode="COUNT".
    https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/curve/operations/resample_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeResampleCurve",
        inputs={"Curve": curve, "Selection": selection, "Count": count},
        attrs={"mode": "COUNT"},
    )


def resample_curve_length(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    length: nt.SocketOrVal[float] = 1.0,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a ResampleCurve Geometry Node with mode="LENGTH".
    https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/curve/operations/resample_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeResampleCurve",
        inputs={"Curve": curve, "Selection": selection, "Length": length},
        attrs={"mode": "LENGTH"},
    )


def reverse_curve(
    curve: nt.ProcNode[pt.CurveObject] | None, selection: nt.SocketOrVal[bool] = True
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a ReverseCurve Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/operations/reverse_curve.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeReverseCurve",
        inputs={"Curve": curve, "Selection": selection},
        attrs={},
    )






class SampleCurveResult(NamedTuple):
    normal: nt.ProcNode[nt.pt.Vector]
    position: nt.ProcNode[nt.pt.Vector]
    tangent: nt.ProcNode[nt.pt.Vector]
    value: nt.ProcNode[TAttribute]


def sample_curve(
    curves: nt.ProcNode[nt.Geometry] | None,
    factor: nt.SocketOrVal[float],
    curve_index: nt.SocketOrVal[int] = 0,
    value: nt.SocketOrVal[TAttribute] | None = None,
    mode: Literal["FACTOR", "LENGTH"] = "FACTOR",
    use_all_curves: bool = False,
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> SampleCurveResult:
    """
    Uses a SampleCurve Geometry Node with FACTOR mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/sample/sample_curve.html
    """
    if data_type is None:
        data_type = RuntimeResolveDataType(_ATTRIBUTE_NODE_DATA_TYPES, ["Value"])
    inputs = {
        "Curves": curves,
        "Factor": factor,
        "Value": value,
    }
    if not use_all_curves:
        inputs["Curve Index"] = curve_index
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleCurve",
        inputs=inputs,
        attrs={
            "mode": mode,
            "use_all_curves": use_all_curves,
            "data_type": data_type,
        },
    )
    return SampleCurveResult(
        normal=res._output_socket("normal"),
        position=res._output_socket("position"),
        tangent=res._output_socket("tangent"),
        value=res._output_socket("value"),
    )


def sample_curve_length(
    curves: nt.ProcNode[nt.Geometry] | None,
    length: nt.SocketOrVal[float] = 0.0,
    curve_index: nt.SocketOrVal[int] = 0,
    value: nt.SocketOrVal[TAttribute] | None = None,
    use_all_curves: bool = False,
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> SampleCurveResult:
    """
    Uses a SampleCurve Geometry Node with LENGTH mode.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/sample/sample_curve.html
    """
    if data_type is None:
        data_type = RuntimeResolveDataType(
            [NodeDataType.BOOLEAN, NodeDataType.INT, NodeDataType.FLOAT],
            ["Value"],
        )
    inputs = {
        "Curves": curves,
        "Length": length,
        "Value": value,
    }
    if not use_all_curves:
        inputs["Curve Index"] = curve_index
    res = nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleCurve",
        inputs=inputs,
        attrs={
            "mode": "LENGTH",
            "use_all_curves": use_all_curves,
            "data_type": data_type,
        },
    )
    return SampleCurveResult(
        normal=res._output_socket("normal"),
        position=res._output_socket("position"),
        tangent=res._output_socket("tangent"),
        value=res._output_socket("value"),
    )


'''
TSampleGrid = TypeVar(
    "TSampleGrid",
    nt.SocketOrVal[bool],
    nt.SocketOrVal[int],
    nt.SocketOrVal[float],
    nt.SocketOrVal[nt.pt.Vector],
)

def sample_grid(
    grid: TSampleGrid = 0,
    position: t.SocketOrVal[t.pt.Vector] = (0, 0, 0),
    interpolation_mode: Literal["NEAREST", "TRILINEAR", "TRIQUADRATIC"] = "TRILINEAR",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> t.ProcNode:
    """
    Uses a SampleGrid Geometry Node.

    TODO: link
    """
    if data_type is None:
        data_type = RuntimeResolveDataType([NodeDataType.BOOLEAN, NodeDataType.INT, NodeDataType.FLOAT, NodeDataType.FLOAT_VECTOR], ["Grid"])
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleGrid",
        inputs={"Grid": grid, "Position": position},
        attrs={
            "interpolation_mode": interpolation_mode,
            "data_type": data_type,
        },
    )


TSampleGridIndex = TypeVar(
    "TSampleGridIndex",
    t.SocketOrVal[bool],
    t.SocketOrVal[int],
    t.SocketOrVal[float],
    t.SocketOrVal[t.pt.Vector],
)


def sample_grid_index(
    grid: TSampleGridIndex = 0,
    x: t.SocketOrVal[int] = 0,
    y: t.SocketOrVal[int] = 0,
    z: t.SocketOrVal[int] = 0,
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> t.ProcNode:
    """
    Uses a SampleGridIndex Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/volume/index.html
    """
    if data_type is None:
        data_type = RuntimeResolveDataType(
            [NodeDataType.BOOLEAN, NodeDataType.INT, NodeDataType.FLOAT, NodeDataType.FLOAT_VECTOR],
            ["Grid"],
        )
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleGridIndex",
        inputs={"Grid": grid, "X": x, "Y": y, "Z": z},
        attrs={
            "data_type": data_type,
        },
    )
'''


def sample_index(
    geometry: nt.ProcNode[TAnyGeometry] | None,
    index: nt.SocketOrVal[int] = 0,
    value: nt.ProcNode[TAttribute] | None = None,
    clamp: bool = False,
    domain: TDomain = "POINT",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode[TAttribute]:
    """
    Uses a SampleIndex Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/sample/sample_index.html
    """
    if data_type is None:
        data_type = RuntimeResolveDataType(_SAMPLE_NODE_DATA_TYPES, ["Value"])
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleIndex",
        inputs={"Geometry": geometry, "Index": index, "Value": value},
        attrs={
            "clamp": clamp,
            "domain": domain,
            "data_type": data_type,
        },
    )


def sample_nearest(
    geometry: nt.ProcNode[nt.Points] | None,
    sample_position: nt.SocketOrVal[nt.pt.Vector],
    domain: Literal["POINT", "EDGE", "FACE", "CORNER"] = "POINT",
) -> nt.ProcNode[int]:
    """
    Uses a SampleNearest Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/sample/sample_nearest.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSampleNearest",
        inputs={"Geometry": geometry, "Sample Position": sample_position},
        attrs={"domain": domain},
    )


























def set_curve_radius(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    radius: nt.SocketOrVal[float] = 0.005,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a SetCurveRadius Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/write/set_curve_radius.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSetCurveRadius",
        inputs={"Curve": curve, "Selection": selection, "Radius": radius},
        attrs={},
    )


def set_curve_tilt(
    curve: nt.ProcNode[pt.CurveObject] | None,
    selection: nt.SocketOrVal[bool] = True,
    tilt: nt.SocketOrVal[float] = 0.0,
) -> nt.ProcNode[pt.CurveObject]:
    """
    Uses a SetCurveTilt Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/curve/write/set_curve_tilt.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSetCurveTilt",
        inputs={"Curve": curve, "Selection": selection, "Tilt": tilt},
        attrs={},
    )






def set_material(
    geometry: nt.ProcNode[pt.MeshObject] | None,
    material: nt.SocketOrVal[pt.Material],
    selection: nt.SocketOrVal[bool] = True,
) -> nt.ProcNode[pt.MeshObject]:
    """
    Uses a SetMaterial Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/material/set_material.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSetMaterial",
        inputs={"Geometry": geometry, "Selection": selection, "Material": material},
        attrs={},
    )






def set_position(
    geometry: nt.ProcNode[TAnyGeometry] | None,
    position: nt.SocketOrVal[pt.Vector] | None = None,
    offset: nt.SocketOrVal[pt.Vector] | None = None,
    selection: nt.SocketOrVal[bool] = True,
) -> nt.ProcNode[TAnyGeometry]:
    """
    Uses a SetPosition Geometry Node.

    A disconnected Position keeps the geometry's existing position; a disconnected
    Offset applies no offset. We therefore omit these inputs entirely when None
    rather than passing None to a value socket (see strict-None policy).

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/write/set_position.html
    """
    inputs = {"Geometry": geometry, "Selection": selection}
    if position is not None:
        inputs["Position"] = position
    if offset is not None:
        inputs["Offset"] = offset
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeSetPosition",
        inputs=inputs,
        attrs={},
    )
























def store_named_attribute(
    geometry: nt.ProcNode[TMeshOrCurve],
    name: nt.SocketOrVal[str] = "",
    selection: nt.SocketOrVal[bool] = True,
    value: nt.SocketOrVal[TAttribute] | None = None,
    domain: TDomain = "POINT",
    data_type: NodeDataType | RuntimeResolveDataType | None = None,
) -> nt.ProcNode[TMeshOrCurve]:
    """
    Uses a StoreNamedAttribute Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/attribute/store_named_attribute.html
    """
    if data_type is None:
        data_type = RuntimeResolveDataType(_ATTRIBUTE_NODE_DATA_TYPES, ["Value"])

    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeStoreNamedAttribute",
        inputs={
            "Geometry": geometry,
            "Name": name,
            "Selection": selection,
            "Value": value,
        },
        attrs={
            "domain": domain,
            "data_type": data_type,
        },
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
    # NodeDataType.IMAGE, # TODO verify support
    NodeDataType.GEOMETRY,
    NodeDataType.COLLECTION,
    # NodeDataType.TEXTURE, # TODO verify support
    NodeDataType.MATERIAL,
]

'''

class Tool3DCursorResult(NamedTuple):
    location: t.ProcNode[pt.Vector]
    rotation: t.ProcNode[pt.Vector]

def tool3_d_cursor() -> Tool3DCursorResult:
    """
    Uses a Tool3DCursor Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/scene/3d_cursor.html
    """
    node = t.ProcNode.from_nodetype(
        node_type="GeometryNodeTool3DCursor",
        inputs={},
        attrs={},
    )
    return Tool3DCursorResult(node._output_socket("location"), node._output_socket("rotation"))


class ToolActiveElementResult(NamedTuple):
    index: t.ProcNode[int]
    exists: t.ProcNode[bool]


def tool_active_element(domain: TDomain = "POINT") -> ToolActiveElementResult:
    """
    Uses a ToolActiveElement Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/active_element.html
    """
    node = t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolActiveElement",
        inputs={},
        attrs={"domain": domain},
    )
    return ToolActiveElementResult(node._output_socket("index"), node._output_socket("exists"))


class ToolFaceSetResult(NamedTuple):
    face_set: t.ProcNode[int]
    exists: t.ProcNode[bool]


def tool_face_set() -> ToolFaceSetResult:
    """
    Uses a ToolFaceSet Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/read/face_set.html
    """
    node = t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolFaceSet",
        inputs={},
        attrs={},
    )
    return ToolFaceSetResult(node._output_socket("face_set"), node._output_socket("exists"))


class ToolMousePositionResult(NamedTuple):
    mouse_x: t.ProcNode[float]
    mouse_y: t.ProcNode[float]
    region_width: t.ProcNode[int]
    region_height: t.ProcNode[int]


def tool_mouse_position() -> ToolMousePositionResult:
    """
    Uses a ToolMousePosition Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/input/scene/mouse_position.html
    """
    node = t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolMousePosition",
        inputs={},
        attrs={},
    )
    return ToolMousePositionResult(
        node._output_socket("mouse_x"), node._output_socket("mouse_y"), node._output_socket("region_width"), node._output_socket("region_height")
    )


def tool_selection() -> t.ProcNode:
    """
    Uses a ToolSelection Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/read/selection.html
    """
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolSelection",
        inputs={},
        attrs={},
    )


def tool_set_face_set(
    mesh: t.ProcNode[pt.MeshObject],
    selection: t.SocketOrVal[bool] = True,
    face_set: t.SocketOrVal[int] = 0,
) -> t.ProcNode:
    """
    Uses a ToolSetFaceSet Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/mesh/write/set_face_set.html
    """
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolSetFaceSet",
        inputs={"Mesh": mesh, "Selection": selection, "Face Set": face_set},
        attrs={},
    )


def tool_set_selection(
    geometry: t.ProcNode[t.Geometry],
    selection: t.SocketOrVal[bool] = True,
    domain: TDomain = "POINT",
) -> t.ProcNode:
    """
    Uses a ToolSetSelection Geometry Node.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/write/set_selection.html
    """
    return t.ProcNode.from_nodetype(
        node_type="GeometryNodeToolSetSelection",
        inputs={"Geometry": geometry, "Selection": selection},
        attrs={"domain": domain},
    )
'''


def transform(
    geometry: nt.ProcNode[TMeshOrCurve],
    translation: nt.SocketOrVal[pt.Vector] = (0, 0, 0),
    rotation: nt.SocketOrVal[pt.Euler] = (0, 0, 0),
    scale: nt.SocketOrVal[pt.Vector] = (1, 1, 1),
) -> nt.ProcNode[TMeshOrCurve]:
    """
    Uses a Transform Geometry Node with mode='COMPONENTS'.

    See: https://docs.blender.org/manual/en/4.2/modeling/geometry_nodes/geometry/operations/transform_geometry.html
    """
    return nt.ProcNode.from_nodetype(
        node_type="GeometryNodeTransform",
        inputs={
            "Geometry": geometry,
            "Translation": translation,
            "Rotation": rotation,
            "Scale": scale,
        },
        attrs={"mode": "COMPONENTS"},
    )
















TViewer = TypeVar(
    "TViewer", nt.SocketOrVal[bool], nt.SocketOrVal[int], nt.SocketOrVal[float]
)








