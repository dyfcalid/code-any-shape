# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `ops/_util.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
import logging
from typing import Any, Callable, TypeVar

import bpy

from .. import types as t
from ..util.bpy_info import bpy_nocollide_data_name

logger = logging.getLogger(__name__)


def _parse_objs(
    objs: t.Object | list[t.Object] | None, active: t.Object | None
) -> tuple[list[bpy.types.Object], bpy.types.Object]:
    if objs is None:
        assert active is not None
        objs = [active.item()]
    elif isinstance(objs, t.Object):
        objs = [objs.item()]
    elif isinstance(objs, list):
        objs = [obj.item() for obj in objs]
    else:
        raise TypeError(f"Unexpected type for objs: {type(objs)}")

    if active is None:
        assert len(objs) > 0
        active = objs[0]
    elif isinstance(active, t.Asset):
        active = active.item()

    if active not in objs:
        objs.append(active)

    assert active is not None
    assert len(objs) > 0
    assert not isinstance(active, t.Asset)

    return objs, active


def _assert_op_finished(result: Any, name: str):
    if (
        not isinstance(result, set)
        or len(result) != 1
        or next(iter(result)) != "FINISHED"
    ):
        raise ValueError(f"{name} got status {result}, expected {'FINISHED'}")


def execute_object_op(
    operator: Callable,
    objs: t.Object | list[t.Object] | None = None,
    active: t.Object | None = None,
    description: str = "",
    **kwargs: Any,
):
    assert not isinstance(active, bpy.types.Object)

    kwargs = {k: v.item() if isinstance(v, t.Asset) else v for k, v in kwargs.items()}

    objs, active = _parse_objs(objs, active)

    # TODO: more efficient via temp_override?
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = active
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in objs:
        o.select_set(True)

    result = operator(**kwargs)
    _assert_op_finished(result, description)












TModifyObject = TypeVar("TModifyObject", t.MeshObject, t.CurveObject)


def modify(
    obj: TModifyObject,
    modifier_type: str,
    setitem_keyvals: dict[str, Any] | None = None,
    _skip_apply: bool = False,
    **setattr_keyvals: Any,
) -> TModifyObject:
    if setitem_keyvals is None:
        setitem_keyvals = {}

    mod_name = bpy_nocollide_data_name(modifier_type, obj.item().modifiers)
    modifier = obj.item().modifiers.new(mod_name, modifier_type)
    if modifier is None:
        raise ValueError(
            "modifier.new() returned None, blender might not allow "
            f"{modifier_type=} for {obj.item().type=}"
        )
    modifier.show_viewport = False

    for key, value in setitem_keyvals.items():
        assert not isinstance(value, t.Asset), (
            "TODO may need to conver Assets to item for modifier[x] = y"
        )
        modifier[key] = value

    objs = []
    for key, value in setattr_keyvals.items():
        if isinstance(value, t.Object):
            objs.append(value)
        if isinstance(value, (t.Asset, t.Collection)):
            value = value.item()

        if hasattr(modifier, key):
            setattr(modifier, key, value)
        else:
            raise AttributeError(f"Modifier {modifier_type} has no attribute {key}")

    if _skip_apply:
        return obj

    execute_object_op(
        bpy.ops.object.modifier_apply,
        objs=objs,
        active=obj,
        modifier=modifier.name,
    )

    if mod_name in obj.item().modifiers:
        raise ValueError(
            f"Modifier {modifier_type} failed to execute with {setitem_keyvals=} and {setattr_keyvals=}"
        )

    return obj
