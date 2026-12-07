# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `__init__.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
# ruff: noqa: I001, F401
# ensure this gets imported first so that mathutils etc is available even if later modules dont import bpy

__version__ = "0.35.1"


# ensure these are always imported first and in the right order

from . import compute_graph, nodes, ops, util, context
from .types import Vector, Color, Euler, Object, MeshObject, CurveObject, VolumeObject, PointCloudObject, Material, Collection
from .nodes import ProcNode
# geofunc core: procfunc's tracer registrations (autowrap_module / add_search_scope) and util.manifest's
# module_path are not part of the core (tracer / manifest dropped; they only fed procfunc.trace)

__all__ = [
    'compute_graph',
    'context',
    'nodes',
    'ops',
    'util',
    'ProcNode',
]


# geofunc core: the Blender 5.0 execution facts (compat50.py) applied once, on the core's own modules
from . import compat50 as _compat50  # noqa: E402

_compat50.install_exec()
