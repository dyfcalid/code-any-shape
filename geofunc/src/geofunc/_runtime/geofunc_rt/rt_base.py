"""The core (the procfunc-API package the runtime builds wrappers / object operators on) is never imported here:
`set_core(module)` names it (the gf-1 core-selection path, geofunc_rt/runtime.py calls it with
geofunc_rt/_core); until then the already-loaded `geofunc_rt._core`, else the already-loaded stock package (the
executor loads it before any program runs) is used.

Module level: stdlib, plus numpy and mathutils when they import (the seeding functions are referenced at import
time, _NP_SEED / _NOISE_SEED_SET / _PY_SEED); bpy is imported inside the functions, so this module imports in any
interpreter (the seed rule's tests run outside Blender).
"""
from __future__ import annotations

import hashlib
import random as _random
import sys
from . import _names

# the seeding goes through references taken when this module is imported -- before any
# program ran -- so a program that rebinds np.random.seed / random.seed / mathutils.noise.seed_set (`np.random.seed = 0`)
# cannot break the next program's seeding.  Outside Blender (no mathutils) or without numpy they are None and
# seed_program imports late, as before.
_PY_SEED = _random.seed
try:
    import numpy as _np
    _NP_SEED = _np.random.seed
except ImportError:                      # a plain interpreter (the seed rule's tests)
    _NP_SEED = None
try:
    import mathutils as _mathutils
    _NOISE_SEED_SET = _mathutils.noise.seed_set
except ImportError:                      # not in Blender: nothing to pin
    _NOISE_SEED_SET = None

VERSION = "rt_base-2026-11-24a"

_MC = (_names.mod("mc"),)   # MeshCoder helpers: per-program value registries (geofunc's MeshCoder layer)
_STATE = {"core": None}


# ============================================================================================== the seed rule
def seed_for(key) -> int:
    """The seed a program's `np.random` / `random` draws start from when it is run for sample `key` (the manifest row's seed_key, else its id): derived from the SAMPLE, never from the program text, so a rewrite that keeps the geometry keeps the draws, and a prediction scored against row X draws exactly what X's own program drew."""
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)


def seed_program(seed):
    """RESET_CONTRACT['then'] (spec 8.1): the random state a program starts from."""
    if _NOISE_SEED_SET is not None:          # a failure is raised (the executor's ResetFailed), never skipped
        _NOISE_SEED_SET(1)
    if _NP_SEED is not None:
        _NP_SEED(seed)
    else:
        import numpy
        numpy.random.seed(seed)
    _PY_SEED(seed)


# ================================================================================================== the core
def set_core(module):
    """name the core package (the procfunc-API package wrappers and object operators come from); None = automatic"""
    _STATE["core"] = module
    if module is not None:
        _snapshot_asset(_asset_cls())            # the bridge-free BlenderAsset, before any program runs


def core():
    """the core package: set_core's, else the loaded geofunc_rt._core, else the loaded stock package (never imports)"""
    m = _STATE["core"] or sys.modules.get(_names.CORE)
    if m is None:
        raise RuntimeError("rt_base: no core package loaded (set_core(module) or load the runtime first)")
    return m


# ============================================================================================ the hand-over
class _Loose:
    """Fallback wrapper for an object the core refuses to adopt (a mesh with children, an unsupported type)."""
    def __init__(self, item):
        self._item = item

    def item(self):
        return self._item

    def __getattr__(self, k):
        return getattr(self._item, k)

    # two wrappers of ONE datablock must compare equal, exactly as bpy's own objects do -- the source programs
    # filter with `o != obj` / `o not in objs`
    def __eq__(self, other):
        a = object.__getattribute__(self, "_item")
        b = object.__getattribute__(other, "_item") if hasattr(other, "_item") else other
        try:
            return bool(a == b)
        except Exception:  # noqa: BLE001
            return a is b

    def __hash__(self):
        try:
            return hash(object.__getattribute__(self, "_item"))
        except Exception:  # noqa: BLE001
            return id(self)


_WRAP_CLS = {"CURVE": "CurveObject", "EMPTY": "EmptyObject", "ARMATURE": "ArmatureObject",
             "CAMERA": "CameraObject", "LIGHT": "LightObject", "SURFACE": "CurveObject",
             "FONT": "CurveObject", "META": "MeshObject"}


def item(o):
    """core wrapper -> bpy datablock"""
    return o.item() if hasattr(o, "_item") else o


def wrap(o):
    """bpy object -> core wrapper (idempotent"""
    pf = core()
    if hasattr(o, "_item"):
        return o
    cls = getattr(pf, _WRAP_CLS.get(getattr(o, "type", "MESH"), "MeshObject"), None) or pf.MeshObject
    try:
        return cls(o)
    except Exception:  # noqa: BLE001  (the core rejects e.g. a parented mesh)
        return _Loose(o)


# ============================================================================================ the link guard
def alive(ob):
    """False once the datablock is freed (`bpy.data.objects.remove`, or a join that consumed it): every attribute
    read raises ReferenceError."""
    try:
        ob.name
        return True
    except (ReferenceError, AttributeError):
        return False


def _real(ob):
    """A depsgraph-EVALUATED object cannot be linked, selected or made active: those operations belong to the
    original datablock."""
    try:
        return ob.original if getattr(ob, "is_evaluated", False) else ob
    except (ReferenceError, AttributeError):
        return ob


def _ensure_linked(ob):
    """Link `ob` into the view layer if it is not there (created with `bpy.data.objects.new`, or unlinked by the
    program): selecting or activating an object outside the view layer raises."""
    import bpy
    ob = _real(ob)

    def visible():
        # BY IDENTITY, not by name: two datablocks can share a base name (`head_t1` / `head_t1.001`) and the name
        # test then passes for an object that is not the one about to be activated
        try:
            return any(o is ob for o in bpy.context.view_layer.objects)
        except (ReferenceError, AttributeError):
            return True

    if visible():
        return
    for col in (bpy.context.view_layer.active_layer_collection.collection
                if bpy.context.view_layer.active_layer_collection else None,
                bpy.context.scene.collection):
        if col is None:
            continue
        try:
            col.objects.link(ob)
        except RuntimeError:
            pass
        bpy.context.view_layer.update()
        if visible():
            return
    # linked, still invisible: the collections holding it are excluded from this view layer (a program that parks
    # helpers in its own collection)
    try:
        for c in list(ob.users_collection):
            if c is not bpy.context.scene.collection:
                c.objects.unlink(ob)
        if not any(o is ob for o in bpy.context.scene.collection.objects):
            bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.update()
    except RuntimeError:
        pass


def _is_sink(o):
    """the frozen bridge's swallow value (._Sink): only a bridge helper makes one, so without the bridge module loaded nothing is a sink"""
    px = None
    return False


def install_link_guard():
    """The core's own `execute_object_op` sets `view_layer.objects.active`, which raises for an object that is not in the view layer (created with `bpy.data.objects.new`, or unlinked by the program)."""
    try:
        pf = core()
        import importlib
        _u = importlib.import_module(pf.__name__ + ".ops._util")
    except Exception:  # noqa: BLE001
        return
    import bpy
    if getattr(_u, "_geofunc_link_guard", False):
        return
    orig = _u.execute_object_op

    def _norm_arg(v):
        """the core's `_parse_objs` takes a wrapper or a list of wrappers; an object that reached the call through a
        data-API attribute is a raw bpy one."""
        if isinstance(v, bpy.types.Object):
            return wrap(v)
        if isinstance(v, (list, tuple)) and v and all(isinstance(x, bpy.types.Object) for x in v):
            return [wrap(x) for x in v]
        return v

    def guarded(*a, **k):  # noqa: D401
        # signature: execute_object_op(operator, objs=None, active=None, ...)
        a = tuple(_norm_arg(x) for x in a)
        for kk in ("objs", "active"):
            if kk in k:
                k[kk] = _norm_arg(k[kk])
        cands = list(a[1:3]) + [k.get("objs"), k.get("active")]
        # an op on NOTHING (a dead name the converter turned into None: the text label a helper applied transforms
        # to) is a no-op, not a crash in the core's `_parse_objs` assert
        flat = [o for c in cands for o in (c if isinstance(c, (list, tuple)) else [c])]
        if not any(o is not None and not _is_sink(o) for o in flat):
            return None
        try:
            opname = a[0].idname_py() if a and hasattr(a[0], "idname_py") else ""
        except Exception:  # noqa: BLE001
            opname = ""
        # Blender refuses these on SHARED mesh data ("Cannot apply to a multi user"); the native program passed
        # `isolate_users=True` or made the copy single-user first -- do the equivalent here (GlowingRocks)
        isolate = opname in ("object.transform_apply", "object.modifier_apply", "object.convert")
        for c in cands:
            for o in (c if isinstance(c, (list, tuple)) else [c]):
                try:                      # per object: one dead reference in the list must not skip the rest
                    ob = getattr(o, "_item", None)
                    if ob is None and hasattr(o, "users_collection"):
                        ob = o
                    if ob is not None and alive(ob):
                        _ensure_linked(ob)
                        if isolate and getattr(ob.data, "users", 1) > 1:
                            ob.data = ob.data.copy()
                except Exception:  # noqa: BLE001
                    continue
        return orig(*a, **k)

    _u.execute_object_op = guarded
    _u._geofunc_link_guard = True
    # every core ops submodule did `from ._util import execute_object_op`, so patching the module attribute alone
    # leaves the imported references
    import pkgutil
    _ops = importlib.import_module(pf.__name__ + ".ops")
    for mi in pkgutil.walk_packages(_ops.__path__, _ops.__name__ + "."):
        try:
            m = importlib.import_module(mi.name)
        except Exception:  # noqa: BLE001
            continue
        if getattr(m, "execute_object_op", None) is orig:
            m.execute_object_op = guarded


# ================================================================================================ the reset
def clear_program_registries():
    """Empty every per-program registry: THE one place that knows them (spec 8.1 "reset in one
    place"; exec_reset steps 5 and 8 under gf-1).  geofunc's own runtime keeps none here, and the frozen bridge
    module whose registries this cleared (_COL, _LAST_DUP, _CUR_TARGET, _EDIT_STACK) is not part of this runtime:
    the call does nothing (the reset contract's named step)."""
    px = None


# ================================================================== the frozen attribute bridge (never on)
_BRIDGE_FLAG = "_geofunc_attr_bridge"
_BRIDGE_NAMES = ("__getattr__", "__eq__", "__hash__")
_MISSING = object()
_ASSET_ORIG = {}                                 # BlenderAsset class -> its own __dict__ entries before any bridge


def _asset_cls():
    """the core's BlenderAsset class, or None when no core is loaded (never imports)"""
    try:
        m = core()
    except RuntimeError:
        return None
    t = getattr(m, "types", None) or sys.modules.get(m.__name__ + ".types")
    return getattr(t, "BlenderAsset", None)


def _snapshot_asset(cls):
    """remember the class's own entries for the bridged names while it is still bridge-free (first sight only)"""
    if cls is not None and cls not in _ASSET_ORIG and not cls.__dict__.get(_BRIDGE_FLAG, False):
        _ASSET_ORIG[cls] = {n: cls.__dict__.get(n, _MISSING) for n in _BRIDGE_NAMES}


def attr_bridge_on() -> bool:
    """True when 's attribute bridge is installed on the core's BlenderAsset"""
    cls = _asset_cls()
    return bool(cls is not None and cls.__dict__.get(_BRIDGE_FLAG, False))


def drop_attr_bridge() -> bool:
    """remove 's attribute bridge from the core's BlenderAsset if a program installed it (restores the class's own __getattr__ / __eq__ / __hash__ as first seen bridge-free)"""
    cls = _asset_cls()
    if cls is None:
        return False
    _snapshot_asset(cls)
    if not cls.__dict__.get(_BRIDGE_FLAG, False):
        return False
    orig = _ASSET_ORIG.get(cls)
    if orig is None:
        raise RuntimeError("rt_base: an attribute bridge is on the core's BlenderAsset and its originals are "
                           "unknown (the runtime runs without it)")
    for n, v in orig.items():
        if v is _MISSING:
            if n in cls.__dict__:
                delattr(cls, n)
        else:
            setattr(cls, n, v)
    delattr(cls, _BRIDGE_FLAG)
    return True


def reset(seed=0):
    """The runtime's per-program state (step 8 of THE reset, geofunc_rt/exec_reset.reset_program under the gf-1 profile"""
    clear_program_registries()
    install_link_guard()
    px = None
    for name in _MC:
        mc = sys.modules.get(name)
        if mc is not None:
            mc.reset()
    seed_program(seed)
