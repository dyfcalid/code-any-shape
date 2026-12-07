"""no modifier-backed word inherits a Blender
default.  pin(m) writes every property of registry.MODIFIER_PINNED[m.type] -- the value a fresh modifier of that type
has in the official Blender 5.0.1 -- right after the modifier is made; the word then writes its own values, as it did
before.  So the geometry depends on the words' values and this table, not on what another Blender version would
default to.  A type without a table, or a value Blender refuses, raises (a modifier is never half-pinned).

Module level: the registry only (stdlib); runs under Blender's bundled Python.
"""
from . import registry as _R

VERSION = "gf_modpin-2026-11-24a"
STATS = {"pinned": 0}


def pin(m):
    """write registry.MODIFIER_PINNED[m.type] into the modifier m (Blender 5.0.1's own defaults); returns m"""
    table = _R.MODIFIER_PINNED.get(m.type)
    if table is None:
        raise ValueError(f"gf runtime: no pinned table for the {m.type} modifier (registry MODIFIER_PINNED)")
    for k, v in table.items():
        try:
            setattr(m, k, v)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"gf runtime: the {m.type} modifier refused its pinned {k} = {v!r} "
                               f"({type(e).__name__}: {e})") from None
    STATS["pinned"] += 1
    return m
