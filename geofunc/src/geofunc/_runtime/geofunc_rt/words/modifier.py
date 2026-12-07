"""remesh_octree -- the REMESH modifier in an octree mode (SHARP / SMOOTH / BLOCKS: the monocot / mushroom / boulder /
pinecone / clothes factories write mode='SHARP', octree_depth=d, use_remove_disconnected=False): every input written
(registry REMESH_OCTREE_PINNED: scale 0.9, sharpness 1, threshold 1, use_smooth_shade False -- Blender 5.0.1's
defaults, measured) + mode, octree_depth, use_remove_disconnected.  The octree is built on the value's bounding box
(scale x the largest dimension), so the result scales with the input (canon1-exact up to float rounding).

Module level: stdlib + numpy (Blender's bundled Python and conda); bpy lazily.
"""
from __future__ import annotations

import math
import numbers

from .. import registry as R

VERSION = "gf_modifier-2026-10-26a"
WORDS = ("ripple",)
OCTREE_MODES = ("sharp", "smooth", "blocks")
DEPTH_MAX = 12                  # REMESH octree_depth: Blender's own soft range is 1 .. 12 (hard 1 .. 24: memory)
F32_MAX = 3.4028234663852886e38


class Refused(ValueError):
    """refuse rather than approximate (spec 5.6 / 8.4); `note` = the row note refuse:<word>(<reason>)"""

    def __init__(self, word, reason, detail=""):
        self.word, self.reason, self.note = word, reason, f"refuse:{word}({reason})"
        super().__init__(f"gf.{word}: {self.note}" + (f": {detail}" if detail else ""))


def _real(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _finite(word, name, v):
    if not _real(v):
        raise TypeError(f"gf.{word}: {name} takes a number, got {type(v).__name__}")
    f = float(v)
    if not math.isfinite(f) or abs(f) > F32_MAX:
        raise ValueError(f"gf.{word}: {name} = {v!r} is not a finite float32 number")
    return f


def _set(m, props, word):
    """write every modifier input (an input this Blender lacks / refuses is an error, never skipped)"""
    for k, v in props.items():
        try:
            setattr(m, k, v)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"gf.{word}: the {m.type} modifier refused {k} = {v!r} ({type(e).__name__}: {e})") \
                from None


def _apply_island(x, mtype, props, word, pre=None):
    """one modifier of type mtype with `props` on a copy of x (world frame, identity matrix: edge_ops.realize),
    applied (bpy.ops.object.modifier_apply), handed back as a value (edge_ops.handback; the input's provenance is kept
    only under the profiles before gf-1); `pre(ob)`
    runs on the copy first (bevel_limited: the vertex group)"""
    import bpy
    from .. import edge_ops
    ob = edge_ops.realize(x)
    try:
        if pre is not None:
            pre(ob)
        m = ob.modifiers.new(word, mtype)
        if m is None:
            raise ValueError(f"gf.{word}: Blender has no {mtype} modifier for a mesh")
        from .. import modpin
        modpin.pin(m)                              # Blender 5.0.1's defaults first, then the word's
        _set(m, props, word)
        with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
            bpy.ops.object.modifier_apply(modifier=m.name)
    except Exception:
        edge_ops._drop_obj(ob)
        raise
    from .. import runtime
    return edge_ops.handback(ob, like=None if True else x)


# ================================================================================================ ripple (WAVE)
def ripple(x, height, width, *, speed=0.25, narrowness=1.5, time=1):
    """gf.ripple(x, height, width, *, speed=0.25, narrowness=1.5, time=1) -> Mesh: Blender's WAVE modifier at frame
    `time` (module docstring)"""
    h = _finite("ripple", "height", height)
    w = _finite("ripple", "width", width)
    sp = _finite("ripple", "speed", speed)
    nr = _finite("ripple", "narrowness", narrowness)
    t = _finite("ripple", "time", time)
    if w <= 0:
        raise ValueError(f"gf.ripple: width = {width!r} must be > 0 (the distance between two waves)")
    if nr <= 0:
        raise ValueError(f"gf.ripple: narrowness = {narrowness!r} must be > 0")
    import bpy
    sc = bpy.context.scene
    frame = float(sc.frame_current) + float(getattr(sc, "frame_subframe", 0.0))
    props = dict(R.RIPPLE_PINNED, height=h, width=w, narrowness=nr, speed=sp, time_offset=frame - t)
    return _apply_island(x, "WAVE", props, "ripple")


# ================================================================================================ remesh (octree)
def remesh_octree(x, mode, depth, remove_disconnected):
    """the REMESH modifier island of gf.remesh(x, mode='sharp' | 'smooth' | 'blocks', depth=, remove_disconnected=) (module docstring"""
    m = str(mode).lower()
    if m not in OCTREE_MODES:
        raise ValueError(f"gf.remesh(mode={mode!r}): an octree mode is one of {OCTREE_MODES}")
    if not _int(depth):
        raise TypeError(f"gf.remesh(depth=): an integer octree depth, got {type(depth).__name__}")
    if not 1 <= int(depth) <= DEPTH_MAX:
        raise Refused("remesh", "depth", f"depth = {depth} outside 1 .. {DEPTH_MAX} (an octree of 8 ** depth cells)")
    if not isinstance(remove_disconnected, bool):
        raise TypeError("gf.remesh(remove_disconnected=): True / False")
    props = dict(R.REMESH_OCTREE_PINNED, mode=m.upper(), octree_depth=int(depth),
                 use_remove_disconnected=remove_disconnected)
    return _apply_island(x, "REMESH", props, "remesh")


# ================================================================================================ fillet@v0 PERCENT / VGROUP
def _attr_to_vgroup(ob, group):
    """bpy.ops.geometry.attribute_convert(mode='VERTEX_GROUP') on the attribute `group`, without the operator: a
    POINT-domain FLOAT / BOOLEAN / INT attribute -> a vertex group of the same name (the attribute removed); every
    vertex with a weight > 0 is added with that weight (Blender clamps weights to [0, 1])"""
    import numpy as np
    me = ob.data
    a = me.attributes.get(group)
    if a is None:
        raise ValueError(f"gf.fillet(group={group!r}): the value has no attribute {group!r} (store it on the POINT "
                         "domain first)")
    if a.domain != "POINT":
        raise TypeError(f"gf.fillet(group={group!r}): the attribute is on the {a.domain} domain; a vertex group reads "
                        "POINT values")
    n = len(me.vertices)
    if a.data_type == "FLOAT":
        w = np.empty(n, np.float32)
        a.data.foreach_get("value", w)
    elif a.data_type == "BOOLEAN":
        b = np.empty(n, bool)
        a.data.foreach_get("value", b)
        w = b.astype(np.float32)
    elif a.data_type == "INT":
        i = np.empty(n, np.int32)
        a.data.foreach_get("value", i)
        w = i.astype(np.float32)
    else:
        raise TypeError(f"gf.fillet(group={group!r}): a {a.data_type} attribute is not a vertex weight (FLOAT / "
                        "BOOLEAN / INT)")
    me.attributes.remove(a)
    vg = ob.vertex_groups.new(name=group)
    idx = np.nonzero(w > 0)[0]
    for val in np.unique(w[idx]):                     # one add per distinct weight (the same group, same weights)
        vg.add([int(i) for i in idx[w[idx] == val]], float(val), "REPLACE")
    return vg


def bevel_limited(x, *, width=None, pct=None, segments=8, angle=None, group=None, invert=False):
    """fillet@v0 with the features (module docstring): the BEVEL modifier on fillet@v0's island with offset_type OFFSET (width) or PERCENT (pct), limit ANGLE (angle radians"""
    from ..edge_ops import layer as _layer
    _mc = _layer("mc")
    if (width is None) == (pct is None):
        raise TypeError("gf.fillet: exactly one width -- r (a length) or pct= (a percentage of the adjacent edges)")
    if group is not None and angle is not None:
        raise TypeError("gf.fillet: group= (limit VGROUP) and edges=gf.sel.sharp(a) (limit ANGLE) exclude each other")
    if invert and group is None:
        raise TypeError("gf.fillet(invert=True) inverts the weights of group=; it needs group=")
    if not _int(segments) or int(segments) < 1:
        raise ValueError(f"gf.fillet: segments = {segments!r} must be an integer >= 1")
    val = _finite("fillet", "pct" if pct is not None else "r", pct if pct is not None else width)
    if val < 0:
        raise ValueError("gf.fillet: the width must be >= 0")
    if _mc._spec_of(x) is not None:
        raise TypeError("fillet is the MESH word; a curve's corners are round_corners(mode='offset')")

    if val == 0:
        return x
    props = {}
    if pct is not None:
        props.update(offset_type="PERCENT", width_pct=val)
    else:
        props["width"] = val
    props["segments"] = int(segments)
    if angle is not None:
        props["angle_limit"] = float(angle)
    if group is not None:
        props.update(limit_method="VGROUP", vertex_group=str(group), invert_vertex_group=bool(invert))
    return _apply_island(x, "BEVEL", props, "fillet",
                         pre=(lambda ob: _attr_to_vgroup(ob, str(group))) if group is not None else None)


# ================================================================================================ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.modifier.{word}_v1"
    return fn


IMPLEMENTATIONS = {"ripple": {"v1": _label(ripple, "ripple")}}

NODE_INPUTS = {
    "ripple": {
        "WAVE modifier": {"props": "registry RIPPLE_PINNED (use_x / use_y / use_cyclic True, use_normal False, "
                                   "use_normal_x / y / z True, falloff_radius 0, start_position_x / y 0, "
                                   "start_position_object None, vertex_group '', invert_vertex_group False, lifetime "
                                   "0, damping_time 10, texture None, texture_coords LOCAL)",
                          "height": "<height>", "width": "<width>", "narrowness": "<narrowness>",
                          "speed": "<speed>", "time_offset": "<scene frame - time>"},
        "island": "edge_ops.realize (a copy, world frame, identity matrix) -> modifier_apply -> edge_ops.handback",
    },
}

SEMANTICS = {
    "ripple": "ripple(x, height, width, *, speed=0.25, narrowness=1.5, time=1) -> Mesh: Blender 5.0.1's WAVE "
              "modifier evaluated at frame `time` (time_offset = scene frame - time): radial (use_x and use_y), "
              "cyclic, displacement along the value's +Z, start (0, 0) of its own frame, no falloff / lifetime / "
              "texture / vertex group, every input written (registry RIPPLE_PINNED); d(p) = height * "
              "(exp(-(a * narrowness)^2) - exp(-(width * narrowness)^2)) with a the cyclic wave coordinate of "
              "|p.xy| - time * speed inside (-width, width).  height / width / speed are lengths, narrowness an "
              "inverse length, time a frame (unscaled).  words/modifier.py",
}
