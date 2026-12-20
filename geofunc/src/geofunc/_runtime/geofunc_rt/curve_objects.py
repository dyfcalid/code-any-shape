# SPDX-License-Identifier: Apache-2.0
"""The curve objects of gf.spiral and of gf.lathe of a curve object -- geofunc's own code (Apache-2.0).

MeshCoder's bpy_lib (mc_bpylib.py) builds these two curve objects in create_spiral and bezier_rotation.  Up to geofunc
1.0.1 it did so by running two operators of Blender's former "Extra Objects" curve add-on, curve.spirals and
curve.simple (the add-on is GPL-2.0-or-later; geofunc 1.0.1 took it from the separate distribution
geofunc-extra-objects).  Since geofunc 1.0.2 the two functions take their curve objects from this module (mc_bpylib
edit 7), and geofunc neither ships, imports, registers nor runs the add-on.

Provenance.  This module was written for geofunc 1.0.2 as a functional reimplementation of the add-on's two curve
constructions that geofunc used: the archimedean spiral of curve.spirals (constant radius, Bezier output) and the
four-point Bezier circle of curve.simple.  Its requirement is bit-identical output: every control point, handle,
handle type and curve setting is the one the add-on made, so that every program builds the mesh it built on geofunc
1.0.1.  It was written with reference to the add-on's source and checked against the add-on's results (the replay
recorded in _runtime/CHANGES.json, change own-curve-objects; the conformance cases shape.sweep_spiral_mc,
shape.spiral_*, neg.spiral_* and shape.lathe_curve_object, golden records made on geofunc 1.0.1 with the add-on).  It
contains no file, comment, docstring or other text of the add-on, and no line of its code (generic lines such as
`import bpy` apart).  Bit-identical output fixes the floating-point operations and their order, so the arithmetic of
_own_spiral -- the expressions, the order of the steps and the loop condition, the point count the add-on's spline
kept -- coincides with the add-on's; three of its local variable names (max_phi, step_phi, step_z) are the add-on's.
_own_circle computes its handles from one constant where the add-on derives an angle per segment.  The argument
errors (_spiral_args) reproduce what Blender's conversion of operator arguments raised for curve.spirals.

Runs under Blender's bundled Python only (bpy / mathutils); the module level imports nothing else of Blender.
"""
import math
import operator
import struct
from math import pi, radians

import bpy
from mathutils import Vector


# ------------------------------------------------------------------ the argument errors of geofunc 1.0.1
# geofunc 1.0.1 handed create_spiral's arguments to curve.spirals as keyword arguments.  Blender 5.0.1 converted them
# to the operator's properties in the order the operator declares them -- spiral_direction, turns, radius, dif_z,
# use_cyclic_u (closed), handleType -- and raised at the first one it could not convert (bpy_rna.cc,
# pyrna_py_to_prop).  _spiral_args raises the same exception with the same message, before anything is made; a value
# 1.0.1 accepted converts as it did (an enum string as a C string, a whole number by __index__, a number as a double).
_OP_PREFIX = "Converting py args to operator properties:"
_OP_ID = "CURVE_OT_spirals"
_DIRECTIONS = ("COUNTER_CLOCKWISE", "CLOCKWISE")
_HANDLE_TYPES = ("VECTOR", "AUTO")
_INT_RANGE = "((-0x7fffffff - 1), 0x7fffffff)"           # Blender's INT_MIN / INT_MAX, as its message spells them


def _tp_name(v):
    """the name Blender's messages give v's type (CPython's tp_name)"""
    t = type(v)
    if t.__flags__ & (1 << 9) or t.__module__ == "builtins":        # a class statement's type, or a built-in type
        return t.__name__
    return f"{t.__module__}.{t.__name__}"


def _cut(s, n=200):
    """printf's %.200s of a C string: at most n bytes, up to its first NUL"""
    return s.encode("utf-8").split(b"\0", 1)[0][:n].decode("utf-8", "replace")


def _enum(prop, v, items):
    bad = None
    try:
        key = str.encode(v, "utf-8").split(b"\0", 1)[0].decode("utf-8") if isinstance(v, str) else None
    except UnicodeEncodeError:
        key = None
    if key is None:
        bad = f"{_OP_PREFIX} expected a string enum, not {_cut(_tp_name(v))}"
    elif key not in items:
        bad = f"{_OP_PREFIX} enum \"{_cut(key)}\" not found in ({', '.join(repr(i) for i in items)})"
    if bad is not None:
        raise TypeError(bad)
    return key


def _int(prop, v):
    try:
        i = operator.index(v)
    except Exception:  # noqa: BLE001
        i = None
    if i is None:
        raise TypeError(f"{_OP_PREFIX} {_OP_ID}.{prop} expected an int type, not {_cut(_tp_name(v))}")
    if not -2 ** 31 <= i < 2 ** 31:
        raise ValueError(f"{_OP_PREFIX} {_OP_ID}.{prop} value not in 'int' range {_INT_RANGE}")
    return i


def _double(v):
    """CPython's PyFloat_AsDouble: a float's value, else __float__, else __index__ (never a string's parse)"""
    if isinstance(v, float):
        return float.__float__(v)
    t = type(v)
    if getattr(t, "__float__", None) is not None:
        x = t.__float__(v)
        if not isinstance(x, float):
            raise TypeError("__float__ returned non-float")
        return float.__float__(x)
    if getattr(t, "__index__", None) is not None:
        return float(operator.index(v))
    raise TypeError("must be real number")


def _float(prop, v):
    try:
        x = _double(v)
    except Exception:  # noqa: BLE001
        x = None
    if x is None:
        raise TypeError(f"{_OP_PREFIX} {_OP_ID}.{prop} expected a float type, not {_cut(_tp_name(v))}")
    return x


def _bool(prop, v):
    try:
        b = operator.index(v)
    except Exception:  # noqa: BLE001
        b = None
    if b not in (0, 1):
        raise TypeError(f"{_OP_PREFIX} {_OP_ID}.{prop} expected True/False or 0/1, not {_cut(_tp_name(v))}")
    return bool(b)


def _spiral_args(radius, dif_z, turns, direction, handle_type, closed):
    """create_spiral's arguments as curve.spirals' properties held them (module comment above)"""
    direction = _enum("spiral_direction", direction, _DIRECTIONS)
    turns = _int("turns", turns)
    radius = _float("radius", radius)
    dif_z = _float("dif_z", dif_z)
    closed = _bool("use_cyclic_u", closed)
    handle_type = _enum("handleType", handle_type, _HANDLE_TYPES)
    return radius, dif_z, turns, direction, handle_type, closed


# ------------------------------------------------------------------ the curve objects
def _f32(v):
    """v as a 32-bit float property stores it"""
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def _own_curve_object(name, fill, cyclic):
    """A new 3-D curve object holding one Bezier spline, linked into the view layer's active collection, the only
    selected object and the active one, at the world origin.  fill(spline) writes the spline's points."""
    cu = bpy.data.curves.new(name, type="CURVE")
    sp = cu.splines.new("BEZIER")
    fill(sp)
    sp.use_cyclic_u = cyclic
    sp.use_endpoint_u = True
    sp.order_u = 4
    cu.dimensions = "3D"
    cu.use_path = True
    cu.fill_mode = "FULL"
    layer = bpy.context.view_layer
    col = layer.active_layer_collection.collection if layer.active_layer_collection else bpy.context.scene.collection
    for o in layer.objects:
        o.select_set(False)
    ob = bpy.data.objects.new(name, cu)
    col.objects.link(ob)
    ob.select_set(True)
    layer.objects.active = ob
    return ob


def _own_spiral(radius, dif_z, turns, direction, handle_type, closed=False, steps=12):
    """The constant-radius spiral curve object of gf.spiral: `steps` points a turn, the first at (radius, 0, 0), the
    rise spread evenly over the steps after it.  The radius and rise are 32-bit float values (as the 1.0.1 route read
    them back from its operator's properties) and the angle and height accumulate step by step, so the points -- and
    with them the number of points the last turn ends with -- are the ones the 1.0.1 meshes were made with.  As on
    that route, the spline holds the first 1 + int(3 n x 0.33) of the n points: all of them up to 100 points (8
    turns), one or more fewer beyond."""
    radius, dif_z, turns, direction, handle_type, closed = _spiral_args(radius, dif_z, turns, direction, handle_type,
                                                                        closed)
    turns = min(max(turns, 1), 1000)
    radius = _f32(min(max(float(radius), 0.0), 100.0))
    dif_z = _f32(min(max(float(dif_z), -10.0), 100.0))
    n = steps * turns
    max_phi = pi * (360 * turns) / 180
    step_phi = max_phi / n
    if direction == "CLOCKWISE":
        step_phi, max_phi = -step_phi, -max_phi
    step_z = dif_z * turns / (n - 1)
    co = [(radius, 0.0, 0.0)]
    phi = z = 0.0
    while abs(phi) <= abs(max_phi):
        phi += step_phi
        z += step_z
        co.append((radius * math.cos(phi), radius * math.sin(phi), z))

    keep = 1 + int(3 * len(co) * 0.33)

    def fill(sp):
        sp.bezier_points.add(keep - 1)
        sp.bezier_points.foreach_set("co", [c for p in co[:keep] for c in p])
        for bp in sp.bezier_points:
            bp.handle_right_type = handle_type
            bp.handle_left_type = handle_type
    return _own_curve_object("Spiral", fill, cyclic=closed)


def _own_circle(radius):
    """The circle curve object gf.lathe of a curve object revolves along: four points at the quarter angles,
    (cos, sin) x radius counter-clockwise from (radius, 0, 0), each with free handles on its tangent at
    4/3 tan(pi/8) x radius -- the usual cubic Bezier quarter circles."""
    q = radians(360) / 4
    co = [(math.cos(q * j) * radius, math.sin(q * j) * radius, 0.0) for j in range(4)]
    k = 4 / 3 * math.tan(q / 4) * radius

    def fill(sp):
        sp.bezier_points.add(3)
        sp.bezier_points.foreach_set("co", [c for p in co for c in p])
        pts = list(sp.bezier_points)
        for bp in pts:
            bp.handle_right_type = "FREE"
            bp.handle_left_type = "FREE"
        for j, bp in enumerate(pts):
            nx = pts[(j + 1) % 4]
            t1 = Vector((-bp.co.y, bp.co.x, 0))
            t1.normalize()
            t2 = Vector((-nx.co.y, nx.co.x, 0))
            t2.normalize()
            bp.handle_right = Vector((bp.co.x, bp.co.y, 0)) + t1 * k
            nx.handle_left = Vector((nx.co.x, nx.co.y, 0)) - t2 * k
    return _own_curve_object("Circle", fill, cyclic=True)
