"""GeoFunc (`gf`): the project's functional geometry language (docs/spec.md).

Package layout (selected modules):
    registry.py   single signature registry (spec section 10; stdlib only)
    runtime.py    the gf front end: the namespace a program runs with (profile gf-1)
    units.py      radians -> v0 degrees snap shared by gf_ns and its tests (stdlib)
    edge_ops.py   native fillet / chamfer / selectors
    gn_v0/        generated GN bindings

Import rule: modules here run under Blender's bundled Python; at module level they import only
stdlib, bpy, bmesh, mathutils, numpy and the package's own core (_core).  This __init__ imports nothing,
so `import geofunc_rt.registry` works in any interpreter.
"""
