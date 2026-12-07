# Changelog

## 1.0.1 (2026-12-07) -- the first public release

GeoFunc, a functional geometry language: a program is a short Python function over `gf` that builds a mesh, run in an
external Blender 5.0.1 through `geofunc.run` / `geofunc.run_many` or the command `geofunc run` (with `geofunc doctor`,
`geofunc words` and `geofunc version`).  The optional distribution `geofunc-extra-objects` holds the curve add-on that
`gf.spiral` and `gf.lathe(<curve object>)` use.

Known limits: Linux x86-64 only; no in-process backend (`geofunc.session()` raises `NotImplementedError`); a
`gf.loft` on the bridge route with `cuts > 0` and three or more sections reproduces within the comparator's float
tolerance rather than bit for bit (docs/execution.md, section 8).
