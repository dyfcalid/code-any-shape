# Changelog

## 1.0.2 (2026-12-19)

One package is all GeoFunc needs.  The two routes that ran Blender's former "Extra Objects" curve add-on --
`gf.spiral` and `gf.lathe` of a curve object -- take their curve objects from geofunc's own code
(`_runtime/geofunc_rt/curve_objects.py`, Apache-2.0), a functional reimplementation written with reference to the
add-on's source (NOTICE 2f): the same control points, handles, handle types and curve settings as the add-on made.
The language, the profile `gf-1` and the vocabulary registry are unchanged.  Every program outside the tolerance class
(a multi-section bridge `gf.loft`, `docs/spec.md` 12.3) gives the same `h_geo` on 1.0.2 as on 1.0.1; a program of the
class stays within the class's measured variation (12.3), and 15 of its programs that 1.0.1 reproduces exactly are
shifted on 1.0.2 -- 14 within `tol_equal_tris`, one by 1.9e-6 of its diagonal (`_runtime/CHANGES.json`).  The replay
is recorded there: of 7,345 programs that call `gf.spiral`, or `gf.lathe` and `gf.bezier`, the 5,947 outside the class
are all `h_geo`-equal (4,849 of them take the changed routes); of the 1,398 in the class, the 15 on the changed routes
that differ in some run stay within `tol_equal_tris`.  The separate distribution `geofunc-extra-objects`
(GPL-2.0-or-later) is no longer used; its release 1.0.2 marks it deprecated.

What a program or a caller can see:

- `gf.spiral` and `gf.lathe(<curve object>)` run without the add-on: a program that 1.0.1 refused with
  `refuse:<word>(extra_objects)` because the add-on was not installed now runs.  Their arguments behave as on 1.0.1
  with the add-on, errors included: an unknown or non-string `direction`, or a `turns` that is not a whole number, is
  the same `TypeError` with the same message, a `turns` outside the 32-bit integers the same `ValueError`.
- The bpy_lib functions that ran the add-on's operators and that no program of the language reaches refuse with
  `refuse:<word>(curve_addon)`.
- The runtime hash changed, so `run_many` refuses to resume an output directory written by 1.0.1 (as for any other
  runtime): give it a new directory.
- The status record's `gf_rt` no longer has `addon_calls`; `runtime.json` no longer has `extra_objects`;
  `geofunc doctor`'s report no longer has the `extra_objects` key and no longer looks for the add-on.
- `extra_objects=` (of `geofunc.run`, `geofunc.run_many`, `geofunc.doctor`), the command-line options
  `--extra-objects` / `--no-extra-objects` and `$GEOFUNC_EXTRA_OBJECTS` are accepted and ignored.  The runner
  (`_runtime/geofunc_run.py`) accepts `--extra-objects DIR` and ignores it (1.0.1 exited with status 2 when DIR did not
  hold the add-on).
- `geofunc.ExtraObjectsError` remains importable and is never raised.  The module `geofunc.extra` is deprecated: it
  still imports, and after `import geofunc` it is available as `geofunc.extra` as in 1.0.1 (imported on first access);
  it issues a `DeprecationWarning` when it is first used, its `find()` returns `None` and its `report()` says no add-on
  is used.
- The specification states `gf.spiral`'s construction (8.2: the clamps, the point count, the truncation from 9 turns
  on, the argument errors) and the circle of `gf.lathe(<curve object>)` (8.3).  12.3 states the tolerance class's
  measured variation -- a few large lofts vary beyond `tol_equal_tris`, even between two runs of 1.0.1 -- and requires
  `tol_equal_tris` for the conformance suite's tolerance-class cases (for every other program of the class it is a
  SHOULD).  The reference runtime stays geofunc 1.0.1's (13.2).

## 1.0.1 (2026-12-07) -- the first public release

GeoFunc, a functional geometry language: a program is a short Python function over `gf` that builds a mesh, run in an
external Blender 5.0.1 through `geofunc.run` / `geofunc.run_many` or the command `geofunc run` (with `geofunc doctor`,
`geofunc words` and `geofunc version`).  The optional distribution `geofunc-extra-objects` holds the curve add-on that
`gf.spiral` and `gf.lathe(<curve object>)` use.

Known limits: Linux x86-64 only; no in-process backend (`geofunc.session()` raises `NotImplementedError`); a
`gf.loft` on the bridge route with `cuts > 0` and three or more sections reproduces within the comparator's float
tolerance rather than bit for bit (docs/execution.md, section 8).
