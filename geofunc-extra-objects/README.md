# geofunc-extra-objects

Blender's former "Extra Objects" curve add-on (`add_curve_extra_objects`, bl_info version 0.1.5, unmodified), packaged
for the [GeoFunc](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/) runtime.  **GPL-2.0-or-later** (one file MIT): see
[NOTICE](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc-extra-objects/NOTICE) and
[LICENSE](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc-extra-objects/LICENSE).

GeoFunc (`pip install geofunc`, Apache-2.0) runs programs in an external Blender 5.0.1.  Two routes of its language use
this add-on's operators (`curve.simple`, `curve.spirals`): `gf.spiral(...)` and `gf.lathe(<a curve object>)`.  GeoFunc
carries no GPL file, so those two routes need this optional distribution:

```bash
pip install geofunc geofunc-extra-objects
geofunc doctor                                     # "curve add-on: geofunc-extra-objects 1.0.1 ... verified"
```

geofunc looks for the add-on in this order: the `extra_objects=` argument (`--extra-objects DIR` on the command line),
the environment variable `GEOFUNC_EXTRA_OBJECTS`, the installed distribution `geofunc-extra-objects`.  It verifies the
files against `MANIFEST.json` (the tree hash the reference meshes were built with) and gives the directory to its
Blender workers, which register the add-on the first time a program needs it.  Without it, `gf.spiral` and
`gf.lathe(<curve object>)` fail with `refuse:<word>(extra_objects)` and an error naming this distribution; every other
program runs as before.

```python
import geofunc_extra_objects as X
X.root()      # the directory that holds add_curve_extra_objects/
X.verify()    # {'ok': True, 'files': 11, 'tree_sha256': '274e3a3c...', ...}
```

Nothing here imports `bpy`: the add-on runs inside Blender only.  Tests (from the source distribution):
`python tests/run.py` (standard library).
