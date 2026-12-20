# geofunc

**GeoFunc is a functional geometry language: a short Python program over the namespace `gf`
that builds a mesh.** A program says how a shape is made (profiles, solids, booleans, holes,
fillets, sweeps, arrays), not where its vertices are. This package runs GeoFunc programs: it hands
them to Blender 5.0.1, single-threaded and sandboxed, and returns a GLB and a status record.
Runs are made to be reproducible -- one Blender version, one thread, a seed that belongs to the
sample, a reset before every program -- and contained: a program can write and read only its own
directory, open no socket, start no process and signal no other process.

**Status: 1.0** (`geofunc.__version__`). A change a program can observe comes with a new version
and is listed in the [change log](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/CHANGELOG.md). Linux
x86-64 only.

## Install

```bash
pip install geofunc                  # Python >= 3.11; no Python dependencies
```

geofunc runs programs in an external Blender that you install separately: the official
**Blender 5.0.1** for Linux x64 (`blender-5.0.1-linux-x64.tar.xz` from download.blender.org,
sha256 `8019580ee1b7262e505f4196a00237ccf743c88d205b38d34201510676e60b09`). Any other version is
refused, with the reason: another Blender builds other meshes. Tell geofunc where it is with the
environment variable `GEOFUNC_BLENDER` (or `--blender` / `blender=`, or `blender` on `PATH`) and
check the installation:

```bash
export GEOFUNC_BLENDER=/opt/blender-5.0.1-linux-x64/blender
geofunc doctor
```

`geofunc doctor` verifies the runtime payload against its manifest and its baseline, checks the
fonts, the sandbox and the Blender binary, and runs one small program end to end. It exits non-zero
when programs cannot run here.

Nothing else needs installing. geofunc 1.0.1 ran two routes -- `gf.spiral` and `gf.lathe` of a
curve object -- through Blender's former "Extra Objects" curve add-on, shipped separately as
`geofunc-extra-objects`. Since 1.0.2 geofunc makes those curve objects itself -- its own Apache-2.0
code, written with reference to the add-on's source
([NOTICE](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/NOTICE) 2f) -- with the same
points, and the separate distribution is no longer used. Every program outside the tolerance class
of multi-section lofts (`docs/spec.md` 12.3) builds the same mesh as on 1.0.1.

## Quickstart

A program is plain text. It imports nothing, defines `geometry()` and returns the shape; lengths
are plain numbers, angles are radians. `bracket.py`:

```python
PLATE = (1, .6, .12)
BOSS = (.18, .3)

def geometry():
    plate = gf.box(PLATE, at=(0, 0, PLATE[2] / 2))
    boss = gf.cylinder(BOSS[0], BOSS[1], at=(0, 0, BOSS[1] / 2), segments=48)
    body = gf.union([plate, boss])
    body = gf.hole(body, .2, at=(0, 0, BOSS[1]))
    corners = [(x, y, PLATE[2]) for x in (-.38, .38) for y in (-.18, .18)]
    return gf.hole(body, .08, at=corners, cbore=(.14, .03))
```

Run it from Python:

```python
import geofunc

status = geofunc.run("bracket.py", "bracket.glb")
# {'id': 'bracket', 'ok': True, 'n_verts': 1322, 'n_faces': ..., 'n_objects': 1, 'export': 'result',
#  'dt': 1.57, 'threads': 1, 'gf_profile': 'gf-1', 'gf_namespace': 'strict',
#  'gf_rt': {'ops': {'box@v0': 1, 'cylinder@v0': 1, 'union@v0': 1, 'hole@v2': 2}, 'events': {}, ...},
#  'gf_deg': {}, 'gf_reset': 'rt_base', 'seed_literal': 297922272, 'glb': '/.../bracket.glb'}

results = geofunc.run_many(
    [{"id": "a", "code": "a.py"}, {"id": "b", "text": text, "seed_key": "sample-17"}],
    "out/", workers=8, timeout=600)
# {'a': {...}, 'b': {...}}; out/glb/a.glb, out/glb/b.glb, out/status.jsonl, out/runtime.json
```

or from the shell:

```bash
geofunc run bracket.py -o bracket.glb             # exit 0 only if the program ran and the GLB is there
geofunc run bracket.py -o bracket.glb --json      # the status record
geofunc run pred.py -o pred.glb --permissive      # the permissive program namespace (model predictions)
geofunc words                                      # the vocabulary, with signatures
geofunc version                                    # versions and hashes
```

A program's names are `gf`, `math`, `np`, `random`, `itertools`, `mathutils`, `Vector`, `Matrix`,
`Euler` and (inside `gf.island` functions) `bmesh` -- and, by default, nothing else. `geofunc words`
prints the vocabulary: 88 words, 9 texture kinds, 16 selectors.

## Documentation

- [The language specification](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/docs/spec.md): programs, the
  execution contract, values, every word, selections, booleans / holes / position lists, pinned
  modifiers, determinism and the tolerance class, versions, conformance levels.
- [The word reference](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/docs/api.md): every word with its
  signature and one line of semantics, from the vocabulary registry -- the page to put in a prompt.
- [How a program is run](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/docs/execution.md): the run contract --
  the Blender process, the reset before every program, the seed rule, the result and its GLB, the
  status record, the sandbox, resuming.
- [The conformance suite](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/tests/conformance/): 310 programs, one
  or more per word, texture kind and selector, with golden records.

## The Python API

| | |
|---|---|
| `geofunc.run(program, out, *, seed_key=None, seed=None, blender=None, timeout=600, mem_gb=16, sandbox=True, strict=True, allow_reads=False, read_paths=None, mode="exec")` | one program (a file or its text) to one GLB, in a Blender process and a directory of its own; returns its status record |
| `geofunc.run_many(items, out_dir, *, workers=8, timeout=600, mem_gb=16, blender=None, sandbox=True, log=None, per_worker=None, idle_limit=None, strict=True, isolate=False, allow_reads=False, read_paths=None, mode="exec")` | many programs on a pool of Blender workers -- or, `isolate=True`, each in a process and a directory of its own (programs nobody reviewed: model predictions, evaluation); returns `{id: status record}` and writes `out_dir/glb/<id>.glb`; a second call with the same directory runs only what has no result yet; `per_worker` = programs per Blender process (150); `idle_limit` = how many workers in a row may end without claiming a program before the run stops (default max(8, 2 * workers)); `strict` = the program namespace; `allow_reads` / `read_paths` = the read allow-list's opt-out / more readable directories; `mode` = `exec` or `audit` (every program run as in `exec`, then its booleans measured) |
| `geofunc.words()` | the vocabulary: name, signature, return type, one line of semantics per word |
| `geofunc.doctor(blender=None, run=True)` | the report of `geofunc doctor` as a dict |
| `geofunc.find_blender(blender=None)` | the Blender 5.0.1 binary that will be used, or an exception that says why not |
| `geofunc.seed_for(key)` | the seed of a sample key |
| `geofunc.__version__`, `LANGUAGE`, `PROFILE`, `REGISTRY_VERSION` | the package version, `"gf4"`, `"gf-1"`, the vocabulary registry's version |
| `geofunc.runtime_sha256(base=None)`, `geofunc.fingerprint()` | the hash of the code Blender loads, its data files included (`base`: another payload directory); a digest of this package's Python source |

`extra_objects=` (of `run`, `run_many`, `doctor`) and the options `--extra-objects` / `--no-extra-objects` are
still accepted, for code written for 1.0.1, and ignored; `geofunc.ExtraObjectsError` still imports, and so does the
deprecated module `geofunc.extra` (its `find()` returns `None`).

A status record has `ok`; for a program that ran `dt`, `threads`, `gf_profile`, `gf_namespace`,
`gf_seccomp` (the system-call filter and who installed it), `gf_rt` (runtime statistics and
events), `gf_deg` (the events by class: noop / degraded / labels / info), `n_faces`, `export` and
`seed_literal`; when ok `n_verts`, `n_objects` and `glb`; when not, `error`, `traceback` for an
exception, and `note` when the language refused the program rather than approximate it.

### The program namespace

By default (`strict=True`) a program's globals hold the language's names and nothing else. A
program that reads another name (`bpy`, `numpy`, `functools` ...) fails with `NameError`.
`strict=False` (`--permissive`) gives a program every name the runtime's prelude binds, kept for
evaluating model predictions. A program that reads only the language's names gets the same mesh
under both.

### Seeds

A program that draws random numbers draws them from a seed that belongs to the *sample*, not to
the text: `seed_key="chair_012"` seeds with `geofunc.seed_for("chair_012")`, `seed=7` seeds with 7.
`run` takes the program file's stem as the seed key when neither is given (a program passed as
text needs one of the two); `run_many` takes the item's id. No program ever runs on a default
seed.

### The sandbox

Programs are code you may not have written. Every worker is started through a launcher that,
before Blender starts, caps its memory and file size, confines its writes with Landlock to its own
directories and the device files it needs, restricts its reads to its own directories, Blender's
installation, the runtime and the system directories, and installs a seccomp filter: no
truncation, no change of a file's mode, owner, times or extended attributes, no socket, no new
process, no signal or scheduling change aimed at another process (Linux 5.13 or later, x86-64;
`geofunc doctor` runs a self-test of every layer). For programs nobody reviewed -- model
predictions -- use `isolate=True` (`geofunc run` always does). `allow_reads=True` /
`--allow-reads` lifts the read restriction; `read_paths=` / `--read-path` /
`$GEOFUNC_READ_PATHS` add readable directories (a Blender started through a wrapper script needs
what the wrapper reads). `sandbox=False` / `--no-sandbox` turns every layer off, with a warning,
for a platform without Landlock or seccomp and programs you trust.

## What is in the package

- The runtime, as the package's own source (`geofunc/_runtime`): the runner, the worker, the
  runtime package `geofunc_rt`, the vocabulary registry, the fonts of `gf.text` and the licence
  texts. `_runtime/MANIFEST.json` holds the sha256 of every file, checked before every run;
  `_runtime/CHANGES.json` records the payload's baseline (1.0.1) and every change since, which
  `geofunc doctor` checks.
- The host package `geofunc`: the launcher, the sandbox, the Blender locator, the CLI and the
  Python API above.

## Known limits

- No in-process backend: `geofunc.session()` is declared and raises `NotImplementedError`.
  Programs run in a Blender binary you install.
- A `gf.loft` on the bridge route with `cuts > 0` and three or more sections is reproducible
  only approximately, not bit for bit: Blender 5.0.1 fills the rings between the sections in an
  order set by memory addresses, so its float digits depend on what the process allocated before,
  in a fresh process too. Most variants of such a program have the same triangle count and lie
  within `tol_equal_tris` of each other; some large lofts vary further -- in the replay of 1.0.2's
  change log, 13 of the 1,398 programs of this class, of 20,000 to 400,000 triangles, by up to
  4e-5 of the diagonal and 192 triangles. A runtime must reproduce the conformance suite's cases
  of this class within `tol_equal_tris` and should reproduce every other program of the class
  within it ([spec](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/docs/spec.md) 12.3;
  [execution.md](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/docs/execution.md), section 8).
- The runtime's modules form one private package, `geofunc_rt`: data of this package that only a
  worker imports, not an importable API; the name is reserved.
- Tested on Linux x86-64 only.

## Tests

From a source checkout or the source distribution:

```bash
python tests/run.py                                  # standard library only; Blender tests skipped
GEOFUNC_BLENDER=/path/to/blender python tests/run.py # also runs programs and compares golden digests
GEOFUNC_BLENDER=/path/to/blender python tests/conformance/run_conformance.py --tiers core,reserved,informative
```

The golden digests are order-independent triangle hashes (sorted distinct vertex positions and
sorted oriented triangles) recorded with the reference runtime; this runtime must give the same
triangles. Every program the tests run was written for the tests.

## Licence

geofunc's own code is Apache-2.0 ([LICENSE](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/LICENSE)). The
runtime payload also carries third-party parts under their own licences -- BSD-3-Clause (the core
copied from procfunc 0.35.1 and the node bindings generated from it), MIT (MeshCoder's bpy_lib),
Apache-2.0, OFL-1.1 and Bitstream Vera (the fonts of `gf.text`); [NOTICE](https://github.com/dyfcalid/code-any-shape/blob/main/geofunc/NOTICE)
lists every part. The package carries no GPL file and needs none (geofunc 1.0.1 used the separate
distribution `geofunc-extra-objects`, GPL-2.0-or-later, for two routes); Blender itself is not
included.
