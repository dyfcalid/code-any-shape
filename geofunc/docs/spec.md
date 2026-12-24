# GeoFunc Language Specification

**GeoFunc 1.1** -- spelling `gf4`, vocabulary registry `1.0`, two profiles over the same words: **`gf-1`**, on Blender
5.0.1 (the default runtime; GeoFunc 1.0's profile, unchanged), and **`gf-1-bpy52`**, on Blender 5.2.6 as the `bpy`
module (new in this edition; section 15.2). Under `gf-1` this edition describes the semantics of the reference runtime
carried by geofunc **1.0.1**, as GeoFunc 1.0 did; geofunc 1.0.2 and 1.1.0 carry other runtimes of that profile (13.2).
Under `gf-1-bpy52` it describes the reference runtime carried by geofunc **1.1.0**. A change a program can observe comes
with a new version of geofunc and is listed in its change log. The licence of this document and of geofunc's own code
is Apache-2.0.

The tables of Appendix A and the values this document quotes from the runtime -- signatures, defaults, registry and
runtime constants -- are those of the registry and the runtime of geofunc 1.1.0 (the same as 1.0.1's). `docs/api.md`
is the prompt-sized word reference taken from the same registry.

## Contents

1. Scope and conformance language
2. Overview
3. Programs
4. Execution contract
5. Coordinates, units, numbers
6. Values
7. Common conventions
8. Vocabulary
9. Selections and labels
10. Booleans, holes, assemblies and position lists
11. Modifiers and their pinned inputs
12. Determinism and reproducibility
13. Versions and profiles
14. Conformance
15. The normative Blenders
Appendix A. Tables

---

## 1. Scope and conformance language

This document defines GeoFunc: a language of short Python programs over a namespace `gf` whose words build a
triangle mesh, and the contract under which a program is executed. It is meant to be precise enough that an
independent runtime can be built and checked against the conformance suite (section 14).

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be read as in RFC 2119. Text marked *Note* is
informative.

Two subjects conform:

* a **program** (a text) conforms when it satisfies section 3;
* a **runtime** conforms when it executes conforming programs as sections 4 to 12 require, which the conformance
  suite tests (section 14).

The geometry a word builds is defined by the **normative Blender of the profile** a runtime executes (section 15):
**Blender 5.0.1** under `gf-1`, Blender 5.2.6 (the `bpy` module) under `gf-1-bpy52`. Where this document says a word is
a Blender operation with given inputs, the result is the result of that operation in that Blender with every other
input at the value this document pins (section 11) -- Blender 5.0.1's values, under both profiles (15.2) --, not at
whatever value another Blender version has. Where this
document and the reference runtime disagree, the disagreement is a defect of one of them; the reference runtime's
behaviour, as recorded in the conformance suite's golden file, is authoritative until the defect is resolved.

Notation: `gf.word(a, b, *, k=v)` -- parameters before `*` are positional, after it keyword options; `x` is a value;
`p` a point; `(x, y)` a 2-D point; `(x, y, z)` a 3-D point. Angles are in radians unless a parameter says otherwise.
"Float32" is IEEE-754 binary32, in which Blender stores geometry.

## 2. Overview

A GeoFunc program is a Python module that defines one function `geometry()`. The function calls words of the
namespace `gf` -- `gf.box`, `gf.solid`, `gf.cut`, `gf.fillet` ... -- and returns the shape. A runtime executes the
text inside its profile's Blender (Blender 5.0.1 under `gf-1`), realises the returned value as one mesh, and writes it
as a binary glTF file (GLB) together
with a status record.

```python
def geometry():
    plate = gf.box((1, .6, .1), at=(0, 0, .05))
    return gf.hole(plate, .12, at=[(-.35, -.2, .1), (.35, -.2, .1), (-.35, .2, .1), (.35, .2, .1)])
```

Most words return *lazy values*: descriptions of geometry (Blender geometry-node graphs, curve objects, or meshes
built by an operation) that are evaluated when the program's result is realised. *Immediate* words (`gf.bounds`,
`gf.count`, `gf.parts`, `gf.vertices`, `gf.raycast`, `gf.distance2d`, `gf.loops2d`, `gf.island(..., read=True)`)
evaluate their input when called and return Python values.

## 3. Programs

### 3.1 Form

A program is UTF-8 Python 3.11 source. A conforming program:

1. defines exactly one top-level function `geometry` that takes no argument, carries no decorator and is the last
   top-level statement;
2. before it, binds only module-level constants and helper functions (helpers are pure functions of their
   arguments and module constants; they do not share a name with a word);
3. contains no `import` statement, no `class`, and no annotations except on `@gf.gn.fn` helpers (layer L1);
4. reads only the free names of section 3.2, the builtins of its layer (section 3.4) and the names it binds;
5. never reaches `gf` other than as the root of an attribute `gf.<name>` (no alias, no argument, no `getattr`, no
   dunder), and uses no dynamic evaluation (`eval`, `exec`, `compile`, `__import__`, `globals`, `locals`, `vars`,
   `getattr` / `setattr` / `delattr`, `open`, `input`, `breakpoint`);
6. returns from `geometry()` a value of type `Mesh` or `Group` (section 6).

The runtime receives a program as a *program file*: the text, followed by one line written by the host,

```
# geofunc-seed: <integer>
```

whose integer is the seed of section 4.4. A program file without this line is refused (`GeofuncSeedMissing`).

### 3.2 Names

A program's free names are exactly:

`gf`, `math`, `np`, `random`, `itertools`, `mathutils`, `Vector`, `Matrix`, `Euler`, `bmesh`

| name | is |
|---|---|
| `gf` | the vocabulary namespace (read-only: assigning an attribute raises `AttributeError`) |
| `math`, `random`, `itertools` | the Python standard-library modules |
| `np` | NumPy (the version Blender 5.0.1 bundles: 1.26.4; under `gf-1-bpy52` NumPy 2.5.5, 15.2) |
| `mathutils`, `Vector`, `Matrix`, `Euler` | Blender's `mathutils` and three of its classes |
| `bmesh` | Blender's `bmesh` module, for use inside a function passed to `gf.island` only |

plus `True`, `False`, `None` and Python's builtins.

A runtime offers two program namespaces:

* **strict** (the default): a program's globals hold exactly these names (and the module's dunders); reading any
  other unbound name raises `NameError`.
* **permissive**: implementation-defined further names may be bound. It exists to evaluate texts that are not
  conforming programs (model predictions); a conforming program gives the same result in both.

Neither namespace stops a text from executing an `import` statement; containing what a program can do is the
sandbox's task (section 4.7).

`mathutils` is available as a value library. Its random functions (`mathutils.noise.random*`,
`mathutils.noise.seed_set`), `mathutils.interpolate`, and -- outside an island function -- `mathutils.bvhtree` and
`mathutils.kdtree` are not used by conforming programs.

### 3.3 The entry

After the module has run, the runtime evaluates the entry when

* the module bound no global whose name ends in `_result`, and bound `geometry`;
* the module contains exactly one top-level `def geometry`, and no other top-level statement contains `asset_result`
  as a name expression (Python's `ast.Name`: a read, an assignment, a `for`, `with` or comprehension target, a
  `del`) at any depth -- a helper's local, a comprehension's variable, a module-level name;
* its text contains `gf.`: `gf` and `.` side by side, `gf` not preceded by a letter, a digit or `_` (a test of the
  text as written, comments and strings included: a text whose every word is written `gf .box`, or `gf` at the end
  of a line and `.box` on the next, does not pass it).

Then `geometry()` is evaluated as a geometry-node function and its value is realised as one mesh object (the *result
object*). *Basis:* the reference runtime's `gf_exec.finish_program` (the `_result` globals, `geometry`, the regular
expression `\bgf\.`) and `gf_spell.entry_mode` (one `def geometry`, `asset_result`). *Note:* without the entry a
program builds no result object: the reference runtime ends its run `empty-geometry` or with an error.

A text that names `bpy` anywhere, or `bmesh` outside a function used only as the function argument of
`gf.island`, is not a conforming program. *Note:* the reference runtime runs such a text -- and one that reads an
attribute named `to_mesh_object`, `to_mesh_object_with_attributes`, `to_objects_multi` or `to_curve_object` -- under
a fallback entry that calls `geometry()` without realising its value (`gf_spell.entry_mode`; `exec_reset.entry_mode`
exempts the island function), so the run ends `empty-geometry` (or with the program's own error).

**The prelude.** The reference runtime runs every text after the program prelude that binds the names of 3.2
(the prelude check of `gf_ns`).

### 3.4 Layers

A program's layer is the highest construct it uses; the layer names what a text may contain.

| layer | adds |
|---|---|
| L0 | the words of sections 8.1 - 8.9, `gf.sel`, `math`, `itertools`, `mathutils` value operations; builtins `abs all any bool dict divmod enumerate filter float int isinstance len list map max min pow range reversed round set sorted str sum tuple zip` |
| L1 | `gf.gn` and `@gf.gn.fn` helpers, `gf.tex`, `gf.deform`, `gf.noise`, `gf.place(matrix=)`; annotations on `@gf.gn.fn` helpers |
| L2a | NumPy computation (`np`), `random`, `gf.vertices`, `gf.with_vertices`, `gf.raycast`, `while` loops |
| L2b | `gf.island` (with `bmesh` inside its function), `gf.modify` |

Python statements available at every layer: assignment (plain and augmented), `if` / `else`, `for`, `return`,
`break`, `continue`, `pass`, `del`, function definitions, `lambda`, comprehensions, f-strings, subscripts and slices,
starred arguments, the arithmetic, comparison, boolean and bitwise operators.

### 3.5 Reading a program

A runtime reads a program through its syntax tree and the values the program computes, apart from the text tests of
3.3 (the entry's `gf.`) and 9.1 (labelled programs). A conforming program's result MUST NOT depend
on

* its layout: the line breaks and indentation inside brackets, the spaces between tokens, blank lines -- provided
  `gf.` stays written together where the entry test of 3.3 needs it (Python's own printer never splits it);
* the names of the variables it binds by assignment, `for` or a comprehension: renaming such a variable
  consistently throughout its scope, to a name the program does not otherwise use, gives the same result, unless the
  old or the new name is `geometry`, `asset_result` outside the definition of `geometry` (in a helper, a
  comprehension or at module level: 3.3), a module-level name that ends in `_result` (3.3), `bpy`, a name of 3.2, a
  builtin, a dunder (`__name__`) or a name that begins with `_gf` (the runtime's own globals). The names of
  parameters, functions and classes are not covered;
* bindings that only hold a value: a statement binding a constant value (a literal, a display of literals,
  arithmetic of literals that raises nothing) to a name the program never reads can be dropped, and a value bound to
  a name that only the next `return` reads can be returned at once (`b = e` then `return b` -> `return e`) -- the
  name again none the runtime reads: not `bpy`, a name of 3.2, a dunder, `_gf...`, `asset_result` outside `geometry`
  or a module-level name ending in `_result`;
* the entry's wrapper: when `geometry()` only returns the call of a helper that takes no parameter, carries no
  decorator, is used nowhere else, whose name does not end in `_result` and whose body does not contain the name
  `asset_result`, the helper itself can be the program's `geometry`.

A runtime calls `geometry()` (3.3) and the functions a program passes to a word (a field, selector or island
function, an `@gf.gn.fn` helper, the function given as a tube's radius), and no other function of the program.
*Basis:* CPython compiles the syntax tree, so layout reaches no value and a variable's name reaches only what reads
it by name; the reference runtime's text tests are `gf_exec.finish_program` and `gf_spell.entry_mode` (3.3, through
`exec_reset.entry_mode`) and `runtime.edge_twin_reasons`
(9.1). Conformance cases: `eq.layout`, `eq.names_a` / `eq.names_b`, `eq.dead_literal`, `eq.return_name`,
`eq.entry_helper`, `eq.text_sel_a` / `eq.text_sel_b`. *Note:* the reference runtime puts a line `gf = _gf_prelude.begin(...)` before a text that reads `gf` and, when 3.3's
`geometry` / `asset_result` test passes, a line `_gf_prelude.entry(...)` after it, and keeps `_gf_prelude` among the
program's globals; Python takes a function's builtins from the module's `__builtins__`; a global ending in `_result`,
or the name `asset_result` outside `geometry`, switches the entry off (3.3) -- hence the exclusions.

## 4. Execution contract

### 4.1 The process

A runtime executes programs in its profile's normative Blender (section 15: **Blender 5.0.1** under `gf-1`) started
as

```
blender -b --factory-startup -t 1 --python <runner> -- <arguments>
```

(Under `gf-1-bpy52`, Blender 5.2.6 as the `bpy` module has no command line: the reference runtime starts the module's
Python with the payload's `bpy_blender.py`, which reads these options and keeps their meaning; 15.2.)

* `-b`: no window. `--factory-startup`: no user preferences, start-up file or add-ons; the scene every program
  starts from is Blender's factory scene.
* `-t 1`: one thread. Element order and float rounding of several operations depend on the thread count; a worker
  started with any other thread count MUST NOT run programs. The OpenMP, OpenBLAS and MKL thread pools are set to 1.
* The environment is cleared except `HOME` (an empty directory), `PATH=/usr/bin:/bin`, `TMPDIR`, the thread
  variables and `USER`, which MUST be set (Blender reads it at start-up; its absence was measured to move a vertex).
  Under `gf-1-bpy52` the process also holds `LD_PRELOAD` (TBB's malloc proxy), `PYTHONHASHSEED=0`, `GEOFUNC_CPU` (the
  CPU it is bound to) and `GEOFUNC_BPY_REEXEC` (15.2). The runner removes every `PYTHON*` variable from what a
  program sees, `PYTHONHASHSEED` among them (its effect stays); the other three stay visible.
* The import path holds Blender's own entries and the runtime's files. Beyond those the runtime imports only the
  standard library, Blender's `bpy`, `bmesh`, `mathutils`, its bundled NumPy and its glTF exporter. The reference
  runtime's own modules are one package, `geofunc_rt`: a program does not import it (3.1); one that does meets the
  runtime under that name.

A worker process MAY run many programs in turn (*pooled*); every program then starts from the state of 4.2. A
runtime MAY run each program in a process of its own (*isolated*); the reference runtime offers both
(`isolate=True`) and always isolates `geofunc.run`.

### 4.2 Before every program: the reset

Every program starts from the same Blender and Python state, whatever ran before it in the process:

0. Before every program but the first, the process-level Python state an earlier program could change
   is restored to its value after the first program's reset: the attributes of the modules a program can name
   (`math`, `random`, `itertools`, `numpy` and its submodules, `mathutils`, `bmesh`, `builtins`, `warnings`, the
   permissive namespace's modules), the module objects in `sys.modules`, NumPy's floating-point error, buffer and
   print state, the warnings filters, `os.environ`, the recursion limit, `sys`'s standard streams, hooks and import
   lists, the garbage collector, `umask`, the locale, resource limits, Python signal handlers and interval timers. A
   restore that changed something records the event `reset:restored` in the next program's status record. State
   that cannot be restored (a thread the program left running, a replaced C-level signal handler, a lowered hard
   resource limit) makes the reset fail (below).
1. On the first program the collections of the factory scene are remembered.
2. Every datablock of `objects`, `node_groups`, `meshes` is removed, in that order.
3. Every datablock of `curves`, `collections`, `textures`, `materials`, `images`, `lights`, `cameras`, `lattices`, `metaballs`, `particles`, `grease_pencils`, `armatures`, `actions`, `shape_keys`, `fonts`, `volumes`, `pointclouds`, `hair_curves`, `speakers`, `lightprobes` is removed (the factory scene's collections
   excepted); orphaned data are purged recursively.
4. The 3D cursor returns to the origin, the mesh select mode to vertices, the scene frame to 1.
5. The runtime's per-program state is cleared: the operation recorder and its events, the tables that tie values to
   their construction (section 6.3), the label tables (section 9), the per-program tables of the word modules.
6. On the first program the namespace `gf` is built; before every later program its table of words is restored, so
   a program cannot leave a changed `gf` to the next.

The whole reset, with the seeding of 4.4, runs before the program starts. A reset step that fails MUST NOT be
ignored: the program is not run in that process and the runtime runs it in a fresh process (the reference runtime
records `reset_retries`; repeated failures abort the run).

### 4.3 Running a program

The program file is copied into a private directory that is the current directory, `HOME` and `TMPDIR` of the run;
what a program writes relative to these lands there and is removed after the program. The text is executed as a
module named `__main__` behind the runtime's prelude (which binds the namespace of 3.2); what it prints is
discarded. Then the entry of 3.3 is evaluated.

**Result.** The result is the result object and its mesh children, or -- when no result object exists -- every
mesh object of the scene (status `export: "scene"`). A result without a face (no object, a curve, an edges-only or
points-only mesh, a one-vertex placeholder) is the failure `empty-geometry`.

**Export.** The result objects are selected and exported with Blender's glTF exporter as one binary file:
`export_scene.gltf(export_format="GLB", use_selection=True)`, every other option at the default of the profile's
Blender (5.0.1 under `gf-1`; 15.2 lists what Blender 5.2.6 changed). The
file holds triangles in world coordinates in glTF's Y-up frame (Blender's `(x, y, z)` is written `(x, z, -y)`).

**Failure.** Any exception, raised at module level or inside `geometry()`, ends that program only: its status
record says `ok: false` with the error (section 4.5). A word that cannot build its shape within its own exactness
rules raises a *refusal* (section 7.8) rather than approximating.

### 4.4 Seeds

A seed belongs to the sample, not to the text. The host derives it from the sample's *seed key*:

```
seed_for(key) = int(sha256(str(key).encode("utf-8")).hexdigest()[:8], 16)        # 0 <= seed < 2**32
```

or takes a literal integer, and writes it in the program file's seed line (3.1). Before the program runs:

```
mathutils.noise.seed_set(1);  numpy.random.seed(s);  random.seed(s)
```

with `s` the seed line's integer, calling the functions as they were when the runtime loaded (a program that
rebinds `np.random.seed` cannot change the next program's seeding). A program that seeds a generator itself draws
from its own seed from then on. Words with a `seed=` parameter (`gf.scatter`, `gf.noise`) use that literal value
and are independent of the seed line. A program MUST NOT depend on Python's `hash()` of `str` / `bytes` (randomised
per process under `gf-1`: Blender 5.0.1's Python ignores `PYTHONHASHSEED`; fixed under `gf-1-bpy52`, which starts with
`PYTHONHASHSEED=0`) nor on the iteration order of a `set` of such values.

### 4.5 The status record

Every program produces exactly one status record (a JSON object):

| field | present | meaning |
|---|---|---|
| `id` | always | the item's id |
| `ok` | always | the program ran and its GLB was written |
| `glb` | ok | the GLB's path |
| `n_verts`, `n_objects` | ok | vertices and mesh objects of the result before the export |
| `n_faces`, `export` | the result was collected | faces of the result; `result` or `scene` (4.3) |
| `dt` | the program ran | seconds from the reset to the export |
| `threads` | the program ran | Blender's thread count: 1 |
| `gf_profile` | the program ran; under `gf-1-bpy52` every record | the profile: `gf-1` or `gf-1-bpy52` (13.1) |
| `gf_bpy` | the program ran under `gf-1-bpy52` | the worker's CPU, its allocator, the UV sphere's order shim and `transform_apply`'s orientation pin (15.2) |
| `gf_namespace` | the program ran | `strict` or `permissive` |
| `gf_seccomp` | the program ran | the system-call filter in force (4.7) |
| `gf_rt` | the program ran | runtime statistics: `ops` (the operations run, as `word@version[route]` -> count), `events` (`<word>:<kind>` -> count), `events_dropped` (events past the first 500 kept), `edge_program` (section 9.1) |
| `gf_deg` | the program ran | the events counted by class (Appendix A.7) |
| `seed_literal` | the program ran | the seed of the seed line |
| `error` | not ok | the failure (below) |
| `note` | a refusal | `refuse:<word>(<reason>)` |
| `traceback` | an exception | the last 3000 characters of its traceback |

`error` is one of: the exception and its chain of causes as text (`TypeError: ...`, `SyntaxError: ...`);
`empty-geometry`; `GeofuncSeedMissing: ...`; `hang: no result within <N>s` (the host killed a program that ran
longer than its time limit); `blender-crash` (the process died inside the program); `no GLB written`.

**Events** are the runtime's account of what it did besides building the text's geometry: a word that left its input
unchanged (class `noop`, e.g. an empty selection `<word>:empty_sel`), built other geometry than its text says
(`degraded`, e.g. a fillet whose strips overlap `fillet:clamp`), did not write construction labels (`labels`), or
something informative (`info`, e.g. `thicken:replay_mc_sweep`, `torus:at_list`, `reset:restored`). The class of every
event key is listed in Appendix A.7; a key not listed is `unclassified`.

### 4.6 Host-side protocol

*Informative.* The reference host (`geofunc.run`, `geofunc.run_many`) writes each program file with its seed line,
runs a pool of workers over a work list with per-program claims, a per-program time limit counted from the program's
start, crash booking, failed-reset retries and resumable output directories; `docs/execution.md` describes it. A
conforming runtime MAY organise its host side differently, provided every program obeys 4.1 - 4.5.

### 4.7 Confinement

Programs are untrusted code. A conforming runtime MUST prevent a program from writing outside the directories its
own run writes (its scratch directory and its outputs), and MUST bound its memory. The reference
runtime also, by default: confines reads to its own directories, Blender's installation (under `gf-1-bpy52`: the
runtime's directory and its Python's installation), the runtime's files and the
system directories; installs a system-call filter that refuses `truncate` / `ftruncate`, opening with `O_TRUNC` but no
write mode, mode / owner / time / extended-attribute changes, sockets of every domain, new processes and signals to
other processes; and gives every unreviewed program a process and a directory of its own. A refused write or read is
the program's error (`PermissionError`).

## 5. Coordinates, units, numbers

* **Frame.** Right-handed, Z up. The GLB is Y up (4.3).
* **Lengths** are plain numbers. A program's numbers are in *program units*; absolute tolerances of this document
  (section 7.9) are in program units too. *Note:* those absolute tolerances were chosen for shapes whose longest
  bounding-box side is about 1.
* **Angles** are radians, everywhere a word takes an angle. Rotations are XYZ Euler angles `(rx, ry, rz)`: about X,
  then Y, then Z (the matrix `Rz Ry Rx`), right-handed.
* **Geometry** is float32. A word computing in float64 stores float32 in its result.
* **Counts** (`segments`, `rings`, `count`, `cuts` ...) are Python integers.
* **Numbers in placements are read by value.** A component of `at=`, `rotation=` or `scale=` in a call of `box`,
  `cylinder`, `cone`, `sphere` or `torus` (each point of a position list, 10.4, included), or of `gf.place` applied to
  a `Mesh` or `Group` value, written as an `int` (not a `bool`) or as a `float` of the same value MUST give the same
  result: `gf.box((.3, .2, .1), at=(1, 0, 2))` and `gf.box((.3, .2, .1), at=(1.0, 0.0, 2.0))` are one program.
  `-0.0` is not covered (its sign is part of its value). *Basis:* the reference runtime compares these components
  with 0 and 1 by value (`asm.part`, `asm._torus_part`) and otherwise converts each with `float()` (`cad.transform` on
  the exact quarter-turn route of 7.2, `mc._prim_obj` for a primitive rebuilt under 6.3) or writes it into a float
  input of Blender's Transform node, which stores an `int` as the same float; conformance cases `eq.num_int_place` /
  `eq.num_float_place`.
* *Other numbers* (informative). The reference runtime reads the other real numbers of layer L0 words -- lengths,
  radii, angles, factors, the points of profiles, paths and `gf.mesh`, the placements of other words -- by value as
  far as the informative cases `eq.num_int_dims`, `eq.num_int_points` and `eq.num_int_mesh` measure them against
  their float twins, but this specification does not require it. Known exceptions: the counts and the other
  parameters of integer meaning (`seed=`, `bridge`'s `segments` and `twist`), the value of `gf.attr` (a constant's
  type is a generic attribute's type, 8.8), `-0.0`, a `bool` (Python's `int` subtype: `gf.box((2, 1, True))` keeps no
  construction provenance, 6.3), the words of layers L1 and L2, and every text that uses geometry-node values
  (`gf.gn`, `gf.tex`, `gf.deform`, a decorated helper), where a Python value's type can choose a socket's type.
* **Program arithmetic is Python's.** A program computes with the numbers and operators of Python 3.11: an integer
  literal is an `int`, a float literal an IEEE-754 binary64 `float`, `/` is true division, and `math` is the
  standard-library module (`math.tau` is `2 * math.pi` exactly). A runtime MUST NOT give a literal another type or
  change the meaning of an operator, of a builtin of 3.4 or of a member of `math`. *Basis:* the reference runtime
  runs the text as Python source in Blender's CPython 3.11 (`runpy.run_path`, `tools/exec_worker.py`) after a
  prelude that imports the standard `math` (the prelude of `gf_ns`), and restores `math` before every program (4.2);
  conformance cases `eq.arith_probe`, `eq.arith_canonical` / `eq.arith_source`. For Python's `int` and `float`
  numbers the following spellings are therefore the same value, bit for bit (signed zeros included):
  * `x / N.0` and `x / N` -- N an integer with 0 < |N| < 2^53, and |x| < 2^53 when `x` is an `int`: a float divides
    by the same double, an `int` quotient is correctly rounded either way;
  * `x * math.tau`, `x * (2 * math.pi)` and `x * 2 * math.pi` -- `x` a float, or an `int` with |x| < 2^1022:
    doubling is exact (from 2^1022 on, `x * 2 * math.pi` converts the `int` `x * 2` to a float, which can raise
    `OverflowError`);
  * `-(k * math.pi / q)` and `-k * math.pi / q`, `-(math.pi / q)` and `-math.pi / q` -- k, q positive integers:
    negation is exact and rounding is symmetric (k = 0 gives -0.0 against 0.0);
  * `X / 2 + X / 2` and `X` -- `X` a finite float that is not an odd multiple of 2^-1074 (every other finite float
    halves exactly; those odd multiples all lie below 2^-1021);
  * `-X / 2 + X / 2` (and `-(X / 2) + X / 2`, `X / 2 + -X / 2`) and `0.0` -- `X` a finite float, or an `int` with
    |X| < 2^1024: the two halves are exact negations of each other, and their sum is +0.0;
  * `-(-x)` and `x` -- `x` an `int` or a `float` (`-(-True)` is the `int` 1);
  * `a + -b` and `a - b` -- unless `a` is `-0.0` and `b` an integer zero (`0`, `False`): `-0.0 + -0` is `0.0`
    (IEEE subtraction adds the negation; an integer zero has no sign);
  * `s - 0 * t` and `s`, `s + 0 * t` and `s` -- `s` a nonzero `float` and `t` a finite number (an `int` `s` with a
    `float` `t` gives a float).
* **Profiles** are drawn in their own XY plane, z = 0; a 3-D point given to a 2-D word has its z ignored unless the
  word says otherwise.

## 6. Values

### 6.1 Types

Every word returns a new value; no word changes its arguments.

| type | is | made by | read by |
|---|---|---|---|
| `Profile` | 2-D pieces (segments, arcs, curves) and closed loops in the plane z = 0; inner loops are holes by the even-odd rule; a Python list of profiles is a profile | section 8.1 words, a list of 2-D points where a word says so | `solid`, `lathe`, `sweep`, `loft`, `fill`, `fill_grid`, the region words |
| `Path` | a 3-D curve: a geometry-node curve value, or a *curve object* (a Blender spline curve object: `gf.bezier`, `gf.spiral`) | section 8.2 words, `gf.place` of a profile, a list of 3-D points where a word says so | `sweep`, `tube`, `instances`, `curve_deform`, `loft` |
| `Mesh` | a mesh with attributes (labels of section 9) | almost every word | almost every word |
| `Group` | parts joined without a boolean | `assembly`, `array`, `polar`, `mirror`, position lists | as `Mesh` |
| `Sel` | a lazy selector: a domain and a predicate, evaluated by the word that consumes it | `gf.sel.*` | section 9.2 |
| `Field` | a lazy per-element expression (geometry nodes) | `gf.gn`, the `p` of `gf.deform` / `gf.sel.where` | `gf.deform`, `gf.attr`, `tube(r=fn)` |
| `Tex` | a texture recipe | `gf.noise`, `gf.tex.<kind>` | `gf.displace` |
| `None` | the empty group | `gf.assembly([])`, a part that is `None` | `assembly`, `place`, `union`, `cut` (dropped) |

Numbers, tuples, lists, NumPy arrays and `mathutils` values are Python values. `geometry()` returns a `Mesh` or a
`Group`; returning `None`, a profile or a path is a failure (no geometry, or an error).

**One meaning per value.** A word's value means the same to every consumer. In particular the profile words
(`circle`, `rect`, `arc`, `ellipse`) and `place` give plain geometry-node values, never curve objects; a curve object
is written explicitly with `gf.bezier` (or `gf.spiral`).

### 6.2 Realisation

A lazy value is realised (evaluated to concrete geometry) when the entry realises the result, when an immediate word
or an *island* word needs its geometry, and when an operation that works on concrete meshes consumes it (the
modifier words of 8.7, the mesh edits of 8.8 that say so, the CAD edge words). An island word realises its input,
operates on a copy, and hands the result back as a value; its result's element order is the order the operation
leaves, or the canonical order where the word says so (`gf.island`, the CAD words): vertices by position, faces by
their rotation-invariant corner key with each face's own corner order kept, edges by vertex pair.

### 6.3 Construction provenance

Some values remember how they were constructed, and a few words read that memory. A value has *provenance* when it
is the direct result of:

* a primitive word (`box`, `cylinder`, `cone`, `sphere`, `torus`) at a single position with numeric arguments;
* `gf.assembly` of values with provenance written as a literal list, `gf.weld` of such an assembly, or `gf.array`;
* `gf.sweep` on the curve-object route (8.3).

Passing a value through any other word -- an identity `gf.place` included -- drops its provenance. Two rules read it:

* **Rebuilt primitives.** `gf.bevel`, `gf.subsurf`, `gf.thicken`, `gf.bend`, `gf.taper` and `gf.curve_deform`
  applied to a value with provenance rebuild its primitives with Blender's mesh primitive operators
  (`primitive_cube_add` ...) before operating, instead of realising the geometry-node value. The shape is the same;
  coordinates may differ in the last float32 bit, and a rebuilt cylinder or cone has its first vertex at +Y where the
  node-built one has it at +X: with a `segments` that is not a multiple of 4 the rebuilt polygon is turned about its
  axis relative to the node-built one.
* **Thicken of a fresh sweep.** `gf.thicken(s, t)` with `offset`, `even` at their defaults, where `s` is the direct
  result of a curve-object `gf.sweep`, is the sweep with that thickness built inside the sweep (before its weld), not
  a Solidify of the swept surface (status event `thicken:replay_mc_sweep`, route `thicken@v0[replay]`).

A value built from a position list of two or more points (section 10.4) has no provenance; a one-element list builds
that one part, with its provenance.

## 7. Common conventions

### 7.1 Signatures and keywords

Dimensions are positional; options are keywords; an option equal to its default can be omitted (Defaults, below).
A keyword a word does not take raises `TypeError`. Every published signature is in Appendix A.1; the keyword options of Appendix A.2 are
*reserved*: implemented by the reference runtime, not part of the language, not covered by conformance tests. The
primitives also accept a deprecated `bevel=` (registry `deprecated_kw`), in neither A.1 nor A.2: not part of the
language, and no requirement of this document covers a text that writes it. Menu values are spelled as each word
lists them (some are Blender's upper-case enum names, some lower-case words).

**Defaults.** A parameter's default is the value its published signature gives. Writing a parameter at its default
-- as a keyword, or as a trailing positional argument -- MUST give the same result as omitting it, for every default
that is not `None`, with one exception: `gf.remesh`'s `depth` and `remove_disconnected` belong to its octree modes,
and written in the voxel mode (the default mode), even at their defaults, they raise `TypeError`. Values compare as
numbers compare (`base=0.0` is the default `base=0`; so does `-0.0`, which the reference runtime reads as the
default 0 too -- a placement component `-0.0` is the identity of 7.2); a count equals its default only as an integer
(`segments=64`, not `segments=64.0`). A `None` default marks an absent value, and writing it is not covered:
`gf.cylinder(r, h, along=None)` raises `TypeError` where `gf.cone(r1, r2, h, along=None)` does not, and writing `tag=`
with any value, `None` included, makes the program a labelled program (9.1). *Basis:* the reference runtime's word
front (`runtime._front`) passes a call on as written, and each word's implementation gives an omitted option the
value its published signature (the registry's) gives and tests a written option against it by value; conformance cases `eq.dflt_omitted` / `eq.dflt_written`,
`eq.dflt_pos_omitted` / `eq.dflt_pos_written`, and the informative `eq.dflt_remesh_voxel` and
`eq.dflt_cylinder_along_none` for the two exceptions.

**Keyword order.** Options are bound by name: in a call `gf.<word>(...)` of a word of A.1 other than `gf.modify`, the
order in which the call writes its keyword arguments MUST NOT change its result when their values have no side
effect (constants, names, arithmetic, displays of these, calls of the builtins of 3.4 and of `math`), raise nothing,
and share no iterator (Python evaluates the values in the written order: two values that draw from one iterator,
`map(...)` or `zip(...)` bound to a name, get different items, and of two values that raise, the first written
raises). *Basis:* Python binds keyword arguments by name, and the word front (`runtime._front`) and these words take
their options as named parameters (`**kw` passed on unchanged); conformance case `eq.kw_order`. Not covered: the
calls through the namespaces `gf.gn` and `gf.tex`, and `gf.modify`. A `gf.gn` node whose keywords are its items
(`gf.gn.geo.bake`, `gf.gn.geo.capture_attribute`, `field_to_grid` and the zones among them) takes their written
order as the order of its items and of the value it returns, so reordering them changes the result; `gf.modify` sets
its keywords on the Blender modifier one by one in the written order.

### 7.2 Placement

`at=` (a point), `rotation=` (XYZ Euler, radians) and `scale=` (three factors; `gf.bezier` also takes one number for
all three) place a value: **scale, then rotate, then translate** -- `p' = T(at) . R(rotation) . S(scale) . p`. Unless a word says
otherwise the transform is about the value's own origin.

**Exact quarter turns.** The *placement route* places the primitives `box`, `cylinder`, `cone`, `sphere` and `torus`
(each listed position of 10.4 included), a `Mesh` or `Group` value under `gf.place`, `gf.solid` without a draft,
`gf.grid`, `gf.lathe` (but of a curve-object profile about `Z`) and `gf.helix` by their `at=` / `rotation=` /
`scale=`, and the tools of `gf.hole`. On it, when every rotation angle is within 1e-06 rad of a whole multiple of pi/2, at least one of these quarter-turn
counts is not a multiple of 4, and the translation and scale are plain numbers, the rotation is applied as an exact
signed permutation matrix (built in integers, Blender's XYZ order); any other rotation -- a whole turn such as
`(2 * math.pi, 0, 0)` included -- goes through Blender's float32 sine and cosine (`cos(pi/2)` = -4.4e-8; `sin(2 pi)`
= 1.7e-7: Blender 5.0.1, `gf-1`, moves the corners of a box turned by a whole turn by about 4e-7; Blender 5.2.6,
`gf-1-bpy52`, leaves them where they are, 15.2). *Note:* a value of `1.571` is not a quarter turn. On the exact
route a rotation acts only through its matrix: two rotations of quarter turns that give the same matrix, neither of
them a whole turn, are the same placement
and MUST give the same result -- unless the value is a primitive with provenance that a word of 6.3 rebuilds (below)
-- `(0, math.pi, math.pi)` and `(math.pi, 0, 0)` are both diag(1, -1, -1); `(math.pi / 2, math.pi, -math.pi / 2)`
and `(-math.pi / 2, 0, math.pi / 2)` are one matrix too. The frame of `gf.hole` follows 10.3. *Basis:* the integer
matrix of `cad.quarter_turns` / `cad.quarter_turn_matrix`, which `cad.transform` applies (the primitives through
`asm.part`, `gf.place` through `asm.place`, `gf.solid` without a draft or twist through `cad.solid`, `gf.grid`,
`gf.lathe` through `asm.place`, `gf.helix`) and `cad_sweep._euler` applies (a twisted `gf.solid`); conformance cases
`eq.qt_cone_a` / `eq.qt_cone_b`. The rule covers the placement route only; elsewhere two spellings
of one matrix can differ in the last bits: a drafted `gf.solid` (`draft=` not 0) is turned by a float64 Euler matrix
of `math.cos` / `math.sin` (`cad_loft._euler`), the primitives rebuilt under 6.3 for `bevel`, `subsurf`, `thicken`,
`bend`, `taper` and `curve_deform` by mathutils' float32 Euler matrix, except MeshCoder's default primitives, a box
among them, which get a snapped quaternion (informative cases `eq.qt_rebuilt_a` / `eq.qt_rebuilt_b`); the rotations
of `gf.instances` and `gf.scatter` and of curve objects (`gf.bezier`) are not covered either. *Note:* the lathe of a
curve-object profile about `Z` keeps MeshCoder's own placement, a snapped quaternion (`mc._q`, `mc.revolve`), not an
exact permutation matrix; two spellings of one quarter-turn matrix gave the same result there on the probes tried,
but it is not covered.

**Identity placement.** A placement whose every component is the number 0 (1 for `scale`) adds no transform at all
(written or omitted). An explicit `gf.place(x)` with no placement still adds an identity transform node (and drops
provenance, 6.3).

`gf.place(x, matrix=M)` applies a 4 x 4 affine matrix (rows; last row `(0, 0, 0, 1)`, else `ValueError`) as written,
exclusive with `at` / `rotation` / `scale` (layer L1).

### 7.3 Tessellation defaults

| word | default | meaning |
|---|---|---|
| `circle` | 64 | points per full turn |
| `cylinder`, `cone` | 64, 64 | points per ring |
| `lathe` | 64 | points per full turn |
| `hole` | 64 | points per turn of every tool (fixed) |
| `arc` | `clamp(ceil(abs(sweep) / (2 pi) * F), M, F)`, F = 64, M = 4 | points of the arc (both ends included) |
| `rect(radius > 0)` | the arc rule at a quarter turn | points per corner arc |
| `superellipse` | 48 | points |
| `ellipse` | `ceil(sweep / (2 acos(1 - CURVE_TOL)))`, CURVE_TOL = 9e-05 (235 for a whole ellipse) | segments: chord error <= CURVE_TOL x max(rx, ry) |
| `sphere` | 32 / 16 | segments / rings |
| `torus` | 48 / 12 | segments (around the axis) / rings (around the tube) |
| `icosphere` | 2 | subdivisions |
| `bezier` | 24 | `resolution_u` (evaluated segments per spline span) |
| `qbezier` | 12 | segments |
| `helix` | 32 | segments per turn |
| `tube` | 16 / 12 | ring points / samples per span |
| `fillet` | 8 | segments per 90 degrees of turn |
| `bevel` | 8 | segments |
| `text` | 48 | evaluated segments per glyph Bezier segment |
| `spline` | `ceil(sqrt(M / (8 x CURVE_TOL x R)))`, 1 to 256 | evaluated segments per Bezier piece (M: its second-derivative bound, R: its scale) |

A curve word's `segments` below 3 is clamped to that minimum by the reference runtime (a conforming
program writes at least that many).

### 7.4 Anchors

| word | its `at` is |
|---|---|
| `box`, `cylinder`, `sphere`, `torus`, `icosphere`, `grid`, `rect`, `circle`, `ellipse`, `superellipse` | the centre |
| `cone` | the centre of the base (radius `r1`); the top is at height `h` along local +Z |
| `solid` | the origin of the sketch frame; the region is extruded from z = `base` to `base + depth` |
| `lathe` | a point on the axis (profile `(r, z)` -> radius r, height z) |
| `hole` | the entry point of each hole; the hole goes along the frame's local -Z |
| `text` | the pen origin on the baseline |
| `helix`, `spiral` | the axis base; the first point at `(r, 0, 0)` of the frame |

### 7.5 Tags

A construct word that takes `tag=name` (Appendix A.1) names the faces it makes; `gf.sel.tag(name)` selects them.
Writing `tag=` makes the program a labelled program (9.1).

### 7.6 Lists of profile pieces

A profile is a list of pieces (lines, arcs, curves, nested lists). Pieces are joined in order; closed loops are found
by welding piece ends within `WELD` (0.0002). A piece list that does not close is an open profile: words that need a
region refuse or raise for it.

### 7.7 Empty values

`None` is the empty group (6.1). `gf.assembly` drops `None` parts and returns `None` for no part; a one-part assembly,
union or intersection is that part itself (no join, no boolean); `gf.place(None)` is `None`; `gf.cut` drops `None`
tools and returns the body unchanged when no tool is left. An empty selection makes the consuming word return its
input unchanged with the event `<word>:empty_sel`.

### 7.8 Errors and refusals

| situation | outcome |
|---|---|
| a keyword the word does not take | `TypeError` |
| a malformed argument (wrong arity, wrong type, a non-finite number where a number is required) | `TypeError` or `ValueError` |
| `segments` below a word's minimum (`fillet`, `chamfer`: 1) | `ValueError` |
| a CAD word cannot build its shape within its exactness rules | the refusal: an exception whose status note is `refuse:<word>(<reason>)` |
| the result has no face | `empty-geometry` |
| a name outside the namespace (strict) | `NameError` |
| a word that is not in the vocabulary (`gf.fill_holes`) | `AttributeError` |

A negative or zero length where a positive one is required is undefined in this edition (the reference runtime
mostly builds something: a negative radius gives the mirror image). Conforming programs do not write one.

### 7.9 Tolerances

Every absolute tolerance is in program units. The constants of the registry are listed in Appendix A.5; further
fixed values of the runtime: the weld of a curve-object sweep 1e-5; the weld of `fill_grid` on a curve value
0.0001; the default distance of `gf.weld` 1e-06; the quarter-turn snap
1e-06 rad; a partial revolution overshoots each end by 0.0001 rad;
the "is zero" test of a placement 1e-9.

## 8. Vocabulary

Appendix A.1 lists every word with its published signature, result type and the operation version the profile runs.
This section gives each word's semantics. A word is defined by the Blender 5.0.1 operations it performs with the
inputs stated; every input not stated is pinned (section 11) or is the operation's own default in Blender 5.0.1.
Under `gf-1-bpy52` the word performs the same operations in Blender 5.2.6, with the same values: where 5.2.6 changed
an operation's default or its inputs, the runtime writes 5.0.1's value or refuses (15.2).

### 8.1 2-D profiles

**`gf.line(p0, p1, *, tag=None)`** -- the geometry-node Curve Line from `(p0, 0)` to `(p1, 0)`.

**`gf.arc(r, start, sweep, *, at=(0, 0), tag=None)`** -- the Curve Arc node in Radius mode: radius `r`, start angle `start`,
sweep `sweep` (counter-clockwise from +X for `sweep > 0`), points by the arc rule of 7.3, centre `at`.

**`gf.circle(r, *, at=(0, 0), segments=64, tag=None)`** -- the Curve Circle node in Radius mode with `segments` points (first
point at angle 0, counter-clockwise), translated to `at`. As a region it is the inscribed `segments`-gon.

**`gf.rect(w, h, *, at=(0, 0), radius=0, angle=0, tag=None)`** -- `radius = 0`: the closed polygon of the corners
`(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)` (counter-clockwise), turned by `angle` about its centre, moved
to `at`. `radius > 0`: four lines and four quarter arcs of radius `radius` (points by the arc rule of 7.3), placed by
the transform of 7.2 with rotation `(0, 0, angle)` and translation `(at, 0)`.

**`gf.polygon(points, *, tag=None)`** -- the lines `points[i] -> points[i + 1]` and the closing line, in order.

**`gf.superellipse(w, h, *, exponent=2.6, segments=48, at=(0, 0), tag=None)`** -- the polygon of the points
`(a sgn(c) |c|^(2/e), b sgn(s) |s|^(2/e)) + at`, `c, s = cos t, sin t`, `t = 2 pi i / segments`, `a = w/2`, `b = h/2`,
`e = exponent`.

**`gf.ellipse(rx, ry, *, at=(0, 0), angle=0, start=None, sweep=None, tag=None)`** -- the points
`at + R(angle) (rx cos t, ry sin t)`: a whole ellipse (a cyclic curve, `t` uniform over [0, 2 pi)), or with `start`
and `sweep` the arc `t` in `[start, start + sweep]` (eccentric anomaly); segments by the rule of 7.3. Built as a unit
Curve Circle / Curve Arc scaled `(rx, ry, 1)`, turned and translated.

**`gf.spline(points, *, closed=False, start_tangent=None, end_tangent=None, param='centripetal', span=None, tag=None)`** -- the
cubic interpolating spline through the points: `param='centripetal'` with normalised centripetal parameters (natural
ends, or clamped by the tangents; periodic C2 when closed), `param='chord'` with chord-length parameters
(Lagrange-cubic end derivatives, C1 periodic seam when closed). The spline is written as exact cubic Bezier pieces
joined into one poly curve (resolution per piece by 7.3); `span=(a, b)` keeps the piece between two normalised
parameters (exact subdivision; a closed spline wraps when `a > b`). 3-D points give a `Path`. Tangents are lengths.

**`gf.text(s, size, *, at=(0, 0), angle=0, font='bfont', align='center', tag=None)`** -- the String to Curves node: one line of
printable characters `s` in `font` (Blender's built-in `bfont`, or one of the fonts of A.8 by name), em height
`size`, horizontal alignment `align` (`left` / `center` / `right` of the advance width), the first line's baseline on
y = 0; character, word and line spacing 1; no kerning; then Realize Instances, Set Spline Resolution 48 and -- when
`at` or `angle` is not its default -- one transform with translation `(at, 0)` and rotation `(0, 0, angle)`. A
character without a glyph in the font is refused.

**`gf.round_corners(curve, r, *, segments=8, mode='radius')`** -- `mode='radius'`: the Fillet Curve node in Poly mode on
a geometry-node curve: radius `r`, `segments` points per corner, Limit Radius off. `mode='offset'`: on a curve object
(`gf.bezier`), its corners bevelled by the Bevel modifier in vertex mode on the curve's mesh (width `r`, `segments`).
A list of CAD pieces has no corners between its pieces: `TypeError`.

**`gf.offset2d(profile, d, *, join='round', d2=None)`** -- the exact 2-D offset of a profile of lines, arcs and circles,
computed in Python and emitted as lines and arcs (arc points by the arc rule). A closed profile: the even-odd region
grown by `d` (`d < 0` shrinks; `d2` not allowed). An open profile: the closed band from offset `d` on the left of the
profile's direction to `d2` on the right (`None`: 0), butt ends. `join='round'` joins at a convex corner with an arc
of radius `|d|` about the corner; `'miter'` extends the elements to their intersection. Refused (`refuse:offset2d(curve)`
or `refuse:offset2d(topology)`) for other pieces, vanishing elements, radii reaching 0, self-intersections, loops that
cross or touch, a changed loop nesting, or a loop turned inside out.

**Region algebra.** A *region* is a `Profile` of closed loops in z = 0 (holes by even-odd; arcs at their evaluated
points; `[]` is empty). The results are regions in *normal form*: outer loops counter-clockwise, holes clockwise,
repeated points, collinear points and zero-width spikes dropped at 1e-06 x the extent, each loop starting at its
smallest `(x, y)`, loops ordered by that point; emitted as one flat list of `gf.polygon` pieces (`[]` when empty).
The arrangement is computed with Blender's `mathutils.geometry.delaunay_2d_cdt` in a frame centred at `c` = the
operands' bounding-box centre rounded to the nearest multiple of `G`, the smallest power of two >= max(extent,
`FRAME_MIN` = 2.0) (so `c` = 0 for every region centred within `FRAME_MIN` / 2 of the origin), at a resolution
`tol` = max(1e-09 x extent, 16 float32 ulps of the largest |coordinate - c|): coordinates within `tol` of
their sorted neighbour on an axis are snapped to the run's smallest; a run longer than 2.0 tol is refused
(`refuse:region2d(resolution)`); an open boundary is refused (`refuse:region2d(open)`); a piece outside z = 0 or a
non-profile operand raises `TypeError`.

* **`gf.union2d(a, b)`**, **`gf.cut2d(a, b)`** (a minus b), **`gf.intersect2d(a, b)`** -- the set operations on the areas.
* **`gf.buffer2d(region, d)`** -- the mitre buffer: every edge moved by `d` (outward; `d < 0` inward), the positive
  winding of the moved loops (merges, closing holes and vanishing parts resolved), mitre limit 5.0 (beyond that
  many |d| the corner is cut across the bisector); `d = 0` normalises. Closing is `buffer2d(buffer2d(r, d), -d)`.

### 8.2 3-D paths

**`gf.bezier(points, *, handles='V', radius=None, closed=False, resolution=None, at=None, rotation=None, scale=None, offset=None)`** -- a Blender Bezier spline curve object. `handles` is one code for every handle side or one code per
side (left, right per point): `V` vector, `A` auto, `L` aligned, `F` free -- a free handle's position is given in
`points`, interleaved as `[left] point [right]`. `radius`: one number or one per point (the spline points' radius).
`resolution` sets the spline's `resolution_u` (default 24). With none of `at` / `rotation` / `scale`, the points are
world coordinates; with any of them, the points are object-local and the curve object carries that transform (a
profile swept along it follows the object's frame). `offset` sets the curve data's offset. 2-D points are a profile in
the plane z = 0.

**`gf.qbezier(p0, p1, p2, *, segments=12)`** -- the Quadratic Bezier node with Resolution `segments`.

**`gf.helix(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0))`** -- the
Curve Spiral node: Resolution `segments` per turn, Rotations `turns`, Start Radius `r`, End Radius `r_end` (or `r`),
Height `pitch x turns`, Reverse = not `lefthand` (counter-clockwise seen from +Z, right-handed for `pitch > 0`); then
placed by 7.2. It has `max(1, int(float32(segments) x float32(turns))) + 1` points, evenly spaced in angle, radius
and height, the first at `(r, 0, 0)`.

**`gf.spiral(r=0.5, dz=0.5, turns=5, *, direction='COUNTER_CLOCKWISE', at=(0, 0, 0), rotation=(0, 0, 0))`** -- a
Bezier spline curve object through the points of a constant-radius spiral about local Z, 12 points a turn: radius
`r`, rise `dz` per turn, `turns` turns. It is the curve Blender's former "Extra Objects" add-on drew (`curve.spirals`,
archimedean, Bezier output), which geofunc 1.0.1 ran and which geofunc makes itself since 1.0.2, bit for bit
(geofunc's own code, written with reference to the add-on's source; NOTICE 2f). A deprecated word: new programs
write `gf.helix` (the two are not the same curve).

`turns`, `dz` and `r` are first converted with Python's `float()`, in that order (a numeric string is accepted;
another value raises `float()`'s `TypeError` or `ValueError`, before `direction` is examined), and a whole `turns` is
passed on as an int (an infinite one raises `int()`'s `OverflowError`, NaN its `ValueError`). The arguments are then
read as that operator's properties, in this order:

* `direction` is `'COUNTER_CLOCKWISE'` or `'CLOCKWISE'`, read up to its first NUL character; any other string, or a
  value that is not a string, is a `TypeError`;
* `turns` is a whole number -- a fraction is a `TypeError`, a value outside the 32-bit integers a `ValueError` --
  clamped to [1, 1000];
* `r` is clamped to [0, 100] and `dz` to [-10, 100], each then rounded to float32.

In double precision, with n = 12 `turns`: `max_phi = pi x (360 turns) / 180`, `step_phi = max_phi / n` and
`step_z = dz x turns / (n - 1)`, `step_phi` and `max_phi` negated for `'CLOCKWISE'`. The first point is `(r, 0, 0)`.
Then, from `phi = z = 0`, while `|phi| <= |max_phi|`: `phi += step_phi`, `z += step_z`, and the next point is
`(r cos phi, r sin phi, z)`. The angle accumulates, so the k points are 12 `turns` + 1 or 12 `turns` + 2, as its
rounding falls. The spline keeps the first `1 + int(3 k x 0.33)` of them: all of them up to k = 100 (8 turns), one or
more fewer from 9 turns on. Every handle is AUTO; the spline is not cyclic, with endpoint u and order 4; the curve is
3-D, filled FULL, with a resolution of 8.

### 8.3 Profile to shape

**`gf.solid(profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, twist_angle=0, join='round', tag=None)`** -- the
extrusion of the profiles' region along the sketch frame's +Z, from z = `base` to `base + depth`, then placed by
`at` / `rotation` (7.2). The construction, chosen by value:

1. `draft = 0`, `twist_angle = 0`: the pieces are joined, converted to a mesh, welded at `WELD`, filled by the Fill
   Curve node (N-gons; the even-odd region), extruded by `depth` (Extrude Mesh, not individual), the bottom cap
   flipped, welded at `WELD` (route `solid@v1[v0]`).
2. `draft != 0`: the exact drafted extrusion: the section at signed distance `s` from the sketch plane is the region
   offset by `-s tan(draft)` (lines shifted, arcs `r -+ d`, trimmed where offset pieces overlap; `join='round'`: a
   round of radius `|d|` about a vertex where pieces part, `'miter'`: extended to their intersection); faces are planes
   and cones; holes drafted the same way (route `solid@v1[draft]`, event `solid:draft`). A positive draft narrows the
   section away from the sketch plane. Refused for a sketch on both sides of the plane, topology changes, pieces other
   than lines and arcs, or more than 64 rows.
3. `twist_angle != 0`: the profile swept along local +Z from `base` to `base + depth`, the section at height `z` turned
   about local Z by `twist_angle x (z - base) / depth`, 128 rings per turn, caps the Fill Curve N-gons of the section
   (route `solid@v1[twist]`).

Both `draft` and `twist_angle` non-zero: refused. A `join` other than `'round'` without a draft: `TypeError`.

**`gf.lathe(profile, *, angle=2 * math.pi, axis='Z', radius=None, at=(0, 0, 0), rotation=(0, 0, 0), segments=64, tag=None)`** -- a surface
of revolution about the frame's `axis` (`'Z'`; `'X'` and `'Y'` map the local frame by the exact permutations
x, y, z -> Y, Z, X and Z, X, Y), then placed. The profile is

* a list of `(r, z)` points: the closed meridian polygon (r: distance from the axis, z: height);
* a list of profile pieces (lines, arcs) in the (r, z) plane: `radius=` is then required;
* a curve object (`gf.bezier`): revolved along a unit circle curve object of four Bezier quarters, the route
  MeshCoder's `bezier_rotation` (a sheet). The circle is the one Blender's former "Extra Objects" add-on drew
  (`curve.simple`, four sides), made since geofunc 1.0.2 by geofunc's own code, written with reference to the
  add-on's source (NOTICE 2f): the points `(cos qj, sin qj, 0)`, `q = pi / 2`, j = 0 .. 3, with free handles on
  their tangents at `4/3 tan(q / 4)` from each point, cyclic.

The angle is converted to degrees, `deg` (snapped to 9 decimals when within 1e-09 degrees of
that). A **full turn** -- `|deg|` within 1e-6 of 360, about 1.7e-8 rad -- sweeps the meridian along a circle of
`segments` points: every profile point lies on its own radius (the inscribed polygon). A **partial turn** sweeps from
`-e` to `angle + e` (`e` = 0.0001 rad) in `n = max(2, ceil(segments x |deg| / 360))` equal steps `s`, along
the circumscribed polygon: the
end rings lie exactly at the ends, an inner ring at radius `r + R (1 / cos(s/2) - 1)` -- a radial translation that
depends on `R = radius` (default: the largest `r` of the profile, 1 when that is 0); the ends are capped. The result
is welded at `WELD`. Fullness is decided by value: `6.2832` is a partial turn -- and one so close to a full turn that
its end caps come within `WELD` of each other is welded into a non-manifold solid.

**Outward faces.** The faces are then turned outward whatever the point order: the result is flipped (Flip Faces)
when its signed volume is below `-LATHE_V1_TOL x diagonal^3` and it is closed (every edge on 0 or 2 faces). Left as
built: a curve-object profile, a point profile whose shoelace area is at most `LATHE_V1_FLAT x extent^2`, a result
with an open or non-manifold edge.

**`gf.sweep(path, profile, *, caps=False, frame=None, tilt=0, corner=None, tag=None)`** -- the profile moved along the path. The
construction is chosen in this order:

| | when | construction |
|---|---|---|
| 1 | `frame`, `corner` or a non-zero `tilt` is written | **frame-law sweep** |
| 2 | `path` or `profile` is a curve object, or `caps` is `'start'` / `'end'` | **curve-object sweep** |
| 3 | otherwise | **Curve to Mesh** |

1. *Frame-law sweep* (route `sweep@v1`). The profile, a planar section in its own XY plane, is attached to the path
   frame: local `(x, y, z) -> x N + y (T x N) + z T`. `frame='min_twist'` (default) / `'z_up'`: Blender's minimum-twist
   / Z-up normal on exact tangents (arcs, circles, helices and straight runs are recognised from their source nodes);
   a direction `(x, y, z)`: N = that direction made perpendicular to T at each point. `tilt` turns the section about T
   (a number, one value per path point, or a function of the length fraction). Corners (tangent jumps above 0.002 rad):
   `corner='miter'` (default) cuts the incoming straight tube with the bisector plane (straight neighbours only),
   `'round'` revolves the section about the bend axis (64 segments per turn). `caps=True` fills the first and last
   ring with the section's Fill Curve N-gons (even-odd holes), outward; a closed path has no caps. A path may be a
   curve value, a list of pieces chained end to end (ends within `WELD`), or a list of 3-D points (a polyline). A piece
   of unknown source turning by more than 0.7853981633974483 rad at a point is refused.
2. *Curve-object sweep*. Both `path` and `profile` must be curve objects (`TypeError` otherwise). The profile is taken
   in its own XY plane (its placement ignored) and carried along the path's evaluated spline by Blender's curve bevel
   (bevel object, minimum twist); the result is converted to a mesh, its faces turned outward, vertices within 1e-5
   merged. `caps=True` closes both ends, `'start'` / `'end'` one.
3. *Curve to Mesh* (route `sweep@v1[v0]`). Blender's Curve to Mesh node: Curve = path, Profile Curve = profile,
   Fill Caps = `caps`, Scale 1, on the path's own normals.

**`gf.tube(path, r=None, *, segments=16, caps=True, closed=False, samples=12, interp='catmull_rom', corner='fillet', corner_radius=0, corner_segments=8, profile=None, up=(0, 0, 1), tag=None)`** -- a tube along a centreline through the 3-D
points `path`: `interp='catmull_rom'` -- the centripetal Catmull-Rom curve through the points, `samples` steps per
span; `'bezier'` -- chained cubic Bezier control points `P0 P1 P2 P3 ...`; `'linear'` -- the polyline itself, corners
rounded with `corner` (`'fillet'`, `'bevel'`, `'miter'`), `corner_radius` and `corner_segments`. The section -- a
circle of `segments` points and radius `r`, or the closed 2-D `profile` -- is carried by parallel-transport frames
starting from `up`; `r` may be a number, one value per path point (linear along each span), or a function `fn(t)` of
the arc-length fraction returning a number >= 0. `caps` closes an open tube's ends; `closed` closes the centreline.

**`gf.loft(sections, *, caps=False, smooth=False, samples=8, cuts=0, smoothness=0, shape=0, interp='SURFACE', flip=False, ruled=False, tag=None)`** -- the surface through the sections, in order. A section is a curve object, a closed list of 3-D points
(a polyline) or a placed profile. Three constructions:

* **bridge** (neither `ruled` nor `smooth`; route `loft@v1`): the sections are realised as curve objects, converted
  to meshes and joined; Blender's `bridge_edge_loops` joins consecutive section loops with `number_cuts = cuts`,
  `smoothness`, `profile_shape_factor = shape`, `interpolation = interp` (`'LINEAR'`, `'PATH'`, `'SURFACE'`); `flip`
  reverses the normals; `caps` fills the end loops. With `cuts > 0` and three or more sections the result is in the
  tolerance class of section 12.3.
* **ruled** (`ruled=True`): straight rulings between the sections. Sections of one point count are joined point by
  point; other sections (profiles of lines, arcs and circles placed with `gf.place`, polylines of different counts)
  are matched as CAD lofting does: one closed planar loop per section, compatible wires by the polar method (rays
  from each section's barycentre through the other sections' vertices, a snap to piece ends at the fraction 0.1 of the piece range) when the piece
  counts differ or every section is smooth, else by start vertex and direction; rulings between equal normalised
  parameters of matched pieces.
* **smooth** (`smooth=True`, three or more sections): every ruling is a B-spline through the sections of degree
  `min(3, n - 1)` at uniform parameters (the interpolant; from five sections the fewest poles that fit within 1e-6),
  at least `samples` rows per gap; two sections: as ruled.

The mesh lies within max(2.5e-05 x diagonal, half the sections' own chord error) of that surface; caps are the end
sections as n-gons, faces outward. Refused (`refuse:loft(<reason>)`) where a matching decision is a tie at the
sections' precision, for non-planar or self-crossing sections, or past 2097152 mesh cells.

**`gf.fill(profile, *, tag=None)`** -- a planar profile: pieces joined, welded at `WELD`, filled by the Fill Curve node (N-gons,
even-odd holes); faces +Z for a counter-clockwise outer loop. A closed list of 3-D points, or a list of such loops:
one n-gon per loop (`bmesh` contextual create), each wound along its loop's Newell normal.

**`gf.fill_grid(loop, *, span=None, tag=None)`** -- the grid fill of one closed loop: the loop realised as a mesh (a curve value:
Curve to Mesh in world coordinates, welded at 0.0001), every element selected, Blender's `mesh.fill_grid` with
`use_interp_simple=True` (and `span=span`, `offset=0` when `span` is written).

**`gf.hole(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None)`** -- section 10.3.

### 8.4 Primitives

All primitives are placed by 7.2 and, at a single position with numeric arguments, have provenance (6.3). `box`,
`cylinder`, `cone`, `sphere` and `torus` take a position list (10.4).

**`gf.box(size, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), tag=None)`** -- the Mesh Cube node of size `size` (full extents), centred: 8 vertices,
6 quads.

**`gf.cylinder(r, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)`** -- the Mesh Cylinder node: `segments`
vertices per ring (the inscribed polygon of radius `r`, first vertex at +X), depth `h`, centred on `at`, axis +Z,
n-gon caps. `h` is required unless `along=(a, b)` is given: then the cylinder runs from point `a` to point `b` -- a
Curve Line `a -> b` swept by a Curve Circle of `segments` points with Fill Caps; `h`, `at`, `rotation`, `scale` are
not allowed with `along`.

**`gf.cone(r1, r2, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)`** -- the Cone node: bottom radius `r1` at
the base, top radius `r2` at height `h`; the base centre is at `at` (rotation and scale act about it). A radius 0 is a
point (`segments + 1` vertices). `along=(a, b)`: `r1` at `a`, `r2` at `b` (the radius interpolated along a Curve
Line, Curve to Mesh with Fill Caps); a literal 0 radius merges that end's ring into one apex; both 0: `ValueError`.

**`gf.sphere(r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=32, rings=16, tag=None)`** -- the UV Sphere node.

**`gf.icosphere(r, *, subdivisions=2, at=(0, 0, 0), tag=None)`** -- the Ico Sphere node, `subdivisions` 1 to 10 (1: the
icosahedron of circumradius r), translated to `at`.

**`gf.torus(R, r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=48, rings=12, tag=None)`** -- a circle of radius `r` with `rings` points swept
along a circle of radius `R` with `segments` points in the XY plane (Curve to Mesh, no caps), faces outward.

**`gf.grid(size, nu, nv, *, at=(0, 0, 0), rotation=(0, 0, 0), tag=None)`** -- the Mesh Grid node: `nu x nv` vertices (each >= 2)
spanning `size = (sx, sy)`, centred, normal +Z.

**`gf.mesh(V, F, *, edges=None, tag=None)`** -- Blender's `from_pydata(V, [], F)`: vertices and faces exactly as written (any face
sizes, no merge, no validation). `edges=E` with `F = []`: an edge-only mesh `from_pydata(V, E, [])` (an intermediate:
a program whose final result is edge-only is refused). `gf.mesh(V, [])` is a point mesh.

**`gf.circle_ring(r, *, segments=32, at=(0, 0, 0))`** -- `segments` vertices on the circle of radius `r` about `at` in the
plane z = at.z, vertex 0 at `at + (0, r, 0)`, counter-clockwise, edges `(1, 0), (2, 1), ..., (0, segments - 1)`, no
face (Blender's `bmesh.ops.create_circle`); an intermediate (a final edge-only result is refused:
`refuse:circle_ring(edge_only_result)`).

**`gf.isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None)`** -- the level set `grid = level` of a 3-D scalar
array (every axis >= 2 samples; `grid[i, j, k]` at `origin + (i, j, k) * spacing`) by marching cubes: inside is
`grid > level`; one vertex per crossing lattice edge at the linear interpolation, numbered by axis-0, axis-1, axis-2
edges in C order; ambiguous faces by the asymptotic decider (inside corners joined iff `f_a f_c > f_b f_d`), no
interior test; each cube loop triangulated without a diagonal on a cube face (a fan from its first vertex when none of
its diagonals lies on a face, else the first such triangulation; the nine-vertex loop of two joined ambiguous faces
fanned around one centre vertex, the mean of its vertices); triangles counter-clockwise seen from the lower values
(normals out of the inside); closed wherever the inside does not touch the grid border. No crossing: an empty mesh.

### 8.5 Placement, combination, repetition

**`gf.place(x, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), matrix=None)`** -- section 7.2. A list of profile pieces is placed piece by piece.

**`gf.assembly(parts)`** -- the Join Geometry node over the parts in order (no boolean): section 10.1.

**`gf.union(parts)`**, **`gf.cut(body, tools, *, self_intersection=False, hole_tolerant=False)`**, **`gf.intersect(parts, *, self_intersection=False, hole_tolerant=False)`** -- section 10.2.

**`gf.hull(parts)`** -- the Convex Hull node of the joined parts.

**`gf.weld(x, distance=1e-06)`** -- Merge by Distance (mode All).

**`gf.flip(x)`** -- the Flip Faces node: every face's winding reversed.

**`gf.mirror(x, *, plane='X', keep=True, merge=None)`** -- the mirror in the world plane through the origin normal to
`plane`'s axis. `keep=False`: `flip(place(x, scale=<-1 on that axis>))` -- the mirrored copy alone, faces outward.
`keep=True`: the Mirror modifier on a world-frame copy of x -- both halves; merging is off unless `merge` is written
(then on, at that distance). `merge` with `keep=False`: `ValueError`.

**`gf.array(x, count, step)`** -- `count` copies, copy i translated by `i x step` (Mesh Line -> Instance on Points ->
Realize Instances).

**`gf.polar(x, count, *, axis='Z', angle=2 * math.pi, center=(0, 0, 0))`** -- copy i of x turned by `i x step` about `axis`
(`'X'`, `'Y'`, `'Z'`, `'-X'` ..., or a direction) through `center`, right-handed; `step = angle / count` for a full
turn (`|angle|` within 1e-09 of 2 pi) else `angle / (count - 1)`; copy 0 is x itself; quarter turns exact. More than one
full turn is refused. A list gives the flat list of copies; a single value the Join Geometry of its copies.

**`gf.instances(item, *, at=None, rotation=(0, 0, 0), scale=(1, 1, 1))`** -- one copy of `item` at every point of the
geometry value `at` (typically a point mesh, `gf.mesh(points, [])`): Instance on Points with `rotation` and `scale`,
then Realize Instances. The copies are not aligned to anything.

**`gf.scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal')`** -- copies of `item` at the
points the Distribute Points on Faces node (Random, Density = `density` per unit area, Seed = `seed`) puts on
`surface`'s faces, realised. `seed` is required (an integer in [0, 2^31 - 1]). `align='normal'`: each copy's local +Z
along its face normal (the distribution's rotation; `rotation` refused with it); `align='none'`: `rotation` (default 0).
`scale=(lo, hi)`: `lo == hi` scales every copy by `lo`, `lo < hi` draws a uniform scale per copy (Random Value, Seed =
`seed`). Refused: `density = 0` (`refuse:scatter(zero_density)`), a final result without a vertex after a scatter ran.

### 8.6 Edges and shells

**`gf.fillet(x, r=None, *, edges=None, segments=8)`** -- the CAD fillet of radius `r` on the selected edges.
`edges=None` selects the *feature edges*: manifold edges that are not soft (section 9.3) with
`FEATURE_EPS < dihedral turn < pi - DEGENERATE_EPS`. Construction: each selected edge gets the setback weight
`tan(phi / 2)` (phi: its turn), normalised; Blender's Bevel modifier (limit method Weight on that weight, offset type
Offset, width `r x` the largest weight, profile 0.5, no clamp overlap, loop slide, sharp miters, vertex mesh Adj,
every other input pinned) is applied; then every profile vertex is moved onto the true rolling-ball surface (the
cylinder, the miter plane or the ball of radius `r` within its face), uniformly in angle between the tangent points;
the new faces form smooth groups. `segments` counts per 90 degrees of turn: the bevel has
`max(1, ceil(segments x max(0, turn - TURN_TOL) / (pi/2)))` segments for the steepest selected edge. A radius the
neighbouring faces cannot hold is built clamped and recorded `fillet:clamp`; corners the construction does not cover
record `fillet:fillet_corner`.

**`gf.bevel(x, w=None, *, edges=None, segments=8, pct=None)`** -- Blender's Bevel modifier on a copy of x:
width `w`, `segments` segments, limit method Angle with angle limit 0.5235987901687622 rad (`edges=gf.sel.sharp(a)`: angle
limit `a`), every other property pinned (section 11). `pct=` gives the width as a percentage (offset type Percent).

**`gf.chamfer(x, d, *, edges=None)`** -- the CAD chamfer of distance `d` on the selected edges (`None`: the feature
edges): the Bevel modifier with one segment, offset type Offset, width `d`, loop slide off, no rolling-ball snap;
corners follow CAD kernel rules (a corner of three selected edges becomes the triangle through the three face points
or a planar quad; the classes that need n-sided fillings, reflex two-edge corners, tangential continuations into
unselected edges, curved faces at corners are refused: `refuse:chamfer(<reason>)`, event `chamfer:chamfer_corner`).

**`gf.shell(x, t, *, open=None)`** -- the CAD shell with arc joins: walls of thickness `|t|` inside the surface for
`t > 0`, outside for `t < 0`; `open` is a face selector of the faces removed (`None`: a closed hollow body). First a
mitred construction: the open faces deleted, exact offset positions per smooth region (the removed faces' planes at
the rim), Blender's Solidify for the topology with every input pinned, the copies moved to the exact offsets, then
verified. Where that construction cannot hold (a parting edge needs an arc join, a fold, a knife edge, an apex), the
shell is the exact boolean of closed operands inside the `|t|`-neighbourhood of the kept surface: a slab per smooth
region, a circular sector of radius `|t|` per parting edge (64 segments per turn), a ball sector per all-parting vertex;
`t > 0`: x intersected with their union; `t < 0`: their union minus x. The result is checked (closed 2-manifold,
offsets at `|t|` within 0.0001 x diagonal plus the arc chord) and refused otherwise (`refuse:shell(<reason>)`:
`thick`, `fold`, `corner`, `seam`, `rim`, `boolean`, `arc`, `ambiguous`). An empty `open` selection: x unchanged and
`shell:empty_sel`.

**`gf.thicken(x, t, *, offset=-1, even=False)`** -- Blender's Solidify modifier on a copy of x: thickness `t`, offset
`offset` (-1: the slab on the side away from the normals, 1: towards them), even thickness `even`, rim on, every other
input pinned (a zero thickness adds nothing). On a fresh curve-object sweep with default options: the replay of 6.3.

### 8.7 Modifiers

Each word applies one Blender modifier to a world-frame copy of its input; every property the word does not set is
pinned (section 11).

| word | modifier | the word sets |
|---|---|---|
| `gf.subsurf(x, levels, *, simple=False)` | Subdivision Surface | `levels`, `render_levels` = `levels`, Catmull-Clark (Simple when `simple`); `levels = 0`: x unchanged |
| `gf.bend(x, angle, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` | Simple Deform, Bend | `angle`, deform axis, origin = an empty at `at` with `rotation` |
| `gf.taper(x, factor, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` | Simple Deform, Taper | `factor`, deform axis, origin as above |
| `gf.twist(x, angle, *, axis='Z', at=(0, 0, 0))` | Simple Deform, Twist | `angle` (a point at height h along the axis from `at` turns by `angle x h / extent`), limits (0, 1), counter-clockwise seen from +axis |
| `gf.curve_deform(x, path, *, axis='POS_X', at=(0, 0, 0), rotation=(0, 0, 0))` | Curve | object = the path curve object placed at `at` / `rotation`, deform axis |
| `gf.remesh(x, voxel=None, *, mode='voxel', adaptivity=0, depth=4, remove_disconnected=True, preserve_volume=False)` | Remesh | voxel mode: voxel size, adaptivity; `mode='sharp'` / `'smooth'` / `'blocks'`: the octree modes, octree depth `depth`, remove disconnected; `preserve_volume=True`: Blender's voxel remesh operator with volume preservation |
| `gf.smooth(x, *, factor=0.5, iterations=1)` | Smooth | factor, repeat, all axes |
| `gf.displace(x, tex, strength, *, direction='normal', midlevel=0.5)` | (below) | |
| `gf.ripple(x, height, width, *, speed=0.25)` | Wave | height, width, speed, narrowness 1.5, radial (X and Y) from the value's origin, cyclic, along +Z, evaluated at time 1 (`time_offset` = the scene frame, 1, minus that time) |
| `gf.triangulate(x, *, quad='shortest_diagonal')` | (the Triangulate node) | Quad Method `quad` (`beauty`, `fixed`, `fixed_alternate`, `shortest_diagonal`, `longest_diagonal`), N-gon Method Beauty |

**`gf.displace(x, tex, strength, *, direction='normal', midlevel=0.5)`** -- every vertex moved by
`(t - midlevel) x strength` along its normal or along `direction` (`'x'`, `'y'`, `'z'`), or by
`(rgb - midlevel) x strength` as XYZ (`direction='rgb_to_xyz'`), `t` read at the vertex's world position. With
`gf.noise`: a geometry-node Set Position chain; with `gf.tex.<kind>`: the Displace modifier with that texture
(texture coordinates Local on the world-frame copy).

**`gf.blend(parts, *, voxel, radius)`** -- the smooth union of closed bodies: each part realised and converted to an SDF
grid (Mesh to SDF Grid, voxel size `voxel`, band width `3 + ceil(radius / voxel)`), the grids united (SDF Grid
Boolean), then closed by a ball of radius `radius`: Grid to Mesh at threshold `+radius`, Mesh to SDF Grid, Grid to
Mesh at `-radius`. Refused: a part that is not a closed mesh (`refuse:blend(open)`), a band over 64 voxels
(`refuse:blend(band)`), more than 2e6 estimated narrow-band voxels (`refuse:blend(voxels)`).

### 8.8 Mesh edits

The edit words realise their input, which must be a mesh (a curve, point cloud or volume component raises
`TypeError`); an empty input is edited as one (event `<word>:empty_input`).

**`gf.attr(x, name, value, *, domain='point')`** -- the Store Named Attribute node: a number (bool, int or float), three
numbers, or a geometry-node field on every element of `domain` (`point`, `edge`, `face`, `corner`, `curve`,
`instance`); a constant's Python type gives the attribute's type (`bool` BOOLEAN, `int` INT, `float` FLOAT, three
numbers FLOAT_VECTOR). Built-in attribute names keep their own domain and type (`words/query.py` `IMPLIED`):
`crease_edge`, `bevel_weight_edge` (edge, FLOAT); `sharp_edge` (edge, BOOLEAN); `crease_vert`, `bevel_weight_vert`,
`radius`, `tilt` (point, FLOAT); `material_index` (face, INT); `sharp_face` (face, BOOLEAN). A FLOAT name stores a
number constant as `float(value)` -- an `int` and a `float` of one value alike -- and refuses a `bool`; an INT name
takes an integer only, a BOOLEAN name a `bool` only (`_builtin_const`). Reserved names (`position`, names beginning
`.` or `gf_`, the curve and instance built-ins) raise.

**`gf.delete(x, sel, *, domain=None, mode='all')`** -- the Delete Geometry node on the selector's domain (a face selector:
FACE; an edge selector: EDGE; a domain-free selector: POINT, or `domain=`). Mode `all`: POINT removes the selected
points and every edge and face using one; EDGE the selected edges, the faces using one, then the points no remaining
edge uses; FACE the selected faces, then the edges and points no remaining face uses. `mode='edge_face'` /
`'only_face'`: the node's other modes.

**`gf.extrude(x, sel, offset, *, direction='normal', individual=False, domain=None)`** -- the Extrude Mesh node on the
selector's domain (faces: Faces, edges: Edges, a domain-free selector: Faces, or `domain=`), Offset = the element
normal or the unit `direction` (an axis name or a 3-vector), Offset Scale = `offset`, Individual = `individual`
(faces only).

**`gf.bisect(x, plane_at, normal, *, keep='+', fill=False)`** -- `bmesh.ops.bisect_plane` over everything, the plane
through `plane_at` with `normal` (an axis name: its unit vector), on-plane distance 0.0001; `keep='+'` keeps the side the
normal points to, `'-'` the other, `'both'` only cuts; `fill=True` closes the cut (triangle fill of the cut edges
without beauty, with dissolve, on the plane normal; one n-gon per simple loop).

**`gf.subdivide(x, cuts, *, edges=None)`** -- `bmesh.ops.subdivide_edges` of the selected edges (`None`: all) with
`cuts` cuts, grid fill on, smooth 0, quad corner type Straight Cut, every other parameter pinned (= edit-mode
Subdivide).

**`gf.bridge(a, b, *, segments=1)`** -- a and b joined (a's elements first); each must have exactly one open boundary
loop; `bmesh.ops.bridge_loops` (merge off, merge factor 0.5); `segments > 1`: the bridge subdivided by
`subdivide_edgering` (`segments - 1` cuts, linear interpolation, smooth 0): straight bands.

**`gf.orient(x)`** -- `bmesh.ops.recalc_face_normals` on every face: each connected part wound consistently, outward.

**`gf.parts(x)`** -- immediate: the connected parts (Mesh Island) of x as a list of values, sorted by their bounding-box
min corner (lexicographic; ties by max corner, vertex and face counts, sorted coordinates); `[]` for an empty value.

### 8.9 Queries

All immediate.

**`gf.bounds(x)`** -- `(lo, hi)`, two float64 arrays of shape (3,): the world axis-aligned bounding box of x's realised
points (mesh points, evaluated curve points, point-cloud positions). An empty value raises `ValueError`.

**`gf.count(x)`** -- the number of points of x (mesh, curve control and point-cloud points); 0 when empty.

**`gf.distance2d(a, b)`** -- 0 when the two regions' areas meet (overlap, touch, containment), else the smallest
boundary-to-boundary distance, which is itself read as 0 when at most max(1e-06 x the joint extent, the arrangement
resolution). An empty operand raises.

**`gf.loops2d(region)`** -- the normalised region as data: `[[outer, hole, ...], ...]`, one entry per connected part
(parts touching at a point are separate), loops of `(x, y)` floats in normal form; `[]` when empty.

### 8.10 Fields and geometry nodes (layer L1)

**`gf.deform(x, fn)`** -- the Set Position node: every point of x moves to `fn(p)`, `p` its position field (`p.x`, `p.y`,
`p.z`, arithmetic, `gf.gn` math). `fn(p)` returns three components or a vector field. A curve value raises.

**`gf.noise(*, scale=5, detail=2, roughness=0.5, distortion=0, seed=None)`** -- a Noise Texture recipe (fBM,
normalised, Offset 0, Gain 1) read by `gf.displace` at the value's positions: without `seed`, 3-D noise of Scale
`scale`; with `seed=k` (an integer), 4-D noise with W = k at the position multiplied by `scale` (node Scale 1), so the
seed is not scaled with the program's lengths.

**`tex.<kind>(...)`** -- a Blender legacy texture (`bpy.data.textures`) for `gf.displace`; every property is set
(the arguments, the pins of Appendix A.4, Blender 5.0.1's defaults for the rest; 15.2 for Blender 5.2.6). The kinds
and signatures are in
Appendix A.4. Texture values are in [0, 1] except `distorted_noise` (signed) and `musgrave` (unbounded).

**`gn`** -- `gf.gn.<module>.<node>(...)` builds the Blender geometry-node or function node of that name through
bindings generated from Blender 5.0.1's node definitions (inputs by their snake-case socket names, properties by
keyword; menu values strictly as Blender spells them; under `gf-1-bpy52` with the node changes of Blender 5.2 absorbed
or, for the List nodes, refused: 15.2); `@gf.gn.fn` makes a helper a node group. A value of `gf.gn` is
a geometry or field socket usable wherever a word takes a geometry or a field.

### 8.11 Escapes (layers L2a, L2b)

**`gf.vertices(x)`** -- immediate: a float64 array (n, 3) of x's float32 vertex positions in world coordinates, in x's
native order (the order a read of the realised mesh gives). A value without a mesh component raises `TypeError`.

**`gf.with_vertices(x, V)`** -- x with the same topology, element order and attributes and the positions `float32(V)`
(`V`: shape (n, 3) in `vertices(x)`'s order, finite; else `ValueError`); construction labels are removed.

**`gf.raycast(x, origins, dirs, *, length=100)`** -- immediate: the Raycast node against x's surface (every face, both
sides): `origins` / `dirs` of shape (3,) or (n, 3), broadcast; directions normalised (a zero direction raises); ray
length `length`. Returns `(hit, location, normal)`: bool (n,), float64 (n, 3), float64 (n, 3) (zeros on a miss); one
ray gives `(bool, (3,), (3,))`.

**`gf.island(x, fn, *, read=False)`** -- `fn(bm)` runs on a `bmesh` copy of x (x never changes; inside `fn` the element
order is x's native order, lookup tables ensured); the result is the edited copy in canonical element order (6.2), its
construction labels removed. `fn` may not use `bpy`, files or object names and must return `None`; a violation raises
`IslandViolation`. A function that takes two positional parameters also gets `me`, a throwaway copy of the entry mesh.
`read=True`: `fn` only reads (a bmesh left changed raises) and its return value -- plain data -- is the word's value.

**`gf.modify(x, TYPE, **params)`** -- one Blender modifier of type `TYPE` with `params` on a world-frame copy of x,
applied. `TYPE` must be one of Appendix A.6 and every keyword one of that TYPE's keywords: another TYPE
is refused (`refuse:modify(type)`), another keyword or a value Blender refuses raises. On a curve object only
`'CORRECTIVE_SMOOTH'` is allowed (`factor`, `iterations`, `scale`), realised by the consumers that take it (`loft`
sections, `fill_grid`). Every property not given is pinned (section 11).

## 9. Selections and labels

### 9.1 Labelled programs

A program is *labelled* when its text, read statically as a whole, contains any of: a reference to `gf.fillet`,
`gf.chamfer` or `gf.shell`; a reference to a selector other than `gf.sel.sharp` (or to `gf.sel` itself); a call of a
construct word with `tag=`; or a use of `gf` other than as the root of `gf.<word>` (failing closed). In a labelled
program the construct words `solid`, `box`, `cylinder`, `cone`, `sphere`, `torus`, `tube`, `lathe` and `sweep` and
the booleans `union`, `cut` and `intersect` return *labelled* meshes: the mesh realised at that point, carrying face
attributes (tag, role, segment tag, smooth group, circle axis) and boolean seam edges. The labels are what `fillet`,
`chamfer`, `shell` and the selectors read. The labelled constructions are meant to build the same shapes; but the
realisation stops attributes captured upstream from passing through them and gives their results the realised
mesh's element order, so a program that depends on either (index-based geometry-node selections, captured
attributes) can give a different result -- occasionally also a float-level difference elsewhere -- once another part
of its text makes it labelled. Whether a program is labelled is a property of its whole text, recorded in the status
record (`gf_rt.edge_program`).

### 9.2 Selectors

A selector (`gf.sel.<name>`, Appendix A.3) is evaluated by the word that consumes it, on that word's input, in that
word's domain:

| selector | domain | selects |
|---|---|---|
| `all()` | the consumer's | every element |
| `tag(name)` | face | faces a construct call named `name` (`tag=`); an unknown name selects nothing |
| `role(name)` | face | faces of a construction role: `solid` top / bottom / side, `lathe` side / cap, `sweep` side / start / end, `box` `+X` ... `-Z` |
| `seam(a=None, b=None)` | edge | edges a boolean made where its operands met (between the parts tagged a and b when given) |
| `between(a, b)` | edge | the common edges of faces tagged a and b (segment tags reach the side faces of `solid`) |
| `parallel(axis)` | edge / face | straight edges parallel to the axis; planar faces whose normal is parallel to it |
| `perpendicular(axis)` | edge / face | straight edges perpendicular to the axis; planar faces whose normal is perpendicular to it |
| `normal(axis)` | face | planar faces whose normal is the signed axis |
| `extreme(axis)` | none (points) | the elements farthest along the signed axis (ties within `SEL_TOL`; faces by their centres, edges by midpoints) |
| `sharp(angle)` | edge | edges whose angle exceeds `angle + SHARP_MARGIN` |
| `circular()` | edge | edges on a circle, read from construction labels (circle / arc pieces; cylinder, cone, lathe circumferences; a sphere face meeting a flat face), never fitted |
| `edges_of(face_sel)` | edge | every edge of the selected faces |
| `where(fn)` | none | elements for which `fn(p)` is true: `p.x`, `p.y`, `p.z`, `p.center` (vertex positions, edge midpoints, face centres), `p.length` (edges), `p.area` (faces), as NumPy columns |

Selectors combine with `&` (both), `|` (either) and `-` (the first without the second). A domain-free selector takes
the consumer's domain; a face selector given to an edge word is not converted (write `edges_of`). Axes are
`'X'`, `'Y'`, `'Z'`, signed `'+X'`, `'-Z'` ..., or a direction; direction tests use `ANG_TOL`.

### 9.3 Soft edges

An edge between two faces of one smooth group is *soft*. Construct words write smooth groups: the side faces of a
revolution or a round cylinder-like body with at least `SMOOTH_MIN_SIDES` sides per turn are one group (fewer: a
prism, every edge a feature); spheres one group; fillet strips their own. Between faces without labels an edge is
read as soft when its turn is at most `SOFT_INFER_MAX`.

## 10. Booleans, holes, assemblies and position lists

### 10.1 Assemblies

`gf.assembly(parts)` joins its parts in list order with the Join Geometry node: no boolean, overlapping parts keep
both shells. `None` parts are dropped; no part gives `None`; one part gives that part itself. A literal list of parts
with provenance gives a value with provenance (6.3).

The part itself means the same value: `gf.assembly([x])`, for a `Mesh` or `Group` value `x`, returns `x` with its
provenance (6.3), its labels (9.1) and its standing as the direct result of the word that made it, adding no node.
`gf.assembly([x])` and `x` are interchangeable in a conforming program, and a runtime MUST give the same result for
either. *Basis:* the reference runtime's `asm.assembly` returns the one part itself, and `mc.assembly` records no
provenance of its own for a result that is one of its parts; conformance cases `eq.asm_one`, `eq.asm_one_sweep`.

### 10.2 Booleans

`gf.union(parts)`, `gf.cut(body, tools)` and `gf.intersect(parts)` are the Mesh Boolean node with the Exact solver:
union and intersection of all parts on the multi-input socket; `cut` = body minus every tool, each tool wired
separately to the multi-input socket (not joined first: overlapping tools are not a self-intersecting operand). One
part: that part, no boolean. `cut` with no tool left returns the body. `cut` and `intersect` take
`self_intersection=` and `hole_tolerant=` (the node's options; default off). A boolean that fails is the program's
error.

*Sharp edges.* Blender 5.0.1's Exact boolean writes undefined values into the sharp-edge attribute of the edges it
creates when an operand carries sharp edges. The runtime rewrites that attribute after every Exact boolean: an edge
is sharp when its two faces come from the same operand and from regions of that operand separated by its sharp edges;
edges the boolean created are not sharp. Positions, faces and element order are those of the boolean.

An empty result of a boolean (everything cut away, disjoint parts intersected) is an empty mesh; as a program's
result it is `empty-geometry`.

### 10.3 Holes

`gf.hole(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None)` drills round
holes into `body` and returns `cut(body, tools)` in one boolean. Each hole is a revolved tool (64 segments per turn),
placed by the frame (`at` = the entry point, `rotation` = its XYZ Euler angles, quarter turns exact) and drilled along
the frame's local -Z:

* **core**: diameter `d`, from the entry down to `depth`; `depth=None` is a through hole: for every entry point, past
  the body's far side along the axis and past the head, plus `THROUGH_MARGIN x` the body's bounding-box diagonal;
* **`cbore=(D, h)`**: a counterbore of diameter D and depth h at the entry;
* **`csink=(D, angle)`** or `csink=D` (angle `CSINK_ANGLE`, A.5): a countersink of top diameter D and included angle `angle`;
* **`tip`**: the included angle of a drill point below the core's full-diameter depth (`None`: a flat bottom; ignored
  for a through hole);
* the tool starts `ENTRY_MARGIN x d` above the entry (the core and counterbore walls continued straight up, the
  countersink cone along its slope) where the space within the tool's top radius above the entry is free of the body
  (tested at the axis and 8 rim points at half and full margin height), so no tool face is coplanar with the face the
  hole starts on; where it is not free, the tool starts at the entry. The hole's region never grows.

`at` may be a list of entry points: one tool per point, all cut in the one boolean. In a labelled program the tools
carry the revolution's labels (their circle axes turned by `rotation`).

*Shading*. In every program each tool's faces normal to its drilling axis (`|n . axis| > 1 -`
1e-06: a blind hole's floor, a counterbore's step, the tool's top above the entry) are flat-shaded and its
bore and cone faces smooth; the boolean carries each face's shading into the result, so a floor or a step is flat in
the GLB (its corner normals are its face normal; the bore's corner normals on the ring they share are the bore's own).
A bevel-based edge word applied to the result later (`gf.fillet`, `gf.chamfer`) passes the flag on: the faces of its
strip on the side of a flat floor or step are flat-shaded too, as next to a `gf.cut` tool's flat cap (its positions,
triangles and their order are the same either way). Shading is no part of `h_geo` (12.1) and no word's geometry
depends on it: for a program that reads neither face shading nor corner-domain normals, positions, triangles and their
order are the same either way; only the GLB's normals and its vertex count (a flat face's ring vertices split from
the bore's) differ. A program that reads them after `gf.hole` -- *Is Face Smooth*
(`gf.gn.geo.input_shade_smooth()`), or `gf.gn.geo.input_normal(legacy_corner_normals=False)` evaluated on the corner
domain -- can build other geometry (a `gf.gn.geo.delete_geometry` of the smooth faces keeps a blind hole's floor).
*Basis:* the hole word's `_flat_axis_faces` (`words/cad_shell.py`), every hole tool's path;
`tests/test_hole_flat.py`.

The drilling axis and the entry test use the rotation's integer matrix whenever every angle is a whole quarter turn;
the tools are placed on 7.2's placement route. So two rotations of quarter turns with the same matrix, neither of them
a whole turn, give the same tools, axis and entry test, hence the same result: a hole drilled up from a bottom face is
`rotation=(math.pi, 0, 0)` or `(0, math.pi, math.pi)` alike. *Basis:* the hole word's axis and entry test from
`edge_ops._euler_matrix` (the integer matrix for whole quarter turns), its tools through `cad.transform` (7.2);
conformance cases `eq.qt_hole_flip_a` / `eq.qt_hole_flip_b`, `eq.qt_hole_side_a` / `eq.qt_hole_side_b`. A whole turn
other than `(0, 0, 0)`, such as `(2 * math.pi, 0, 0)`, keeps the exact axis but places the tools through float32 sine
and cosine (7.2), so it need not be the default frame bit for bit.

### 10.4 Position lists

On `box`, `cylinder`, `cone`, `sphere`, `torus`, `at=[p1, p2, ...]` -- a list whose elements are
points -- builds one part per position, each with the same size, rotation and scale, joined as
`gf.assembly([... at=p1 ..., ... at=p2 ...])` in list order: each part is placed at its own point on 7.2's placement
route, so a quarter-turn rotation of the listed parts is the exact permutation too. The one difference from a written
assembly: a result of two or more points has no provenance (6.3). A one-element list is that part, provenance
included. On `torus`, a
list of three numbers is one point. On
`box` / `cylinder` / `cone` / `sphere` the single point must be a tuple: a list of numbers there is read as a position
list and raises `TypeError`. On `hole`, `at` may be a list of entry points (10.3). Every other word refuses or raises
on a position list. The registry names these words (`AT_LIST_WORDS`).

## 11. Modifiers and their pinned inputs

No modifier inherits a Blender default implicitly: every modifier the runtime makes is first set to the values of
Appendix A.5 (Blender 5.0.1's own defaults, measured) and then given the word's own values. *Note:* the width of a
Bevel whose program writes only `segments` is therefore 0.10000000149011612 program units (Blender's float32 0.1).

## 12. Determinism and reproducibility

### 12.1 What a result depends on

A result is a function of four things only: the program text, the seed, the runtime (its files, identified by the
runtime hash of 13.1) and the profile's normative Blender (section 15). Everything else -- thread counts, the start-up
scene, the environment, the
import path, earlier programs of the process -- is pinned by section 4, with the exception of 12.3.

Two results are compared by their **geometry digest** `h_geo`: the distinct world positions (float64 of the float32
values, -0.0 read as 0.0) sorted, the triangles written with their positions' ranks, each rotated to start at its
smallest rank (winding kept), sorted; sha1 over the positions and the triangles (`tests/meshsig.py`). Equal `h_geo`
means the same oriented triangles on the same positions, whatever the order of vertices, triangles, objects and
normal splits in the file. Two runs are not compared byte for byte: the exporter's vertex order can differ between
runs of one program.

### 12.2 Required reproducibility

A conforming runtime MUST give the same `h_geo` for the same program text, seed, runtime and Blender, in a pooled or
an isolated worker, in any order of programs -- outside the tolerance class.

### 12.3 The tolerance class

A program with a `gf.loft` on the bridge construction (neither `ruled` nor `smooth`) with `cuts > 0` and three or
more sections (or sections given by a comprehension) is in the **tolerance class**: Blender 5.0.1's ring
subdivision between bridged loops visits the pairs of neighbouring loops in an order set by memory addresses, so the
float32 rounding of the shared rings follows the process's allocation history -- earlier programs, the start-up, the
batch's shape -- and a fresh process is not a fix. Its results are reproducible only approximately (below).

This document names two tolerance relations between results A and B. Positions are the float64 values of the
float32 world positions with -0.0 read as 0.0; `d` is the diagonal of the joint bounding box of A and B (1 when it is
0), `a` the larger of the two areas (at least 1e-12):

> **tol_equal(A, B)**: every distinct position of A lies within 1e-6 `d` of a position of B and every distinct
> position of B within 1e-6 `d` of a position of A; |area(A) - area(B)| <= 1e-6 `a`; and the orientation agrees:
> |volume(A) - volume(B)| <= 1e-6 max(|volume(A)|, |volume(B)|) + 1e-6 `a d` (signed volumes) and
> |varea(A) - varea(B)| <= 1e-6 `a` (vector areas, the sums of the triangles' area vectors). Two empty results are
> tol_equal; an empty and a non-empty one are not.
>
> **tol_equal_tris(A, B)**: tol_equal(A, B), and A and B have the same number of triangles.

Most variants measured for a program of this class have the same triangle count and lie within `tol_equal_tris` of
each other, in pooled and in isolated workers (each program in a process of its own). Some large lofts vary further:
in the replay of geofunc 1.0.2's change log (1,398 programs of the class), two runs of the reference runtime, each
program in a process of its own, placed the vertices of one program 6e-6 `d` apart, and the variants of 13 programs
of 20,000 to 400,000 triangles differ by up to 4e-5 `d` and by up to 192 triangles. With exactly two sections the pair
order is not address-dependent and the class does not apply. A runtime MUST reproduce the tolerance-class cases of
the conformance suite within `tol_equal_tris` (14.2) and SHOULD reproduce every other program of the class within it;
it MAY reproduce a program bit for bit.

*Note:* tools that decide whether two *different texts* build the same geometry (a rewrite of a program, the
translation of a program into GeoFunc) use `tol_equal`, the same thresholds without the count clause: two texts that
build the same surface on different float32 routes can triangulate it with one triangle more or less where a face
splits differently, every position in place -- for example 9,998 against 9,999 triangles at a position deviation of
7e-9 `d`. Text equivalence is decided by `tol_equal`; the reproduction of one text by a runtime by `h_geo` (12.2) or,
in the tolerance class, within the class's variation (above; `tol_equal_tris` for the conformance suite's cases).

### 12.4 Programs

A conforming program MUST NOT depend on: `hash()` of strings, `id()`, the iteration order of sets of strings, time,
the environment, files, or state left by another program.

### 12.5 Equivalent texts

Two conforming programs that differ only by the rewrites below MUST give the same result on a conforming runtime (12.2:
the same `h_geo`; in the tolerance class: within the class's variation, 12.3; `tol_equal_tris` for the conformance
suite's cases). Each rewrite rests on the requirement the table names, within that requirement's conditions, so a tool
may make it without executing the program. The conformance suite tests each with the cases the table names (family `eq`:
pairs of programs that must give the same triangles, and a probe of the arithmetic identities); its informative cases
record the reference runtime where 5, 7.1 and 7.2 leave a rewrite out.

| rewrite | example | rests on | cases |
|---|---|---|---|
| layout | line breaks and indentation inside brackets, spaces (`gf.` kept together, 3.3) | 3.5 | `eq.layout`, `eq.text_sel_a` / `_b` |
| local names | `body_2`, `body_3` -> `body_1`, `body_2` (the excluded names of 3.5 apart) | 3.5 | `eq.names_a` / `_b`, `eq.text_sel_a` / `_b` |
| bindings that only hold a value | `unused = .25` dropped; `b = e` then `return b` -> `return e` (the excluded names of 3.5 apart) | 3.5 | `eq.dead_literal`, `eq.return_name` |
| the entry's wrapper | `def geometry(): return make()` -> the helper `make` becomes `geometry` (no `asset_result` in its body) | 3.3, 3.5 | `eq.entry_helper` |
| keyword order | `gf.cylinder(r, segments=16, along=s)` -> `gf.cylinder(r, along=s, segments=16)` (a call `gf.<word>(...)` of a word of A.1 but `gf.modify`, never a `gf.gn` or `gf.tex` call; values without side effect, raising nothing, sharing no iterator) | 7.1 | `eq.kw_order` |
| defaults | `gf.cylinder(r, h, segments=64)` -> `gf.cylinder(r, h)`; `gf.weld(x, 1e-06)` -> `gf.weld(x)` (not `None` defaults, not `gf.remesh`'s octree keywords) | 7.1 | `eq.dflt_omitted` / `_written`, `eq.dflt_pos_omitted` / `_written` |
| integer placements | `at=(0.0, 1.0, 0)` -> `at=(0, 1, 0)`: a component of `at=` / `rotation=` / `scale=` of `box`, `cylinder`, `cone`, `sphere`, `torus` (a position list's points included) or of `gf.place` of a `Mesh` or `Group` value; never `-0.0` | 5 | `eq.num_int_place` / `eq.num_float_place` |
| arithmetic of Python numbers | `x / 8.0` -> `x / 8`; `x * math.tau` -> `x * 2 * math.pi`; `-(math.pi / 2)` -> `-math.pi / 2`; `X / 2 + X / 2` -> `X`; `-X / 2 + X / 2` -> `0.0`; `a + -b` -> `a - b`; `s - 0 * math.sin(t)` -> `s` (the identities of 5, within their bounds) | 5 | `eq.arith_probe`, `eq.arith_canonical` / `_source` |
| one-part assembly | `gf.assembly([x])` -> `x`, `x` a `Mesh` or `Group` value | 10.1 | `eq.asm_one`, `eq.asm_one_sweep` |
| quarter-turn spelling | `rotation=(0, math.pi, math.pi)` -> `rotation=(math.pi, 0, 0)`, on 7.2's placement route (not a drafted `gf.solid`, not the lathe of a curve-object profile about `Z`, not a primitive whose provenance reaches `bevel`, `subsurf`, `thicken`, `bend`, `taper` or `curve_deform`, 6.3) and in the frame of `gf.hole`, neither rotation a whole turn | 7.2, 10.3 | `eq.qt_cone_a` / `_b`, `eq.qt_hole_flip_a` / `_b`, `eq.qt_hole_side_a` / `_b` |

Not on this list: the integer spelling of an integer-valued float anywhere else; 5 makes the int / float reading
normative only for the placements above. Elsewhere (`gf.sphere(1.0)` -> `gf.sphere(1)`) a value's type can matter
(the value of `gf.attr`, texts with geometry-node values), so such a rewrite needs the rewritten program executed.

An arithmetic rewrite holds where its operands are Python numbers within the bounds of 5. A tool makes one only where
the text shows this. For a divisor `N.0` (`x / 8.0` -> `x / 8`): a numerator that is a constant expression (literals,
`math` constants and arithmetic of these) anywhere but in a text that reads names dynamically; a numerator that
involves names only when those names are shown to hold Python numbers (module constants bound once, a loop variable
over `range` or a tuple of literals, a parameter that every call passes numbers) and the text uses no geometry-node
values (`gf.gn`, `gf.tex`, `gf.deform`, a decorator, a radius given as a function) and no `class` or
`nonlocal`. The flat `x * 2 * math.pi` for `x * math.tau` needs `x` shown the same way (`x * (2 * math.pi)` needs
nothing: the same double); `X / 2 + X / 2` -> `X`, `-X / 2 + X / 2` -> `0.0` and `s - 0 * t` -> `s` need values the
text fixes (literals, `math` constants, module constants bound once). *Note:* these requirements are what make the
rewrites safe without
execution: a runtime that broke one would change the result of the texts a rewrite wrote while the texts stay the
same. A release that changes the runtime's code replays a reference set (13.1), which holds such texts.

## 13. Versions and profiles

### 13.1 Version axes

| axis | identifies | changes when |
|---|---|---|
| specification | the language | the language changes: words, signatures, semantics |
| spelling | the rules of program text (section 3) | the rules of program text change |
| registry | the vocabulary registry | the vocabulary registry changes |
| profile | the table of operation versions a runtime executes, and the normative Blender it executes them on (section 15) | that table or that Blender changes |
| runtime | the runtime's code: `runtime_sha256()` = sha256 over `<path>\0<sha256 of the file>\n` of every runtime file in sorted path order -- every file Blender loads, data included (the core's data, the runner, the font store and the registry's word table `registry_data/`) | any byte of the code Blender loads changes |
| package | the geofunc release (`geofunc <major>.<minor>.<patch>`) | a release |

*Note:* `geofunc.fingerprint()`, which a run records beside the release, is a digest of the `.py` files of the
installed package -- the runtime payload's included -- and of no data file: not of the registry's word table
(`registry_data/words_v1.literal`), the fonts, the licence texts or the payload's baseline record (`CHANGES.json`). The
digests that cover data files are the runtime hash above (every runtime file) and the payload's package hash
(`package_sha256` of its manifest: every file of the payload); the reference host records both in a run's
`runtime.json`.

The values of this edition:

| axis | value |
|---|---|
| specification | `GeoFunc 1.1` |
| spelling | `gf4` |
| registry | `1.0` |
| profile | `gf-1` (Blender 5.0.1, the default runtime) and `gf-1-bpy52` (Blender 5.2.6 as the `bpy` module) |
| runtime | `gf-1`: the reference runtime (13.2), `geofunc.runtime_sha256()` of geofunc 1.0.1, `3a0ad335031965df7e3e3efd8518e9d745ba41fd66eb4a4418bc2e7af0ec80a9`; geofunc 1.0.2's runtime, `1966cd07e5aa22d762b6e4428fbc4f41951d965f9c3436df65935ca9dd3e78e7`, and geofunc 1.1.0's, `00494195f4a6a5b4602657416e993ac2aff69ca59de0042f5f141a9c7b03108a`, keep the profile (13.2). `gf-1-bpy52`: geofunc 1.1.0's runtime |
| package | `geofunc 1.0.1` (the reference runtime of `gf-1`); `geofunc 1.0.2`; `geofunc 1.1.0` (both profiles) |

Operation versions profile `gf-1` names: `fillet` v1, `bevel` v0, `chamfer` v1, `gn` gen-deep, `sweep` v1, `solid` v1, `loft` v1, `shell` v2, `hole` v2, `lathe` v1; every other word runs `v0` when it has that version, else its first version. Profile `gf-1-bpy52` names the same operation versions; it executes them on Blender 5.2.6 (section 15.2).

A word's *operation version* (`v0`, `v1`, `v2`) is chosen by the profile, never by the text. Profile names are
permanent: a release that changes how any word builds its geometry gets a new profile name and a new minor version of
the specification; a release that changes the runtime's code but no word's geometry keeps the profile and records,
with its runtime hash, a replay showing that every program of a reference set outside the tolerance class gives the
same `h_geo` as before, and that the programs of the class stay within the variation the previous runtime shows
between its own runs (12.3). geofunc 1.1.0 is both: under `gf-1` it changes no word's geometry (its replay against
1.0.2 is in `CHANGES.json`), and it adds the profile `gf-1-bpy52` -- `gf-1`'s operation versions on another Blender,
which builds other meshes for a share of programs (`CHANGES.json`: the replay of `gf-1-bpy52` against `gf-1`) --
hence a new profile name and this new minor version of the specification.

### 13.2 The reference runtime

The reference runtime of `gf-1` is the runtime payload of geofunc 1.0.1 (`geofunc.runtime_sha256()` =
`3a0ad335031965df7e3e3efd8518e9d745ba41fd66eb4a4418bc2e7af0ec80a9`) on Blender 5.0.1; the conformance suite's golden
file of `gf-1` (14.2) holds its results. A later payload's `_runtime/CHANGES.json` records that baseline -- version
1.0.1 and its runtime hash -- and every change since, each with the replay 13.1 asks for, and `geofunc doctor` checks
the payload against it. geofunc 1.0.2's runtime (`1966cd07e5aa22d762b6e4428fbc4f41951d965f9c3436df65935ca9dd3e78e7`)
changes the runtime's code and no word's geometry: the curve objects of `gf.spiral` and of `gf.lathe` of a curve
object are made by geofunc's own code (written with reference to the add-on's source; NOTICE 2f) instead of Blender's
former "Extra Objects" add-on (8.2, 8.3). Its replay (change `own-curve-objects`, 7,345 programs, run on a pre-release
build that differs from that runtime only in comments and docstrings; CHANGES.json) gives the reference runtime's
`h_geo` on every program of the set outside the tolerance class (5,947). Inside it the results stay within the class's
measured variation (12.3), and 15 programs that the reference runtime reproduces exactly are shifted on 1.0.2 -- 14
within `tol_equal_tris`, one by 1.9e-6 `d` (CHANGES.json). The runtime conforms at R1 against the reference runtime's
golden file. geofunc 1.1.0's runtime (`00494195f4a6a5b4602657416e993ac2aff69ca59de0042f5f141a9c7b03108a`) keeps `gf-1`
likewise on Blender 5.0.1 -- every part of it that adapts to Blender 5.2 is taken on Blender 5.2 only, so on Blender
5.0.1 the code that runs is 1.0.2's -- and is the reference runtime of `gf-1-bpy52` on Blender 5.2.6 as the `bpy`
module, whose results the golden file of `gf-1-bpy52` holds.

### 13.3 Compatibility

Under the profile `gf-1`, every conforming program outside the tolerance class gives the same `h_geo` on every later
runtime that keeps the profile (13.1); a program of the class gives a result within the class's variation (12.3); so
does every program under `gf-1-bpy52` from this edition on. The two profiles are different profiles: a result records
the one it was made under (the status record's `gf_profile`), and the replay in `CHANGES.json` says which programs keep
their `h_geo` from one to the other. A change a program can observe comes with a new version of geofunc and is listed
in its change log.

## 14. Conformance

### 14.1 Programs

A program conforms at layer L when it satisfies section 3 with the constructs of layers up to L.

### 14.2 Runtimes

The conformance suite (`tests/conformance/`) holds:

* **cases** -- programs written for the suite, at least one per word, texture kind and selector of the vocabulary,
  plus the edge semantics of this document (placement, anchors, position lists, empty values, booleans, holes,
  labels, refusals, errors, the namespace, seeds, the process state, confinement, the status record, the equivalent
  texts of 12.5), each with analytic expectations where this document fixes the result;
* **a golden file per profile** -- per case the reference result of the reference runtime (13.2) under that profile
  (`golden/blender-5.0.1.json`: `gf-1`; `golden/blender-5.2.6.json`: `gf-1-bpy52`): success or failure kind, `h_geo`,
  GLB vertex count, and for the tolerance class the reference mesh.

Tiers: `core` (the language: required), `reserved` (names and keywords of Appendix A.2: informative), `informative`
(the reference runtime's behaviour where this document leaves it open).

A runtime conforms at level

* **R1 (language)** under a profile when every `core` case passes: its expectations hold and its result equals that
  profile's golden record (`h_geo` and GLB vertex count, or `tol_equal_tris` for the tolerance class; for a failure,
  the same failure kind);
* **R2 (hardened)** when it is R1 and every confinement case passes in its default configuration.

### 14.3 Equality levels

From the strictest; each level implies the next.

| level | holds when | decides |
|---|---|---|
| `identical` | the exported arrays are equal (positions and triangles in file order) | -- (two runs of one program need not be identical: 12.1) |
| `order_only` | the same `h_geo` (12.1): the same oriented triangles on the same positions | the reproduction of a program outside the tolerance class (12.2); the suite's golden check adds the GLB vertex count |
| `tol_equal_tris` | 12.3 | the reproduction of a tolerance-class program (12.3) and its golden check |
| `tol_equal` | 12.3: `tol_equal_tris` without the count clause | whether two different texts build the same geometry (12.3, note) |

A runtime conforms by `order_only` outside the tolerance class and by `tol_equal_tris` on the tolerance-class cases
of the conformance suite (12.3). `tol_equal`, and
any looser relation a tool may use (a surface-distance or Chamfer bound), is a relation between program texts, never a
conformance level of a runtime.

## 15. The normative Blenders

Each profile names one normative Blender, and a runtime that executes a profile MUST refuse any other Blender version
for it. The geometry of a word is defined by that build; a later Blender may change node algorithms, operator defaults
or float rounding, so a runtime on another Blender is a different runtime and conforms only after the whole
conformance suite and a full replay of a reference set give the same digests -- or it is another profile.

### 15.1 `gf-1`: Blender 5.0.1

The normative Blender of `gf-1` is **Blender 5.0.1** (the official build of 2025-12-16, build hash `a3db93c5b259`; its
Python is CPython 3.11.13 with NumPy 1.26.4). The in-process `bpy` module of PyPI (`bpy==5.0.1`, CPython 3.11) is a
different build of the same version; it is not a normative runtime of `gf-1`.

### 15.2 `gf-1-bpy52`: Blender 5.2.6 as the `bpy` module

The normative Blender of `gf-1-bpy52` is **Blender 5.2.6 as the `bpy` module**: PyPI's `bpy==5.2.6` (build hash
`7ff2de0bb2c1`, branch `blender-v5.2-release`), imported by CPython 3.13.18 (python-build-standalone 20261211) with
NumPy 2.5.5 and TBB's scalable allocator preloaded (the malloc proxy of PyPI's `tbb==2023.2.0`) -- the environment
`geofunc setup` installs, every wheel from a hash-locked list. The reference runtime accepts a runtime directory only
when `geofunc setup` made it (its stamp and its record of this lock), its `bpy`, NumPy and `tbb` are at the lock's
versions, and its Python reports that Blender, a CPython 3.13, that NumPy and the allocator (`geofunc doctor` warns
about any other distribution in it); never a Blender binary. When no runtime of `geofunc setup` is found, it accepts on
the same terms the environment it runs in, where `pip install "geofunc[bpy]"` puts the lock's `bpy`, NumPy and `tbb`.

The module has no command line; the reference runtime starts it through `_runtime/bpy_blender.py`, which keeps the
meaning of the binary's options (4.1): it binds the process to one CPU before Blender starts, so that Blender's task
scheduler runs one thread (a thread pool the module starts with as many threads as the machine has CPUs does no
geometry work: measured), preloads the allocator and sets `PYTHONHASHSEED=0` (one exec of itself when they are not in
place: the module's own allocator is the C library's, whose addresses -- which order the loops of 12.3 -- shift with
everything allocated before, even the length of the output path), and runs the runner as `--python` does. The
tolerance class (12.3) is the same; its variants follow the runtime's installation directory instead of the output
path. Blender's own thread count in the module stays the machine's online CPU count (the module takes no `-t`, and a
cpuset does not change that count); the golden records of `gf-1-bpy52` (14.2) were checked on machines with 32, 64 and
112 online CPUs, each worker bound to one CPU, and are the same on all three but for the tolerance class.

**The nodes Blender 5.2 changed.** Between Blender 5.0.1 and 5.2.6, 22 node types of the bindings' set changed and one
was removed (their properties, sockets and defaults, compared node by node; no modifier the runtime makes changed and
no bmesh operator was removed). Under `gf-1-bpy52` the runtime keeps GeoFunc 1.0's meaning:

| node | Blender 5.2.6 | the runtime |
|---|---|---|
| List (`GeometryNodeList`) | removed | `gf.gn.geo.make_list` refuses (`NotImplementedError`) |
| Get List Item | `data_type` replaced by `socket_type` / `structure_type` | `gf.gn.geo.list_get_item` refuses likewise |
| Compare | builds only the sockets of its data type and mode (one `A`, one `B`) | finds `A` / `B` by data type; an integer comparison's former, unused `Epsilon` is absorbed |
| Mix | float `Factor` default 1.0 | 0.5, 5.0.1's, when a binding leaves it unset |
| Switch, Index Switch | default type `FLOAT` | `GEOMETRY`, 5.0.1's, when unset (the bindings resolve the type from their inputs) |
| String to Curves | its properties became menu and font sockets (`pivot_mode` the socket `Pivot Point`); pivot default `Midpoint`; a `Word` output | the binding's values written to the sockets, `pivot_mode` to `Pivot Point`; pivot `Bottom Left`, 5.0.1's, when unset |
| Vector | new property `vector_dimensions` (default 3) | 3 |
| Realize Instances | new property `realize_to_point_domain` (default off) | off |
| Random Value | builds the sockets of its data type only (`Probability` for `BOOLEAN` only) | the bindings name the sockets of their data type: unchanged |
| Rotate Euler | `Axis` / `Angle` only in `AXIS_ANGLE` mode | unchanged (a value bound to a socket the mode does not have is absorbed, as for a disabled one) |
| Fill Curve, Subdivision Surface, Capture Attribute, Find in String | new inputs `Fill Rule` (even-odd), `Quality` (3), `Selection` (true), `Mode` (from start) | left at their defaults, which are 5.0.1's behaviour (measured for the first two) |
| String to Value, Value to String | new inputs `Base` (10), `Padding` (0) | left at their defaults: 5.0.1's decimal text |
| UV Unwrap, UV Pack Islands | new inputs `Iterations` (10), `No Flip` (off); `Bottom Left` / `Top Right` (the unit square) | left at their defaults: 5.0.1's behaviour |
| Set Grid Background | new input `Update Inactive` (off) | left at its default |
| Camera Info | `Sensor` / `Shift` outputs written as 2-D vectors | -- (no word reads a camera) |
| Curve Handle Type Selection, Set Handle Type | the handle-mode set listed in another order | -- (the same set) |

The 15 node types outside the generated tables (group input and output, frame, reroute, the closure and bundle nodes,
and four shader-tree nodes) did not change. Every modifier the runtime makes is written with 5.0.1's defaults as before
(section 11), and no legacy texture kind changed. The UV sphere's canonical element order (4.2) is kept through 5.2's
operator functions. Of the Blender operators the runtime calls, Blender 5.2.6 removed none, and two gained an option:
the glTF exporter's meshopt compression, off by default (the files are written as before), and
`object.transform_apply`'s `corrective_flip_normals`, on by default: applying a negative scale reverses the faces'
winding, which Blender 5.0.1 left as it was. Under `gf-1-bpy52` the runtime calls the operator with the option off
unless a call names it, so a route that applies a negative scale -- the MeshCoder routes apply the scale a program
gives them -- keeps 5.0.1's orientation (a program in the permissive namespace that names the option gets it).

**What else a program sees.** Programs are Python text run by the runtime's interpreter, so under `gf-1-bpy52`:

* Python is CPython 3.13 instead of 3.11: a comprehension nested in another comprehension whose iterable is a
  comprehension binding a name the outer body also reads raises `UnboundLocalError` (CPython 3.12's inlined
  comprehensions, PEP 709); error texts in `status["error"]` follow 3.13.
* NumPy is 2.5.5 instead of 1.26.4: NumPy 1 names that NumPy 2 removed (`np.float_`, `np.Inf`, `np.NaN`,
  `np.product`, ...) raise `AttributeError`; Python scalars promote by NEP 50; `copy=False` means never copy.
* `hash()` of `str` / `bytes` is fixed (`PYTHONHASHSEED=0`); 4.4 still forbids depending on it.
* The process is bound to one CPU, and its environment holds the variables of 4.1.

Blender 5.2.6 also rounds some floats otherwise (a whole turn off 7.2's exact route, `rotation=(2 * math.pi, 0, 0)`,
leaves a box's corners where they are, which Blender 5.0.1 moved by about 4e-7: conformance case `eq.qt_whole_turn`)
and splits some faces into other triangles, and its Exact boolean differs on coincident or tangent operands -- in
the result's faces, and for some programs only in the orientation it gives a part of them: the same triangles, some
the other way round (in 10 of 20 sampled programs of this kind the first statement whose result differs is such a
boolean, its operands overlapping, touching or open and the same under both Blenders; the others were not located;
no option of the node or modifier changed); `CHANGES.json` records, for the training corpus, which programs keep their
`h_geo` from `gf-1` and which change, fail or run.
---

## Appendix A. Tables

### A.1 Signatures

| section | word | signature | result | version |
|---|---|---|---|---|
| 5.1 | `line` | `gf.line(p0, p1, *, tag=None)` | Profile | v0 |
| 5.1 | `arc` | `gf.arc(r, start, sweep, *, at=(0, 0), tag=None)` | Profile | v0 |
| 5.1 | `circle` | `gf.circle(r, *, at=(0, 0), segments=64, tag=None)` | Profile | v0 |
| 5.1 | `rect` | `gf.rect(w, h, *, at=(0, 0), radius=0, angle=0, tag=None)` | Profile | v0 |
| 5.1 | `polygon` | `gf.polygon(points, *, tag=None)` | Profile | v0 |
| 5.1 | `superellipse` | `gf.superellipse(w, h, *, exponent=2.6, segments=48, at=(0, 0), tag=None)` | Profile | v0 |
| 5.1 | `ellipse` | `gf.ellipse(rx, ry, *, at=(0, 0), angle=0, start=None, sweep=None, tag=None)` | Profile | v1 |
| 5.1 | `spline` | `gf.spline(points, *, closed=False, start_tangent=None, end_tangent=None, param='centripetal', span=None, tag=None)` | Profile | v1 |
| 5.1 | `text` | `gf.text(s, size, *, at=(0, 0), angle=0, font='bfont', align='center', tag=None)` | Profile | v1 |
| 5.1 | `round_corners` | `gf.round_corners(curve, r, *, segments=8, mode='radius')` | Profile | v0 |
| 5.1 | `offset2d` | `gf.offset2d(profile, d, *, join='round', d2=None)` | Profile | v1 |
| 5.1 | `union2d` | `gf.union2d(a, b)` | Profile | v1 |
| 5.1 | `cut2d` | `gf.cut2d(a, b)` | Profile | v1 |
| 5.1 | `intersect2d` | `gf.intersect2d(a, b)` | Profile | v1 |
| 5.1 | `buffer2d` | `gf.buffer2d(region, d)` | Profile | v1 |
| 5.2 | `bezier` | `gf.bezier(points, *, handles='V', radius=None, closed=False, resolution=None, at=None, rotation=None, scale=None, offset=None)` | Path | v0 |
| 5.2 | `qbezier` | `gf.qbezier(p0, p1, p2, *, segments=12)` | Path | v0 |
| 5.2 | `helix` | `gf.helix(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0))` | Path | v1 |
| 5.2 | `spiral` | `gf.spiral(r=0.5, dz=0.5, turns=5, *, direction='COUNTER_CLOCKWISE', at=(0, 0, 0), rotation=(0, 0, 0))` | Path | v0 |
| 5.3 | `solid` | `gf.solid(profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, twist_angle=0, join='round', tag=None)` | Mesh | v1 |
| 5.3 | `lathe` | `gf.lathe(profile, *, angle=2 * math.pi, axis='Z', radius=None, at=(0, 0, 0), rotation=(0, 0, 0), segments=64, tag=None)` | Mesh | v1 |
| 5.3 | `sweep` | `gf.sweep(path, profile, *, caps=False, frame=None, tilt=0, corner=None, tag=None)` | Mesh | v1 |
| 5.3 | `tube` | `gf.tube(path, r=None, *, segments=16, caps=True, closed=False, samples=12, interp='catmull_rom', corner='fillet', corner_radius=0, corner_segments=8, profile=None, up=(0, 0, 1), tag=None)` | Mesh | v0 |
| 5.3 | `loft` | `gf.loft(sections, *, caps=False, smooth=False, samples=8, cuts=0, smoothness=0, shape=0, interp='SURFACE', flip=False, ruled=False, tag=None)` | Mesh | v1 |
| 5.3 | `fill` | `gf.fill(profile, *, tag=None)` | Mesh | v0 |
| 5.3 | `fill_grid` | `gf.fill_grid(loop, *, span=None, tag=None)` | Mesh | v0 |
| 5.3 | `hole` | `gf.hole(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None)` | Mesh | v2 |
| 5.4 | `box` | `gf.box(size, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), tag=None)` | Mesh | v0 |
| 5.4 | `cylinder` | `gf.cylinder(r, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)` | Mesh | v0 |
| 5.4 | `cone` | `gf.cone(r1, r2, h=None, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), along=None, segments=64, tag=None)` | Mesh | v0 |
| 5.4 | `sphere` | `gf.sphere(r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=32, rings=16, tag=None)` | Mesh | v0 |
| 5.4 | `icosphere` | `gf.icosphere(r, *, subdivisions=2, at=(0, 0, 0), tag=None)` | Mesh | v1 |
| 5.4 | `torus` | `gf.torus(R, r, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), segments=48, rings=12, tag=None)` | Mesh | v0 |
| 5.4 | `grid` | `gf.grid(size, nu, nv, *, at=(0, 0, 0), rotation=(0, 0, 0), tag=None)` | Mesh | v1 |
| 5.4 | `mesh` | `gf.mesh(V, F, *, edges=None, tag=None)` | Mesh | v0 |
| 5.4 | `circle_ring` | `gf.circle_ring(r, *, segments=32, at=(0, 0, 0))` | Mesh | v1 |
| 5.4 | `isosurface` | `gf.isosurface(grid, level, *, spacing=(1, 1, 1), origin=(0, 0, 0), tag=None)` | Mesh | v1 |
| 5.5 | `place` | `gf.place(x, *, at=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), matrix=None)` | Mesh | v0 |
| 5.5 | `assembly` | `gf.assembly(parts)` | Mesh | v0 |
| 5.5 | `union` | `gf.union(parts)` | Mesh | v0 |
| 5.5 | `cut` | `gf.cut(body, tools, *, self_intersection=False, hole_tolerant=False)` | Mesh | v0 |
| 5.5 | `intersect` | `gf.intersect(parts, *, self_intersection=False, hole_tolerant=False)` | Mesh | v0 |
| 5.5 | `hull` | `gf.hull(parts)` | Mesh | v0 |
| 5.5 | `weld` | `gf.weld(x, distance=1e-06)` | Mesh | v0 |
| 5.5 | `flip` | `gf.flip(x)` | Mesh | v0 |
| 5.5 | `mirror` | `gf.mirror(x, *, plane='X', keep=True, merge=None)` | Mesh | v0 |
| 5.5 | `array` | `gf.array(x, count, step)` | Mesh | v0 |
| 5.5 | `polar` | `gf.polar(x, count, *, axis='Z', angle=2 * math.pi, center=(0, 0, 0))` | Group | v1 |
| 5.5 | `instances` | `gf.instances(item, *, at=None, rotation=(0, 0, 0), scale=(1, 1, 1))` | Mesh | v0 |
| 5.5 | `scatter` | `gf.scatter(surface, item, density, *, seed, rotation=None, scale=(1, 1), align='normal')` | Mesh | v1 |
| 5.6 | `fillet` | `gf.fillet(x, r=None, *, edges=None, segments=8)` | Mesh | v1 |
| 5.6 | `bevel` | `gf.bevel(x, w=None, *, edges=None, segments=8, pct=None)` | Mesh | v0 |
| 5.6 | `chamfer` | `gf.chamfer(x, d, *, edges=None)` | Mesh | v1 |
| 5.6 | `shell` | `gf.shell(x, t, *, open=None)` | Mesh | v2 |
| 5.6 | `thicken` | `gf.thicken(x, t, *, offset=-1, even=False)` | Mesh | v0 |
| 5.7 | `subsurf` | `gf.subsurf(x, levels, *, simple=False)` | Mesh | v0 |
| 5.7 | `bend` | `gf.bend(x, angle, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` | Mesh | v0 |
| 5.7 | `taper` | `gf.taper(x, factor, *, axis='Z', at=(0, 0, 0), rotation=(0, 0, 0))` | Mesh | v0 |
| 5.7 | `twist` | `gf.twist(x, angle, *, axis='Z', at=(0, 0, 0))` | Mesh | v1 |
| 5.7 | `curve_deform` | `gf.curve_deform(x, path, *, axis='POS_X', at=(0, 0, 0), rotation=(0, 0, 0))` | Mesh | v0 |
| 5.7 | `remesh` | `gf.remesh(x, voxel=None, *, mode='voxel', adaptivity=0, depth=4, remove_disconnected=True, preserve_volume=False)` | Mesh | v0 |
| 5.7 | `smooth` | `gf.smooth(x, *, factor=0.5, iterations=1)` | Mesh | v0 |
| 5.7 | `displace` | `gf.displace(x, tex, strength, *, direction='normal', midlevel=0.5)` | Mesh | v1 |
| 5.7 | `ripple` | `gf.ripple(x, height, width, *, speed=0.25)` | Mesh | v1 |
| 5.7 | `blend` | `gf.blend(parts, *, voxel, radius)` | Mesh | v1 |
| 5.7 | `triangulate` | `gf.triangulate(x, *, quad='shortest_diagonal')` | Mesh | v1 |
| 5.8 | `attr` | `gf.attr(x, name, value, *, domain='point')` | Mesh | v1 |
| 5.8 | `delete` | `gf.delete(x, sel, *, domain=None, mode='all')` | Mesh | v1 |
| 5.8 | `extrude` | `gf.extrude(x, sel, offset, *, direction='normal', individual=False, domain=None)` | Mesh | v1 |
| 5.8 | `bisect` | `gf.bisect(x, plane_at, normal, *, keep='+', fill=False)` | Mesh | v1 |
| 5.8 | `subdivide` | `gf.subdivide(x, cuts, *, edges=None)` | Mesh | v1 |
| 5.8 | `bridge` | `gf.bridge(a, b, *, segments=1)` | Mesh | v1 |
| 5.8 | `parts` | `gf.parts(x)` | list | v1 |
| 5.8 | `orient` | `gf.orient(x)` | Mesh | v1 |
| 5.9 | `bounds` | `gf.bounds(x)` | (lo, hi) | v1 |
| 5.9 | `count` | `gf.count(x)` | int | v1 |
| 5.9 | `distance2d` | `gf.distance2d(a, b)` | float | v1 |
| 5.9 | `loops2d` | `gf.loops2d(region)` | list | v1 |
| 5.10 | `deform` | `gf.deform(x, fn)` | Mesh | v1 |
| 5.10 | `noise` | `gf.noise(*, scale=5, detail=2, roughness=0.5, distortion=0, seed=None)` | Tex | v1 |
| 5.10 | `tex` | `gf.tex.<kind>(...)` | Tex | v1 |
| 5.10 | `gn` | `gf.gn.<module>.<node>(...)` | ProcNode | gen-deep |
| 5.11 | `vertices` | `gf.vertices(x)` | ndarray | v1 |
| 5.11 | `with_vertices` | `gf.with_vertices(x, V)` | Mesh | v1 |
| 5.11 | `raycast` | `gf.raycast(x, origins, dirs, *, length=100)` | (hit, loc, normal) | v1 |
| 5.11 | `island` | `gf.island(x, fn, *, read=False)` | Mesh | v1 |
| 5.11 | `modify` | `gf.modify(x, TYPE, **params)` | Mesh | v0 |

### A.2 Reserved and removed names

| word | reserved keyword options |
|---|---|
| `arc` | `closed` |
| `bevel` | `group`, `invert` |
| `bezier` | `local` |
| `bridge` | `merge`, `twist` |
| `chamfer` | `d2`, `face` |
| `count` | `domain` |
| `displace` | `coords` |
| `fill` | `mode` |
| `fillet` | `group`, `invert`, `pct` |
| `instances` | `path` |
| `loft` | `profile_shape`, `spine`, `twist` |
| `noise` | `dims`, `lacunarity`, `normalize`, `type`, `w` |
| `rect` | `closed` |
| `ripple` | `narrowness`, `time` |
| `sweep` | `radius` |
| `thicken` | `rim` |
| `twist` | `rotation` |
| `union` | `hole_tolerant`, `self_intersection` |

| name | status |
|---|---|
| `scale_elements` | removed: not part of the language (the runtime still serves it) |
| `sel.boundary` | reserved: implemented, not part of the published vocabulary |
| `sel.grow` | reserved: implemented, not part of the published vocabulary |
| `sel.loose` | removed: not part of the language (the runtime still serves it) |

### A.3 Selectors

| selector | selects |
|---|---|
| `gf.sel.all()` | every element of the consuming word's domain |
| `gf.sel.tag(name)` | the faces a construct call named with tag=name |
| `gf.sel.role(name)` | the faces of a construction role (solid top / bottom / side, lathe side / cap, sweep side / start / end, box +X ... -Z) |
| `gf.sel.seam(a=None, b=None)` | the edges a boolean made where operands met (a, b: between the parts tagged a and b) |
| `gf.sel.between(a, b)` | the common edges of the faces tagged a and b |
| `gf.sel.parallel(axis)` | straight edges / planar faces parallel to the axis |
| `gf.sel.perpendicular(axis)` | straight edges / planar faces perpendicular to the axis |
| `gf.sel.normal(axis)` | planar faces whose normal is the signed axis |
| `gf.sel.extreme(axis)` | the elements farthest along the signed axis |
| `gf.sel.sharp(angle)` | edges whose angle exceeds `angle` |
| `gf.sel.circular()` | edges on a circle: from circle / arc profile pieces or a cylinder / cone / lathe circumference |
| `gf.sel.edges_of(face_sel)` | every edge of the selected faces |
| `gf.sel.where(fn)` | the elements for which fn(p) is true (p.x / p.y / p.z / p.center, p.length on edges, p.area on faces) |

### A.4 Texture kinds

| kind | Blender texture type | signature | properties pinned besides the arguments |
|---|---|---|---|
| `blend` | BLEND | `gf.tex.blend(*, progression='linear', flip_axis='horizontal', brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `clouds` | CLOUDS | `gf.tex.clouds(size=0.25, depth=2, *, type='grayscale', basis='blender_original', hard=False, brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `distorted_noise` | DISTORTED_NOISE | `gf.tex.distorted_noise(size=0.25, distortion=1, *, basis='blender_original', distortion_basis='blender_original', brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `magic` | MAGIC | `gf.tex.magic(depth=2, turbulence=5, *, brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `marble` | MARBLE | `gf.tex.marble(size=0.25, turbulence=5, *, depth=2, type='soft', wave='sin', basis='blender_original', hard=False, brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `musgrave` | MUSGRAVE | `gf.tex.musgrave(size=0.25, *, type='multifractal', dimension=1, lacunarity=2, octaves=2, intensity=1, offset=1, gain=1, basis='blender_original', brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `stucci` | STUCCI | `gf.tex.stucci(size=0.25, turbulence=5, *, type='plastic', basis='blender_original', hard=False, brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `voronoi` | VORONOI | `gf.tex.voronoi(size=0.25, *, metric='distance', exponent=2.5, color='intensity', intensity=1, weights=(1, 0, 0, 0), brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |
| `wood` | WOOD | `gf.tex.wood(size=0.25, turbulence=5, *, type='bands', wave='sin', basis='blender_original', hard=False, brightness=1, contrast=1, saturation=1, clamp=False)` | factor_blue 1.0, factor_green 1.0, factor_red 1.0, nabla 0.025, use_color_ramp False, use_nodes False, use_preview_alpha False |

### A.5 Constants and pinned modifier inputs

| constant | value | unit | use |
|---|---|---|---|
| `WELD` | 0.0002 | length | merge / chaining distance of extrusions, faces, revolutions, frame-law sweeps and lofts |
| `SEL_TOL` | 0.0001 | length | ties of gf.sel.extreme |
| `ANG_TOL` | 0.001 | angle (rad) | direction tests of gf.sel.parallel / perpendicular / normal |
| `CIRC_TOL` | 0.001 | cosine | an edge perpendicular to its face's circle axis (gf.sel.circular) |
| `SHARP_MARGIN` | 1e-06 | angle (rad) | gf.sel.sharp(a) selects edge angles > a + SHARP_MARGIN |
| `FEATURE_EPS` | 0.0175 | angle (rad) | the smallest dihedral turn of a feature edge (fillet / chamfer edges=None) |
| `DEGENERATE_EPS` | 0.001 | angle (rad) | faces back to back (turn > pi - this) are never a feature edge |
| `SOFT_INFER_MAX` | 0.1973995923138172 | angle (rad) | the largest turn of an edge between unlabelled faces read as smooth |
| `SMOOTH_MIN_SIDES` | 8 | count | a revolution with fewer sides per turn is a prism (its edges are features) |
| `FILLET_SEGMENTS_PER_QUARTER` | 8 | count | the default fillet segments per 90 degrees of turn |
| `TURN_TOL` | 1e-06 | angle (rad) | a turn within this above a segment step counts as that step (fillet segments) |
| `CONE_TIP_MERGE` | 1e-06 | length | merge distance of a zero-radius cone end (along= form) |
| `DECOMPOSE_TOL` | 1e-09 | relative | a matrix is written as at / rotation / scale only within this |
| `SEGMENTS_MIN` | {'fillet': 1, 'chamfer': 1, 'curve': 3} | count | the least segments of fillet / chamfer / a curve |
| `LATHE_V1_FLAT` | 1e-09 | relative | gf.lathe outward test: a point profile of shoelace area <= this x extent^2 is flat |
| `LATHE_V1_TOL` | 1e-09 | relative | gf.lathe outward test: a signed volume below -this x diagonal^3 is inside out |
| `CSINK_ANGLE` | 1.5707963267948966 | angle (rad) | gf.hole |
| `ENTRY_MARGIN` | 0.01 | relative | gf.hole |
| `ENTRY_PROBE` | 8 | count | gf.hole |
| `THROUGH_MARGIN` | 0.01 | relative | gf.hole |

| modifier type | every property pinned before the word writes its own values |
|---|---|
| `BEVEL` | width = 0.10000000149011612, segments = 1, affect = 'EDGES', limit_method = 'ANGLE', edge_weight = 'bevel_weight_edge', vertex_weight = 'bevel_weight_vert', angle_limit = 0.5235987901687622, vertex_group = '', invert_vertex_group = False, use_clamp_overlap = True, offset_type = 'OFFSET', profile_type = 'SUPERELLIPSE', profile = 0.5, material = -1, loop_slide = True, mark_seam = False, mark_sharp = False, harden_normals = False, face_strength_mode = 'FSTR_NONE', miter_outer = 'MITER_SHARP', miter_inner = 'MITER_SHARP', spread = 0.10000000149011612, vmesh_method = 'ADJ' |
| `SUBSURF` | uv_smooth = 'PRESERVE_BOUNDARIES', quality = 3, boundary_smooth = 'ALL', subdivision_type = 'CATMULL_CLARK', levels = 1, render_levels = 2, use_creases = True, use_custom_normals = False, use_limit_surface = True, use_adaptive_subdivision = False, adaptive_space = 'PIXEL', adaptive_pixel_size = 1.0, adaptive_object_edge_length = 0.009999999776482582 |
| `SOLIDIFY` | solidify_mode = 'EXTRUDE', thickness = 0.009999999776482582, thickness_clamp = 0.0, use_thickness_angle_clamp = False, thickness_vertex_group = 0.0, offset = -1.0, edge_crease_inner = 0.0, edge_crease_outer = 0.0, edge_crease_rim = 0.0, material_offset = 0, material_offset_rim = 0, vertex_group = '', shell_vertex_group = '', rim_vertex_group = '', use_rim = True, use_even_offset = False, use_quality_normals = False, invert_vertex_group = False, use_flat_faces = False, use_flip_normals = False, use_rim_only = False, nonmanifold_thickness_mode = 'CONSTRAINTS', nonmanifold_boundary_mode = 'NONE', nonmanifold_merge_threshold = 9.999999747378752e-05, bevel_convex = 0.0 |
| `SIMPLE_DEFORM` | deform_method = 'TWIST', vertex_group = '', deform_axis = 'X', angle = 0.7853981852531433, limits = (0.0, 1.0), lock_x = False, lock_y = False, lock_z = False, invert_vertex_group = False |
| `CURVE` | vertex_group = '', invert_vertex_group = False, deform_axis = 'POS_X' |
| `MIRROR` | use_axis = (True, False, False), use_bisect_axis = (False, False, False), use_bisect_flip_axis = (False, False, False), use_clip = False, use_mirror_vertex_groups = True, use_mirror_merge = True, use_mirror_u = False, use_mirror_v = False, use_mirror_udim = False, mirror_offset_u = 0.0, mirror_offset_v = 0.0, offset_u = 0.0, offset_v = 0.0, merge_threshold = 0.0010000000474974513, bisect_threshold = 0.0010000000474974513 |
| `SMOOTH` | use_x = True, use_y = True, use_z = True, factor = 0.5, iterations = 1, vertex_group = '', invert_vertex_group = False |
| `REMESH` | mode = 'VOXEL', scale = 0.8999999761581421, threshold = 1.0, octree_depth = 4, sharpness = 1.0, voxel_size = 0.10000000149011612, adaptivity = 0.0, use_remove_disconnected = True, use_smooth_shade = False |
| `WELD` | mode = 'ALL', merge_threshold = 0.0010000000474974513, vertex_group = '', invert_vertex_group = False, loose_edges = False |
| `CORRECTIVE_SMOOTH` | factor = 0.5, iterations = 5, scale = 1.0, rest_source = 'ORCO', smooth_type = 'SIMPLE', invert_vertex_group = False, vertex_group = '', use_only_smooth = False, use_pin_boundary = False |
| `SCREW` | steps = 16, render_steps = 16, iterations = 1, axis = 'Z', angle = 6.2831854820251465, screw_offset = 0.0, merge_threshold = 0.009999999776482582, use_normal_flip = False, use_normal_calculate = False, use_object_screw_offset = False, use_merge_vertices = False, use_smooth_shade = True, use_stretch_u = False, use_stretch_v = False |
| `WIREFRAME` | thickness = 0.019999999552965164, thickness_vertex_group = 0.0, offset = 0.0, use_replace = True, use_boundary = False, use_even_offset = True, use_relative_offset = False, use_crease = False, crease_weight = 1.0, material_offset = 0, vertex_group = '', invert_vertex_group = False |
| `ARRAY` | fit_type = 'FIXED_COUNT', count = 2, fit_length = 0.0, use_constant_offset = False, constant_offset_displace = (1.0, 0.0, 0.0), use_relative_offset = True, relative_offset_displace = (1.0, 0.0, 0.0), use_merge_vertices = False, use_merge_vertices_cap = False, merge_threshold = 0.009999999776482582, use_object_offset = False, offset_u = 0.0, offset_v = 0.0 |
| `BOOLEAN` | operation = 'DIFFERENCE', operand_type = 'OBJECT', double_threshold = 9.999999974752427e-07, solver = 'EXACT', use_self = False, use_hole_tolerant = False, material_mode = 'INDEX' |
| `DISPLACE` | vertex_group = '', mid_level = 0.5, strength = 1.0, direction = 'NORMAL', space = 'LOCAL', invert_vertex_group = False, texture_coords = 'LOCAL', uv_layer = '', texture_coords_bone = '' |
| `WAVE` | use_x = True, use_y = True, use_cyclic = True, use_normal = False, use_normal_x = True, use_normal_y = True, use_normal_z = True, time_offset = 0.0, lifetime = 0.0, damping_time = 10.0, falloff_radius = 0.0, start_position_x = 0.0, start_position_y = 0.0, vertex_group = '', invert_vertex_group = False, speed = 0.25, height = 0.5, width = 1.5, narrowness = 1.5, texture_coords = 'LOCAL', uv_layer = '', texture_coords_bone = '' |

### A.6 `gf.modify`

| TYPE | keywords |
|---|---|
| `CORRECTIVE_SMOOTH` | `factor`, `iterations`, `scale` |
| `BEVEL` | `width`, `segments`, `limit_method` |
| `SOLIDIFY` | `thickness`, `offset`, `solidify_mode`, `nonmanifold_boundary_mode` |
| `SCREW` | `angle`, `steps`, `render_steps`, `screw_offset`, `iterations` |
| `WIREFRAME` | `thickness`, `use_boundary`, `use_replace` |
| `SIMPLE_DEFORM` | `angle`, `deform_method`, `deform_axis`, `origin` |

Keywords whose only value is `None`: `SIMPLE_DEFORM.origin`.

### A.7 Status events

| class | event keys (`<word>:<kind>`; `*` any word) |
|---|---|
| `noop` | `*:caps_on_closed_path`, `*:empty_input`, `*:empty_mesh`, `*:empty_result`, `*:empty_sel`, `attr:empty_value`, `bisect:fill_no_cut`, `cut:body_empty`, `cut:empty`, `cut:identity`, `cut:noop`, `fill_holes:no_holes`, `hole:body_empty`, `hole:empty`, `hole:identity`, `hole:noop`, `intersect:body_empty`, `intersect:empty`, `intersect:identity`, `intersect:noop`, `modify:disabled`, `union:absorbed`, `union:empty`, `union:identity` |
| `degraded` | `*:clamp`, `*:degenerate_edge`, `chamfer:chamfer_corner`, `fillet:fillet_corner`, `modify:prop_skipped`, `spline:resolution_cap`, `union:shrunk` |
| `labels` | `*:attr_dropped`, `*:attr_fail`, `*:attr_skip`, `*:canon_skipped`, `*:face_strength_dropped`, `*:meta_dropped`, `*:seg_fail`, `*:seg_skip`, `*:seg_welded`, `*:vertex_groups_dropped` |
| `info` | `*:cap_unused_profile_points`, `*:dual`, `*:no_mc_points`, `*:opaque_input`, `*:payload_mutated`, `*:record_failed`, `*:refuse`, `*:refuse*`, `builtin:rebound`, `cut:tiny`, `hole:tiny`, `intersect:tiny`, `largest:by_area`, `largest:nonorientable`, `largest:reoriented`, `loft:resample_*`, `loft:spine`, `namespace:restored`, `place:composed_dual`, `place:identity_dual`, `profile:restored`, `reset:purge_skip`, `reset:restored`, `shell:arc_join`, `shell:fold_below_line`, `solid:draft`, `thicken:replay_default_written`, `thicken:replay_mc_sweep`, `torus:at_list`, `union:disjoint` |

### A.8 Fonts of `gf.text`

`bfont` (Blender's built-in face) and the faces of the runtime's font store by name, each pinned by the sha1 of its file: AllertaStencil-Regular, Arimo-Bold, Arimo-Regular, DroidSansMono-Regular, LiberationSans-Bold, LiberationSans-Regular, NotoSerif-Bold, OpenSans-Bold, OpenSans-BoldItalic, OpenSans-Italic, OpenSans-Regular, RobotoSlab-Bold, RobotoSlab-Regular, Tinos-Bold.
*Note:* this payload carries further faces that are not part of this specification: DejaVuSans, DejaVuSans-Bold, LiberationMono-Bold, LiberationMono-Regular, LiberationSans-BoldItalic, LiberationSans-Italic.
