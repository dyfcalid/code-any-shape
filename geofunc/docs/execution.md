# How a program is run

This page is the run contract of geofunc 1.1 (1.1.0): what happens between
`geofunc.run(program, out)` and the GLB, and what the status record says. It describes the code as
it is: the host-side launcher (`geofunc/exec/`) and the runtime payload's runner and worker
(`_runtime/geofunc_run.py`, `_runtime/tools/exec_worker.py`, `_runtime/geofunc_rt/exec_reset.py`).

```
geofunc.run / run_many          the driver: any Python >= 3.11, standard library only
  └─ sandbox launcher           resource limits, Landlock (writes, reads), the seccomp filter, then exec
       └─ blender -b --factory-startup -t 1 --python geofunc_run.py -- ...
            └─ runner           fixes the environment and sys.path, starts the worker
                 └─ worker      per program: claim, reset, seed, run, export, one status line
```

That is the default runtime, the Blender 5.0.1 binary (profile `gf-1`). geofunc 1.1.0 has a second, opt-in runtime
(`runtime="bpy"`, `--runtime bpy`, `$GEOFUNC_RUNTIME=bpy`; profile `gf-1-bpy52`): Blender 5.2.6 as the `bpy` module in
the private Python that `geofunc setup` installs (`exec/bpyenv.py`; located and checked by `exec/bpyrt.py`). Its worker
is the same runner and worker, started through the payload's `bpy_blender.py`:

```
       └─ <runtime>/venv/bin/python3 -s -B bpy_blender.py -b --factory-startup -t 1 --python geofunc_run.py -- ...
            │                   Blender 5.2.6 as the bpy module: one CPU, TBB's allocator, PYTHONHASHSEED=0
```

Everything below holds for both runtimes unless it names one.

## 1. The program

A program is Python text. It defines one top-level function `geometry()` that returns the
shape, and it writes no entry line of its own:

```python
def geometry():
    return gf.cut(gf.box((1, .6, .4)), [gf.cylinder(.15, 1)])
```

The names the language gives a program are `gf`, `math`, `np`, `random`, `itertools`,
`mathutils`, `Vector`, `Matrix`, `Euler` (and `bmesh` inside the function passed to
`gf.island`), besides Python's builtins. A program imports nothing.

**The program namespace.** By default (`strict=True`; the worker's `--namespace strict`) a
program's globals hold exactly those ten names, its dunders and the runtime's own `_gf_prelude`:
the runtime's prelude runs as it always did (the same imports, so the same modules are loaded,
and no line of the program moves) and its last line removes every other name it bound. A
program that reads `bpy`, `numpy`, `functools` ... fails with `NameError`. `strict=False`
(`--permissive`) keeps every name of the prelude (`bpy`, `numpy`, `procfunc` -- the vendored
core, the module `geofunc_rt._core` under that name --, `functools`, `collections` ...), kept for
evaluating model predictions. A program that reads only the ten names gets the same mesh from
both. Neither stops a program from importing modules (`import procfunc`, the
library the core was derived from, is refused): what stops a program from doing harm is the
sandbox (section 6), not the namespace.

## 2. The Blender process

A worker is one Blender process:

```
blender -b --factory-startup -t 1 --python <payload>/geofunc_run.py --
        --list <out>/work.json --status <out>/status.jsonl --claims <out>/claims --max-per-run 150
```

| | |
|---|---|
| Blender 5.0.1 | The official build, and no other version. The geometry a word builds is defined by this Blender; the launcher refuses any other before it starts a worker. |
| `-b` | No window. |
| `--factory-startup` | No user preferences, no start-up file, no user add-ons: the scene every worker starts from is Blender's own. |
| `-t 1` | One thread. Element order and float-level results depend on Blender's thread count, so the worker exits (status 2) before touching anything when it was started otherwise. The OpenMP, OpenBLAS and MKL pools are set to one thread as well. |
| the bpy runtime | `bpy_blender.py` reads the options above and keeps their meaning. The module has no `-t`: before Blender starts, the process binds itself to one CPU -- the one the launcher names in `$GEOFUNC_CPU`: every live bpy worker of every concurrent call (threads, or other processes of the same user on the machine: a lock file per CPU in `/dev/shm`) gets one of the caller's CPUs of its own while they last -- so that Blender's task scheduler (TBB) sizes itself to one thread (a pool the module starts with one thread per CPU of the machine does no geometry work: measured; the render thread count, which the status line records, is set to 1). It also preloads TBB's scalable allocator and sets `PYTHONHASHSEED=0`, with one exec of itself when those are not in place: the binary links its own size-class allocator; the module would use the C library's, whose addresses, which order the loops of the tolerance class (section 8), shift with everything allocated before, even with the length of the output path. And it tells Python's `socket` module that there is no IPv6, so that the `requests` / `urllib3` import of Blender's start-up does not open a socket to find out (the sandbox's filter refuses sockets). Workers of the default runtime are not bound to a CPU. |
| `$USER` | Must be set when Blender starts, to any value. Blender reads it at start-up, before any Python runs, and its absence was measured to move a vertex of one program by one float32 unit. The launcher always sets it (the caller's value, else `geofunc`); the runner exits (status 3) without it rather than build a slightly different mesh. |
| environment | Cleared. A worker starts with `HOME` (an empty directory), `PATH=/usr/bin:/bin`, `USER`, the caller's `TMPDIR`, the runtime's location and the three thread variables (a bpy worker also `GEOFUNC_CPU`; `bpy_blender.py` adds `LD_PRELOAD`, `PYTHONHASHSEED` and `GEOFUNC_BPY_REEXEC` for its one exec; a program sees `GEOFUNC_CPU`, `LD_PRELOAD` and `GEOFUNC_BPY_REEXEC`, while the runner removes `PYTHONHASHSEED` with the other `PYTHON*` variables, its effect staying); nothing else of the caller's environment reaches it. The launcher adds what it installed (`GF_SANDBOXED`, `GEOFUNC_READS`, `GEOFUNC_SECCOMP`; section 6). The runner then replaces every variable the runtime reads with a fixed value (the font store inside the payload, the geometry-node menu mode, the thread counts) and removes every other variable under the runtime's prefixes and every `PYTHON*` variable. |
| `sys.path` | Cut to Blender's own entries (for the bpy module: the entries below its Python's prefix and base prefix) plus the payload directory. No user script directory, no site directory of another Python. The payload directory is the import root of the runtime: its top-level modules are the runner `geofunc_run` (the script Blender runs), the runtime package `geofunc_rt` and (from `<payload>/tools`, which the runner and the worker add) the worker `exec_worker` -- no `geofunc` (the host package is never on a worker's path). Beyond the payload, the runtime imports the standard library, Blender's `bpy`, `bmesh` and `mathutils`, Blender's bundled numpy (the bpy runtime: the numpy beside `bpy`), (through the export operator) Blender's own glTF exporter; since 1.0.2 no add-on. |
| `--namespace` | `strict` (the default) or `permissive`: the program namespace (section 1). |
| `--extra-objects DIR` | geofunc 1.0.1: the directory of the optional curve add-on (geofunc-extra-objects). Accepted and ignored since 1.0.2, where no route uses the add-on (1.0.1 exited with status 2 when DIR did not hold it). |
| bytecode | The runner sets `sys.dont_write_bytecode`: nothing is written into the payload. |

Blender must be able to start with that cleared environment. A build that needs, say, a
library path can be wrapped in a script that sets it and then `exec`s Blender; point
`GEOFUNC_BLENDER` at the wrapper. The bpy runtime is accepted only when `geofunc setup` made it (its stamp and its
record of the package's hash lock), its `bpy`, `numpy` and `tbb` are at the lock's versions, and its Python, started
that way, reports Blender 5.2.6 as the module, CPython 3.13, numpy 2.5.5 and TBB's allocator (`exec/bpyrt.py`);
`geofunc doctor --runtime bpy` warns about any other distribution in it and starts it as a worker would.
When no runtime of `geofunc setup` is found, the bpy runtime is the environment geofunc runs in, if
`pip install "geofunc[bpy]"` put the lock's `bpy`, `numpy` and `tbb` there (CPython 3.13): accepted on the same probe,
its interpreter is the workers' Python, and the workers may read that environment.

**The payload** (`src/geofunc/_runtime/`, verified against its `MANIFEST.json` before every run):
the runner `geofunc_run.py`, the worker `tools/exec_worker.py`, the runtime package `geofunc_rt/`
(the words in `words/`, the geometry-node core derived from procfunc 0.35.1 in `_core/`, the
generated node bindings in `gn_v0/`, the per-program reset `exec_reset.py`, the sandbox's
`sandbox.py` and `seccomp.py`, and the vocabulary registry: `registry.py` and its word table
`registry_data/words_v1.literal`), the font store `fonts/`, the licence texts (`LICENSES/`,
`LICENSE_MANIFEST.json`) and the payload's baseline record `CHANGES.json`. `geofunc_rt` is the
runtime's one package: a private top-level name. It is no API of this distribution -- nothing in
it is promised from one version to the next --, the host side never imports it (it reads payload
files by path), and the name is reserved: a program that imports it is outside the language (spec
3.1) and meets the runtime's own modules. The worker environment's own variables -- `GF_SANDBOX`
(read by the runtime's sandbox module), `GF_SANDBOXED` (the marker the sandbox sets) and the
core's `PROCFUNC_*` -- are internal: the launcher clears the environment and the runner removes
every variable under the runtime's prefixes, so no caller value reaches them. The scratch
directories of `geofunc_rt.sandbox.scratch` are named `geofunc_exec_*`.

Before the first program the worker loads the runtime's core (the geometry-node construction
layer the words are built on, part of the payload) and refuses, for the life of the process,
any import of the library that core was derived from, so that only the payload's code can
decide what a word does. The runtime imports the core by its own name; Python's import machinery
is not replaced (`builtins.__import__` stays the interpreter's).

## 3. The work protocol

`work.json` is a list of items `{"id", "code", "glb"}`: an id that is also a file name, the
program file, and the GLB to write. `status.jsonl` is append-only, one JSON object per line.

A worker walks the list. For each id that has no result line yet it tries to *claim* it by
creating the file `claims/<id>` exclusively (the file holds the worker's process id). The
first worker to create the file owns the program; the others move on. So any number of workers
can share one list, and a slow program holds only its own worker.

For a program it owns the worker resets (section 4), appends a start line, runs the program,
and appends the result line; every line is flushed and fsynced before the worker goes on:

```
{"id": "bracket", "phase": "start", "pid": 41234}
{"id": "bracket", "ok": true, "n_verts": 1322, "n_objects": 1, "dt": 1.57, "threads": 1, "gf_profile": "gf-1", ...}
```

A worker exits after 150 programs (`per_worker` of `run_many`; a fresh process bounds what
one process can accumulate), and stops before its next program once the process that started
it is gone.  With `isolate=True` (section 7) every program has a list, a status file and a claims
directory of its own and a worker of its own, which runs that one program.

When the reset before a program fails, the worker does not run that program: it appends one
line to `worker_events.jsonl` (`{"event": "reset_failed", "id", "pid", "step", "error", "after"}`
-- `after` is the program it ran last, the one that left the process dirty), writes no start
line for it and exits with status 4. `status.jsonl` never gets a line kind other than the start
line and the result line.

## 4. One program, step by step

**A directory of its own.** The worker removes and recreates a private directory, makes it the
current directory and points `HOME`, `TMPDIR` and the XDG directories into it. The program
file is copied two levels below it and run from there, so a program that writes relative to
the current directory, to `~`, to the temporary directory or relative to its own file writes
inside it. The directory is removed after the program.

**Reset.** Every program starts from the same Blender state, whatever ran before it in the
process. The whole reset -- step 0, steps 1 to 6 and the seeding below -- runs before the program's start
line, and no step's failure is ignored: a failure means the program does not run in this process
(section 3); the launcher runs it in a fresh one (section 7). Only a datablock that cannot be
removed directly (Blender 5.0's shape keys, which go with their owner) is counted instead
(`gf_rt.events["reset:purge_skip"]`).

0. Before every program but the first, the process-level Python state an earlier program could
   change is put back as it was when the first program's reset was complete:
   the attributes of the modules a program can name -- `math`, `random`, `itertools`, `numpy` and
   its submodules, `mathutils`, `bmesh`, `builtins`, `warnings` and the modules of the permissive
   prelude --, the module objects in `sys.modules`, numpy's floating-point error, buffer and print
   state, the warnings filters, the environment (`os.environ`), the recursion limit, `sys`'s
   standard streams, hooks and import lists, `gc`, `umask`, the locale, the resource limits, and
   the Python signal handlers and interval timers.  A program that changed none of it meets no
   change (every value is the same object); one that did leaves the event `reset:restored` in the
   next program's record.  What cannot be put back -- a thread the program left running, a
   replaced C-level signal handler, a lowered hard resource limit -- is a failed reset: the next
   program runs in a fresh worker (section 3).  A module the program imported and changed that is
   none of those (the runtime's own, say), a class attribute and an audit hook are not restored:
   programs nobody reviewed run with `isolate=True`, one process each.
1. On the first program the worker remembers the collections the factory start-up scene has.
2. Every object is removed (unlinked), then every node group and every mesh.
3. Every curve, collection (except the factory ones), texture, material, image, light, camera,
   lattice, metaball, particle setting, grease pencil, armature, action, font, volume, point
   cloud, hair curve, speaker and light probe is removed, then orphaned data is purged
   recursively.
4. The 3D cursor returns to the origin, the mesh select mode to vertices, the frame to 1.
5. The runtime's own per-program state is cleared: the operation recorder, the tables that tie
   a value to its profile, path or CAD labels, the state of the edge operations (tags, smooth
   groups, events) and the per-program tables of the word modules.
6. On the first program the namespace `gf` of the profile is built and bound; before every
   program its word table is restored from the snapshot taken when it was built, so a program
   cannot leave a changed `gf` to the next one.

**Seed.** Then the random state is set: `mathutils.noise.seed_set(1)`, `numpy.random.seed(s)`
and `random.seed(s)` -- the functions as they were when the runtime was loaded, so a program that
rebinds `np.random.seed` cannot spoil the next program's seeding -- where `s` is the literal seed in
the last line of the program file:

```
# geofunc-seed: 297922272
```

The host writes that line. `seed_key="K"` gives `s = seed_for("K")`, the first 32 bits of
`sha256(str(K))` as an integer (297922272 for the key `bracket`); `seed=N` gives `s = N`. A seed belongs to the sample, not to
the text, so a rewrite of a program that keeps its geometry keeps its draws. A program file
without the line is refused (`GeofuncSeedMissing`): no program runs on a default seed, and the
API cannot produce such a file.

A program that seeds a generator itself (`random.seed(0)`) draws from its own seed from there
on; the words that take `seed=` use that literal value.

**Run.** The text, behind the runtime's prelude (the bindings of section 1), is executed as a
module with `__name__ == "__main__"`; what it prints is captured and dropped.

**Entry.** When the module has run and left no global whose name ends in `_result`, the
runtime calls the entry, if the text has exactly one top-level `def geometry` and names `gf.`
somewhere: `geometry()` is evaluated as a geometry-node function and its value is realised as
one mesh object. A text that names no `gf.` word is not a GeoFunc program and gets no entry.

**Result.** The result is that mesh object and its mesh children. Without a result the
worker takes every mesh in the scene (`export: "scene"`; else `"result"`). An empty selection, or
one with no face -- a curve, an edges-only mesh, the core's one-vertex stand-in for an empty
result -- is the failure `empty-geometry`.

**Export.** The result is selected and exported with Blender's glTF exporter as one binary
file (`export_format="GLB"`, `use_selection=True`, every other option at its default). The GLB
holds triangles in world coordinates, Y up. `ok` is true when the file exists.
Its normals are the result's corner normals -- a smooth face's from the smooth fan around each
corner, a flat face's its own normal -- so the exporter splits a position wherever the corner
normals of its faces differ: the GLB's vertex count (`n_glb_verts` of the conformance records)
counts those splits, `h_geo` (spec 12.1) does not see them. A `gf.hole` tool's faces normal to
its drilling axis (a blind hole's floor, a counterbore's step) are flat-shaded before the cut, so
the result shows them flat (spec 10.3).

**Failure.** Any exception a program raises, at import time or inside `geometry()`, ends that
program only. Its result line has `ok: false`, `error` (the exception and its chain of causes,
as text) and `traceback` (its last 3,000 characters). The worker goes on with the next program.

## 5. The status record

`run` returns one record and `run_many` one per id; they are the result lines of
`status.jsonl`, with `id` set to the caller's id and `glb` added.

| field | when | what |
|---|---|---|
| `id` | always | the id of the item (`run`: the program file's stem, or `program`) |
| `ok` | always | the program ran and its GLB was written |
| `glb` | ok | the path of the GLB |
| `n_verts`, `n_objects` | ok | vertices and mesh objects of the result, as Blender counts them before the export |
| `dt` | the program ran | seconds from the reset to the export, in the worker |
| `threads` | the program ran | Blender's thread count: 1 |
| `gf_profile` | the program ran; on the bpy runtime every record (the launcher's own lines too) | the executor profile: `gf-1` (the Blender 5.0.1 binary) or `gf-1-bpy52` (the bpy runtime) |
| `gf_bpy` | the program ran on the bpy runtime | the worker's CPU (`cpus`), its allocator (`malloc`), the UV sphere's order shim (`uv_sphere_order_shim`) and `transform_apply`'s orientation pin (`apply_orientation_pin`) |
| `gf_namespace` | the program ran | `strict` or `permissive` (section 1) |
| `gf_seccomp` | the program ran | the system-call filter of the worker and who installed it: `<policy>@launcher`, `<policy>@worker` (another launcher started it: the worker installed the filter itself, on every thread), `off` (`sandbox=False`) (section 6) |
| `gf_rt` | the program ran | runtime statistics: the operations recorded, `events` (`"<word>:<kind>"` -> count: what the runtime noted while building -- an empty selection, a bevel whose strips overlap (`fillet:clamp`), a refusal, a torus built at a list of positions (`torus:at_list`), process state an earlier program had changed (`reset:restored`) ...; the edge operations' events included), `events_dropped` (events past the 500 kept), whether the edge operations were active |
| `gf_deg` | the program ran | `gf_rt.events` counted by class (the registry's `STATUS_EVENTS`): `noop` (a word returned its input unchanged), `degraded` (a word built other geometry than the text says), `labels` (construction labels not written; the geometry is the same), `info`, `unclassified` |
| `n_faces`, `export` | the program reached the export | the faces of the result; `result` (the program's result object) or `scene` (every mesh of the scene: no result object) |
| `gf_reset` | the program ran | which reset ran: `rt_base` |
| `seed_literal` | the program ran | the seed the program started from |
| `error` | not ok | what went wrong (below) |
| `traceback` | not ok, an exception | the traceback's last 3,000 characters |
| `note` | not ok, a refusal | `refuse:<word>(<reason>)`: the word declined to build the shape rather than approximate it |
| `reset_retries` | a reset failed before it | how many times the program was handed to a fresh worker (added by the launcher) |
| `gf_audit` | mode `audit` | the boolean audit of the program (below) |
| `worker_log` | `run`, not ok | the last lines of the worker's log (the run's directory is removed) |

`error` is one of:

- the program's exception with its causes, for example `ValueError: boom` or
  `SyntaxError: ...`;
- `empty-geometry`: the program ran and there is nothing to export (no face);
- `GeofuncSeedMissing: ...`: a program file without its seed line (not reachable through the API);
- `hang: no result within <N>s`: written by the driver, which killed the worker (section 7);
- `blender-crash`: written by the driver; the worker died inside the program;
- `no GLB written` (`run` only): the worker said ok and the file is not there;
- `glb: <why>`: the worker said ok and the GLB is not a regular file with one link below the
  output directory (a link or a directory a program put in its place: section 6).

### The boolean audit (`mode="audit"`)

`run_many(items, out, mode="audit")` (and `run(..., mode="audit")`) runs every program as mode `exec` does and then
asks, for each call of `gf.cut`, `gf.hole`, `gf.intersect` and `gf.union` the program made, whether it changed the
geometry of its body operand (the first argument; for `union` / `intersect` the first part).  While the program runs
the runtime only keeps references to each call's operands and result, so the program builds what it builds in mode
`exec`; after the export -- the GLB is already written -- each recorded value is realised once and its signed volume
and area are compared with the body's.  The verdicts:

| verdict | meaning |
|---|---|
| `noop` | volume and area within 2e-6 (relative) of the body's: the call changed no geometry (a tool flush with a face may leave an imprint: the vertex and face counts differ, the surface does not) |
| `identity` | the call returned its body operand itself (an empty tool list, a one-part union) |
| `tiny` | volume and area within 1e-4: a change too small to call one, never a `noop` |
| `changed` | anything else |
| `empty`, `body_empty` | the result / the body operand has no face |
| `disjoint`, `absorbed`, `shrunk`, `fused` | `union` only: the parts do not meet (an assembly); the other parts lie inside the largest; less volume than the largest part; a real union |
| `skipped`, `error` | not measured: past the budget (400 calls, 120 s per program; `cut` / `hole` / `intersect` first), or the realisation failed |

They are counted as events `<word>:<verdict>` in `gf_rt.events` (and so in `gf_deg`; `changed`, `fused`, `skipped`
and `error` are not events) and in `gf_audit`: `calls`, `measured`, `skipped`, `errors`, `sec` (the measuring time), `batches` / `singles` (the
values are realised a batch at a time -- tagged, joined and evaluated once, so a chain of booleans is not re-evaluated
per call -- or one at a time),
`verdicts`, `sites` (one per call expression of the program text: `line` / `col` / `end_line` / `end_col` as Python
locates the call -- the same numbers as its `ast.Call` node in the program text --, `n` executions, `k` the verdict
counts, `dead` = every execution was a `noop` or an `identity`) and `recs` (the first 400 calls: verdict, site,
`dv` / `da` the relative volume / area differences, `dnv` / `dnf` the vertex / face count differences).  The audit
takes extra time and realises extra values in the worker, which can move the allocation history of the next
programs of the same worker (the tolerance class of the multi-section bridge loft): evaluation and scoring never use
it, and an output directory holds one mode only.

## 6. The sandbox

Programs are code nobody may have reviewed: a model's predictions above all.  Every worker is
started through the launcher `geofunc/exec/sandbox.py`, which installs four layers and only then
`exec`s Blender, so every thread of Blender is confined from its first instruction:

1. **Resource limits.** `RLIMIT_DATA` = `mem_gb` (a runaway program fails on its own instead of
   exhausting the machine), `RLIMIT_FSIZE` = 8 GB, `RLIMIT_CORE` = (1, 1) (no core dump, also with
   a piped core pattern).  The current directory, `HOME` and `TMPDIR` move into the worker's
   scratch directory.
2. **Landlock, writes** (Linux 5.13 or later).  The process may create, write, rename and remove
   files only in the places the driver names (below) and the device files a headless worker uses
   (`/dev/null`, `zero`, `full`, `random`, `urandom`, `tty`, `ptmx`, `pts`) -- not the whole of
   `/dev`, whose `/dev/shm` holds other jobs' files.
3. **Landlock, reads** (the default; `allow_reads=True` / `--allow-reads` is the opt-out).  The
   process may read only the places the driver names, its scratch, Blender's installation (the
   bpy runtime: its directory, added only when it carries `geofunc setup`'s stamp or a `pyvenv.cfg`, symlinks
   resolved, and its Python's prefix and base prefix -- never the root, the home directory or a directory above
   it), the runtime payload, the system directories (`/usr`, `/lib*`, `/bin`, `/sbin`,
   `/etc`, `/sys`), its own `/proc/<pid>` and `/proc/cpuinfo`, `meminfo`, `stat`, and the device
   files.  A program cannot read a reference mesh, a data set, a home directory or another job's
   files, so whatever geometry it hands in is what it computed.  `read_paths=` / `--read-path` /
   `$GEOFUNC_READ_PATHS` add directories (a Blender started through a wrapper script needs what
   the wrapper reads).  (A file's existence and size stay visible to `stat`.)
4. **The seccomp filter** (`_runtime/geofunc_rt/seccomp.py`, pure ctypes, x86-64; policy
   `fence0+net0+noproc+nosig`), for what Landlock ABI 1 does not cover:

   | denied | answer |
   |---|---|
   | `truncate`, `ftruncate`; `open` / `openat` with `O_TRUNC` but no write access mode | `EACCES` (opening for writing with `O_TRUNC` stays: Landlock decides it) |
   | `chmod` family, `utime` family | succeed without doing anything (a file's mode and times never change) |
   | `chown` family; `add_key` / `request_key` / `keyctl` | `EPERM` |
   | setting or removing an extended attribute | `ENOTSUP` |
   | `openat2`, `io_uring_*` (flags behind a pointer; opens that never meet a filter) | `ENOSYS` |
   | `socket` of any domain | `EACCES` |
   | `fork`, `vfork`, `clone` without `CLONE_THREAD` (threads stay); `clone3` | `EPERM`; `ENOSYS` (glibc then creates threads with `clone`) |
   | `kill` / `tgkill` / `rt_sigqueueinfo` / `rt_tgsigqueueinfo` to another process, `kill(-1)`; `tkill`, `pidfd_open`, `pidfd_send_signal`; `fcntl` `F_SETOWN` / `F_SETOWN_EX` / `F_SETSIG`, `ioctl` `FIOSETOWN` / `SIOCSPGRP` / `TIOCSTI` / `TIOCLINUX`; `setpriority` / `ioprio_set` of another process, group or user; `prlimit64` setting another process's limits | `EPERM` |
   | a system call through another ABI (`int 0x80`; x32 numbers) | the process is killed; `ENOSYS` |

   It is installed with `SECCOMP_FILTER_FLAG_SPEC_ALLOW` (without it the kernel forces the
   speculation mitigations on the filtered process, and Blender runs 16 - 21 % slower).  Blender
   itself starts `xdg-user-dir` through `vfork` at start-up; that call fails, harmlessly.  The
   worker checks before its first program that the launcher installed the filter and installs it
   itself, on every thread, when it was started by a launcher that did not; every result line names
   it (`gf_seccomp`).  The filter's kill mode (every denial ends the process) is a diagnostic: the
   test programs run in it without `noproc` -- normal execution makes none of the other calls.

**Pooled and isolated workers.**  In a pooled run (the default) the workers of a call share one
list and one status file.  They may write their scratch (`cwd/`,
`.exec_cwd/`), the claims, `status.jsonl`, `worker_events.jsonl` and the GLB directories, and read
the program files, the list, the status file and their scratch -- not another program's GLB, a
program that has not run yet, or the driver's records.  Programs of one worker share its process:
the reset puts back what a program can change in it (section 4), but a program can still append a
line to the shared status file or replace another program's GLB (which the driver then refuses).
With `isolate=True` (programs nobody reviewed; `geofunc.run` always) every program runs in a
Blender of its own, confined to `items/<id>/`, which only it may write and read: it cannot reach
another program's record, GLB or output, and nothing of it outlives its result (section 7).

**The driver** is not confined, so it never follows what a program planted: every file it opens in
an output directory is opened with `O_NOFOLLOW` and `O_NONBLOCK` and must be a regular file,
directories are checked component by component, and a result counts only when its GLB is a regular
file with one link below the output directory (else `glb: <why>`).

Anything a program tries beyond its layers fails with `PermissionError` (or the errno above), which
is that program's `error`.

Limits to know:

- Landlock needs Linux 5.13 and the filter Linux x86-64.  With `sandbox=True` (the default) a
  platform without either is an error: nothing runs.  `sandbox=False` / `--no-sandbox` turns
  every layer off, with a warning; the resource limits and the directory redirection stay.
- seccomp cannot read paths: the denied file calls are denied inside the sandbox too (no worker
  needs them).
- In a pooled run the programs of one worker share its process and the call's status file
  (above); a thread a program leaves running ends that worker before the next program.
- `stat` of any path stays possible: a program can learn that a file exists and its size, not
  its content.
- What the layers cost (measured on 500 programs with 16 pooled workers, the workers' CPU):
  about 5 % more than the same run without the read layer and the system-call filter -- the
  read layer about 4.5 %, the filter about 1 %; `isolate=True` about 1.85 times the CPU and 1.6
  times the wall time of a pooled run there (one Blender start per program: about 1.5 CPU
  seconds each).

## 7. The driver

`run_many(items, out_dir, workers=8, timeout=600, per_worker=150)` writes each item's program
file (the text and its seed line) to `out_dir/code/`, the work list, and keeps `workers` Blender
processes running while unclaimed programs remain; each process is replaced after `per_worker`
programs. It reads `status.jsonl` once a second.

With `isolate=True` it keeps `workers` processes running, one program each: for every program a
fresh `items/<id>/` (its program file, a one-item list, its status file, claims, scratch and
GLB directory), a worker confined to it, and -- once the program's result line is in that
program's own status file and the worker has ended (or after 30 s: killed) -- the worker's
process group killed, the GLB moved to the caller's path when it is a regular file with one link,
the start and result lines appended to `status.jsonl`, the directory removed.  Only that
program's own lines count; time-outs, crashes, failed resets and workers that cannot run are
handled as below.

- **Time limit.** A program still running `timeout` seconds after its own start line is a
  hang: its worker's process group is killed, the result `hang: no result within <timeout>s`
  is written for it, and a fresh worker takes over the rest.
- **Crash.** A worker that ends while a program of its own has a start line and no result
  books that program `blender-crash`. Programs it had claimed and not started return to the pool.
- **Workers that cannot run.** A worker that ends without having taken a program, while
  programs remain, is counted; after `max(8, 2 × workers)` of them in a row the run is aborted
  with `WorkerError` and the last lines of `worker.log`. A worker that writes no start line for
  `max(300, timeout)` seconds is killed and counted the same.
- **Failed resets.** A worker that stops before a program because its reset failed (section 3)
  hands the program back: a fresh worker runs it, and its record carries `reset_retries`. A worker
  that claimed a program and writes no start line for `max(300, timeout)` seconds (a reset that
  hangs) is killed and counted the same way. Three failures before one program, or four in a row
  with no program finished in between, abort the run with `WorkerError`: the failure is then not
  one program's leftover but systematic.
- **No worker outlives the driver.** On return, on an exception, on Ctrl-C and on SIGTERM or
  SIGHUP the driver kills every worker it started.

What a call leaves in `out_dir`: `status.jsonl`, `work.json`, `code/`, `glb/` (unless the
items name other paths below `out_dir`; not the call's own files or directories), `items.json`
(per id: the sha256 of the program file it was run from, its seed, its GLB), `runtime.json`,
`worker.log` (what the workers printed), `worker_events.jsonl` and the workers' scratch (`cwd/`,
`.exec_cwd/`, `home/`).

`runtime.json` is the stamp of the run: the geofunc version, the language, the runtime (`binary` / `bpy`) and its
profile (`gf-1` / `gf-1-bpy52`), the runtime hash and package hash of the payload, the registry version, the program
namespace, Blender's version line and binary (the bpy runtime: its Python, with its version, numpy, allocator,
directory and the lock it was installed from),
the thread count, the programs per worker, the schedule (`isolate`), and the sandbox (the
launcher on or off, the Landlock ABI, the reads, the seccomp policy, the device files).

**Resuming.** A second call with the same `out_dir` runs only the ids that have no result
line; the others are returned from the file. It refuses, before running anything,

- a directory whose results were written by another runtime hash, under the other profile, in the other program
  namespace or with the other schedule (`isolate`), and
- an id that already has a result written from a different program text or seed.

In both cases the answer is a new output directory: a result is never silently replaced and
never silently reused for another program.

`run(program, out)` is `run_many` with one item in a private temporary directory: the GLB is
moved to `out` when the program succeeded and the directory is removed. A file already at
`out` is removed before the run, so a failed run never leaves an older result in its place.

## 8. What is fixed, and how to check it

A result is meant to depend on four things only: the program text, the seed, the runtime
payload, and the profile's Blender (5.0.1; the bpy runtime: 5.2.6 as the module, with its Python, numpy and
allocator). The steps above pin the rest: the thread counts, the start-up
scene, the environment, the import path, and (with the exception described at the end of this
section) the state earlier programs left -- Blender's data, the runtime's tables and the
process-level Python state (section 4, step 0).  The sandbox's layers change no result: every
program measured gave the same triangles with and without them.

- `geofunc.runtime_sha256()` is the hash of the code Blender loads, its data files included: the
  runtime package, the worker, the runner, the registry's word table
  `registry_data/words_v1.literal` and the font store. The launcher verifies every file of the
  payload against its manifest -- and the payload's baseline record, `CHANGES.json` (version 1.0.1
  and its runtime hash), against the package -- before each call and runs nothing on a payload that
  does not verify. `runtime.json` records it with the manifest's `package_sha256` (every file of
  the payload). `geofunc.fingerprint()` is narrower: a digest of the `.py` files of the installed
  package, the payload's included -- no data file, so a change of the word table or of a font
  leaves it unchanged; compare runs by `runtime_sha256` / `package_sha256`.
- No modifier-backed word inherits a Blender default: every modifier the runtime makes is
  written with Blender 5.0.1's own defaults (the registry's `MODIFIER_PINNED`) before the word
  writes its values, and `gf.modify` takes the TYPEs and keywords of `MODIFY_TYPES` only.
- `geofunc doctor` checks the payload, the fonts, the sandbox and the Blender binary (`--runtime bpy`: the bpy
  runtime, against the lock), and runs one program.
- The test suite compares 27 programs with digests recorded with the reference runtime (one golden file per
  profile), and runs them twice to compare the two runs with each other.

Two runs are compared by their triangles, not by their files: the order in which Blender's
exporter writes vertices can differ between two runs of the same program, while the set of
oriented triangles on the set of vertex positions does not.

**What no reset pins: one class of loft.** One class of programs gives triangles that are
reproducible only approximately, not bit for bit: the programs with a
`gf.loft` on the bridge route (neither `ruled=` nor `smooth=`) with `cuts > 0` and three or more
sections (or sections written as a comprehension). Blender (5.0.1 and 5.2.6 alike) builds such a loft with
`bridge_edge_loops`, whose ring subdivision (`bmo_subdivide_edgering.cc`) visits the pairs of
neighbouring sections from a set keyed by memory addresses: the order in which the pairs are
filled, and so the float rounding of the shared rings, follows what the process allocated
before the program -- earlier programs, but also the loaded modules and
the launch environment. A fresh process is therefore not a fix: in one measurement, the same
44 of these programs, each alone in a fresh process, gave the same triangles in two runs of one
job, and differed on 13 and 14 of the 44 from runs of other jobs with the same runtime. For most
programs the variants of one program are a small discrete set; they have the same triangle count
and differ only in the loft's own parts, by about the last digit of a float32 (relative area
differences below 2e-8). Some large lofts vary further: in the replay of geofunc 1.0.2's change
log, 13 of 1,398 programs of the class, each of 20,000 to 400,000 triangles, had variants up to
4e-5 of the diagonal and up to 192 triangles apart: one of them between two runs of one runtime,
each program in a process of its own, 11 between a pooled and an isolated run of one runtime, and
one only between geofunc 1.0.1 and 1.0.2 (by 1.9e-6 of the diagonal, at equal triangle counts).
On the bpy runtime, whose allocator is the preloaded TBB proxy, the variants follow the runtime's
installation directory (a second installation at another path gave other variants of the most
order-sensitive programs), not the output path. Everything outside this class gave the same
triangles in every run measured. So:

- a result of this class is reproducible only approximately; two runs, of the same runtime or of
  two runtimes, are compared on it with a tolerance (`docs/spec.md` 12.3), and on every other
  program by their triangles exactly;
- `run` still starts a fresh process for its one program (`run_many(..., per_worker=1)` does so
  for every program of a batch), which keeps every other kind of state an earlier program could
  leave out of the result, but it does not make this class bit-exact.
