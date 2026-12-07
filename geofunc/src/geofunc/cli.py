# SPDX-License-Identifier: Apache-2.0
"""The ``geofunc`` command.

    geofunc run PROG -o OUT.glb [--seed-key K | --seed N] [--blender PATH] [--timeout S]
                [--mem-gb G] [--no-sandbox] [--allow-reads] [--read-path DIR]... [--permissive]
                [--extra-objects DIR | --no-extra-objects] [--json]
    geofunc doctor [--blender PATH] [--extra-objects DIR] [--no-run] [--json]
    geofunc words [--json]
    geofunc version [--json]

``run`` exits 0 only when the program ran and the GLB is there; ``doctor`` exits 0 only when
programs can run here.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys


def _run(a) -> int:
    from . import run
    try:
        rec = run(a.program if a.program != "-" else sys.stdin.read(), a.output, seed_key=a.seed_key,
                  seed=a.seed, blender=a.blender, timeout=a.timeout, mem_gb=a.mem_gb,
                  sandbox=not a.no_sandbox, strict=not a.permissive,
                  extra_objects=False if a.no_extra_objects else a.extra_objects,
                  allow_reads=a.allow_reads, read_paths=a.read_path)
    except (OSError, ValueError, RuntimeError) as e:
        if a.json:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        print(f"geofunc run: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    good = bool(rec.get("ok")) and os.path.isfile(a.output)
    if a.json:
        print(json.dumps(rec))
    elif good:
        print(f"ok  {rec.get('n_verts')} vertices, {rec.get('n_objects')} object(s), {rec.get('dt')} s  -> {a.output}")
    if not good:
        note = f"  [{rec['note']}]" if rec.get("note") else ""
        print(f"geofunc run: failed: {rec.get('error')}{note}", file=sys.stderr)
        if not a.json and (rec.get("traceback") or rec.get("worker_log")):
            print("geofunc run: " + ("the traceback:" if rec.get("traceback") else "the worker's last lines:"),
                  file=sys.stderr)
            print(rec.get("traceback") or rec.get("worker_log"), file=sys.stderr)
    return 0 if good else 1


def _doctor(a) -> int:
    from ._doctor import doctor, render
    rep = doctor(blender=a.blender, run=not a.no_run, extra_objects=a.extra_objects)
    print(json.dumps(rep, indent=1, default=str) if a.json else render(rep))
    return 0 if rep["ok"] else 1


def _words(a) -> int:
    from . import LANGUAGE, PROFILE, REGISTRY_VERSION, words
    recs = words()
    if a.json:
        print(json.dumps({"language": LANGUAGE, "profile": PROFILE, "registry_version": REGISTRY_VERSION,
                          "words": recs}, indent=1))
        return 0
    n = {k: sum(1 for r in recs if r["kind"] == k) for k in ("selector", "texture")}
    print(f"# GeoFunc {LANGUAGE} (profile {PROFILE}, registry {REGISTRY_VERSION}): "
          f"{len(recs) - n['selector'] - n['texture']} words, {n['texture']} texture kinds, "
          f"{n['selector']} selectors")
    section = None
    for r in recs:
        if r["section"] != section:
            section = r["section"]
            print(f"\n## {section}")
        ver = f" @{r['version']}" if r["version"] else ""
        print(f"{r['call']} -> {r['returns']}   [{r['layer']}{ver}]")
        if r["semantics"]:
            print(f"    {r['semantics']}")
    return 0


def _version(a) -> int:
    from . import LANGUAGE, PROFILE, REGISTRY_VERSION, __version__, fingerprint, payload
    rt = payload.manifest()["runtime_sha256"] if payload.present() else None
    if a.json:
        print(json.dumps({"geofunc": __version__, "language": LANGUAGE, "profile": PROFILE,
                          "registry_version": REGISTRY_VERSION, "runtime_sha256": rt,
                          "fingerprint": fingerprint()}))
    else:
        print(f"geofunc {__version__} (language {LANGUAGE}, profile {PROFILE}, registry {REGISTRY_VERSION}, "
              f"runtime {rt[:16] if rt else 'MISSING'}, fingerprint {fingerprint()})")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="geofunc", description="GeoFunc: run geometry programs in Blender 5.0.1.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run one program -> one GLB")
    p.add_argument("program", help="the program file (- reads the program from standard input)")
    p.add_argument("-o", "--output", required=True, help="the GLB to write")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed-key", help="the sample's key; the seed is derived from it (default: the file's stem)")
    g.add_argument("--seed", type=int, help="the literal seed, an integer in [0, 2**32 - 1]")
    p.add_argument("--blender", help="the Blender 5.0.1 binary (default: $GEOFUNC_BLENDER, then PATH)")
    p.add_argument("--timeout", type=float, default=600, help="seconds the program may run (default 600)")
    p.add_argument("--mem-gb", type=float, default=16, help="memory cap of the worker (default 16)")
    p.add_argument("--no-sandbox", action="store_true", help="run unconfined (a platform without Landlock)")
    p.add_argument("--allow-reads", action="store_true",
                   help="do not restrict what the program may read (the read allow-list's explicit opt-out)")
    p.add_argument("--read-path", action="append", metavar="DIR",
                   help="one more directory the worker may read (e.g. what a Blender wrapper script reads); repeatable")
    p.add_argument("--permissive", action="store_true",
                   help="the permissive program namespace (the runtime's whole prelude: bpy, numpy, ...) instead of "
                        "the language's names only")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--extra-objects", metavar="DIR",
                   help="the optional curve add-on (geofunc-extra-objects): the directory that holds "
                        "add_curve_extra_objects/ (default: $GEOFUNC_EXTRA_OBJECTS, then the installed distribution)")
    g.add_argument("--no-extra-objects", action="store_true", help="run without the optional curve add-on")
    p.add_argument("--json", action="store_true", help="print the status record as JSON")
    p.set_defaults(fn=_run)
    p = sub.add_parser("doctor", help="check that programs can run here")
    p.add_argument("--blender", help="the Blender binary to check")
    p.add_argument("--extra-objects", metavar="DIR", help="the optional curve add-on's directory to check")
    p.add_argument("--no-run", action="store_true", help="do not run the test program")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_doctor)
    p = sub.add_parser("words", help="the vocabulary: every gf word with its signature")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_words)
    p = sub.add_parser("version", help="versions and hashes")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_version)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)        # `geofunc words | head` ends quietly
    except (AttributeError, ValueError, OSError):
        pass
    try:
        return a.fn(a)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
