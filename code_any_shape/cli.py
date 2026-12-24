"""The ``cas`` command.

    cas generate INPUT...     images or meshes -> GeoFunc programs (.py) -> meshes (.glb)
    cas run PROGRAM...        programs -> meshes
    cas render MESH...        meshes -> the model's input images
    cas bench                 CAS-Bench (downloaded from the Hugging Face Hub): generate, execute, score
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .bench import BENCH_DATA
from .model import DEFAULT_MODEL, MAX_NEW_TOKENS

MESH_TYPES = (".glb", ".gltf", ".obj", ".stl", ".ply", ".fbx")


def _out_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _named(paths) -> list[tuple[str, Path]]:
    """(output name, path) per input: the file stem, made unique ("gear", "gear-2") when two inputs share it."""
    seen, out = {}, []
    for p in map(Path, paths):
        seen[p.stem] = seen.get(p.stem, 0) + 1
        out.append((p.stem if seen[p.stem] == 1 else f"{p.stem}-{seen[p.stem]}", p))
    return out


def cmd_generate(a):
    from PIL import Image

    from .execute import extract_code, run_program
    from .images import prepare_image
    from .render import render_mesh

    out = _out_dir(a.out)
    jobs = []
    for stem, src in _named(a.inputs):
        if src.suffix.lower() in MESH_TYPES:
            ref = out / f"{stem}.ref.glb"
            render_mesh(src, out / f"{stem}.input.png", ref_glb=ref, rotate=a.rotate, blender=a.blender,
                        device=a.render_device)
            jobs.append((stem, out / f"{stem}.input.png", ref))
            print(f"[{stem}] rendered the mesh -> {out / f'{stem}.input.png'}")
        else:
            img, note = prepare_image(Image.open(src))
            if note.startswith("a canonical render"):
                jobs.append((stem, src, None))
            else:
                img.save(out / f"{stem}.input.png")
                jobs.append((stem, out / f"{stem}.input.png", None))
                print(f"[{stem}] {note} -> {out / f'{stem}.input.png'}")

    if a.backend == "vllm":
        from .vllm_backend import generate_batch
        gens = {g["id"]: (g["text"], g["n_tokens"], g["finish"]) for g in generate_batch(
            [(a.seed, stem, str(img)) for stem, img, _ in jobs], model=a.model, temperature=a.temperature,
            top_p=a.top_p, max_new_tokens=a.max_new_tokens)}
    else:
        from .model import CodeAnyShape
        model = CodeAnyShape(a.model)
        gens = {}
        for stem, img, _ in jobs:
            if a.stream:
                print(f"--- {stem} ---")
            g = model.generate(img, temperature=a.temperature, top_p=a.top_p, seed=a.seed,
                               max_new_tokens=a.max_new_tokens, stream=a.stream)
            gens[stem] = (g.text, g.n_tokens, g.finish)

    for stem, img, ref in jobs:
        text, n_tokens, finish = gens[stem]
        code = extract_code(text)
        (out / f"{stem}.py").write_text((code if code is not None else text).rstrip() + "\n")
        line = f"[{stem}] {n_tokens} tokens ({finish}) -> {out / f'{stem}.py'}"
        if not a.no_run:
            rec = run_program(code or text, out / f"{stem}.glb", seed_key=stem, blender=a.blender,
                              sandbox=not a.no_sandbox)
            if rec.get("ok"):
                line += f" -> {out / f'{stem}.glb'}"
                if ref is not None:
                    from .metrics import chamfer_stats
                    st = chamfer_stats(str(out / f"{stem}.glb"), str(ref))
                    line += f" (Chamfer {st['chamfer']:.4f}, F@0.02 {st['fscore']:.3f})"
            else:
                line += f" -> failed: {rec.get('error')}"
        print(line)


def cmd_run(a):
    from .execute import run_program

    out = _out_dir(a.out)
    for stem, src in _named(a.programs):
        rec = run_program(src, out / f"{stem}.glb", blender=a.blender, sandbox=not a.no_sandbox)
        print(f"[{stem}] " + (f"-> {out / f'{stem}.glb'} ({rec.get('n_faces')} faces, {rec.get('dt', 0):.1f} s)"
                                  if rec.get("ok") else f"failed: {rec.get('error')}"))


def cmd_render(a):
    from .render import render_mesh

    out = _out_dir(a.out)
    for stem, src in _named(a.meshes):
        render_mesh(src, out / f"{stem}.png", rotate=a.rotate, blender=a.blender, device=a.device)
        print(f"[{stem}] -> {out / f'{stem}.png'}")


def cmd_bench(a):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")      # one thread per scoring process
    from . import bench

    rows = bench.load_bench(a.data, a.limit)
    run = _out_dir(a.out)
    if a.meshes:
        scores = {0: bench.score(rows, run, 0, mesh_dir=a.meshes, procs=a.workers)}
    else:
        seeds = list(range(len(a.predictions))) if a.predictions else a.seeds
        if a.predictions:
            for k, path in enumerate(a.predictions):
                dst = run / f"predictions_s{k}.jsonl"
                if not dst.exists():
                    with open(path) as f, open(dst, "w") as g:
                        for line in f:
                            if line.strip():
                                r = json.loads(line)
                                g.write(json.dumps({"id": r["id"], "text": r.get("text", r.get("raw_text", ""))}) + "\n")
        else:
            bench.generate(rows, run, model=a.model, seeds=seeds, temperature=a.temperature, top_p=a.top_p,
                           max_new_tokens=a.max_new_tokens, backend=a.backend)
        scores = {}
        for s in seeds:
            rec = bench.execute(rows, run, s, workers=a.workers, blender=a.blender, sandbox=not a.no_sandbox)
            scores[s] = bench.score(rows, run, s, exec_records=rec, procs=a.workers)
    summary = bench.write_summary(rows, run, scores)
    print(bench.table(summary))
    print(f"\n{run / 'summary.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cas", description="Code-Any-Shape: one image in, an editable 3D program out.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p, backend):
        p.add_argument("--model", default=DEFAULT_MODEL, help="a Hugging Face repo id or a local checkpoint")
        p.add_argument("--backend", choices=("transformers", "vllm"), default=backend)
        p.add_argument("--temperature", type=float, default=0.0, help="0 (default): greedy; above 0: sample")
        p.add_argument("--top-p", type=float, default=0.95)
        p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)

    def blender_arg(p, sandbox=True):
        p.add_argument("--blender", default=None, help="Blender 5.0.1 (default: $GEOFUNC_BLENDER, then PATH; with "
                                                          "GEOFUNC_RUNTIME=bpy the bpy module instead)")
        if sandbox:
            p.add_argument("--no-sandbox", action="store_true",
                           help="run programs unconfined: only where Linux has no Landlock, and only programs you trust")

    p = sub.add_parser("generate", help="images or meshes -> programs -> meshes")
    p.add_argument("inputs", nargs="+", help="canonical renders, other images of one object, or meshes "
                                             "(GLB, glTF, OBJ, STL, PLY, FBX)")
    p.add_argument("-o", "--out", default="outputs")
    model_args(p, "transformers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stream", action="store_true", help="print the program while it is written (transformers)")
    p.add_argument("--no-run", action="store_true", help="write the programs only")
    p.add_argument("--rotate", default=None, help="turn input meshes first, e.g. 'x90' or 'x90,z180' (degrees)")
    p.add_argument("--render-device", choices=("CPU", "GPU"), default="CPU")
    blender_arg(p)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("run", help="GeoFunc programs -> meshes")
    p.add_argument("programs", nargs="+")
    p.add_argument("-o", "--out", default="outputs")
    blender_arg(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("render", help="meshes -> canonical renders (the model's input)")
    p.add_argument("meshes", nargs="+")
    p.add_argument("-o", "--out", default="renders")
    p.add_argument("--rotate", default=None, help="e.g. 'x90' (degrees, Blender's Z-up world)")
    p.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    blender_arg(p, sandbox=False)
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("bench", help="evaluate on CAS-Bench")
    p.add_argument("--data", default=BENCH_DATA, help=f"a Hugging Face dataset (default: {BENCH_DATA}, downloaded on "
                                                       "first use) or a local copy of its Parquet files")
    p.add_argument("-o", "--out", required=True, help="the run directory (re-running resumes)")
    model_args(p, "vllm")
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="one decode per seed, for sampling (default: 0); the table is their mean")
    p.add_argument("--predictions", nargs="+", default=None,
                   help="score your own programs instead: JSONL files of {id, text}, one per decode")
    p.add_argument("--meshes", default=None, help="score meshes instead: a directory of <id>.glb (or .obj, .ply, .stl)")
    p.add_argument("--workers", type=int, default=None, help="Blender and scoring processes (default: CPUs - 1)")
    p.add_argument("--limit", type=int, default=None, help="the first N items only")
    blender_arg(p)
    p.set_defaults(fn=cmd_bench)

    a = ap.parse_args(argv)
    if getattr(a, "workers", 0) is None:
        from .bench import default_workers
        a.workers = default_workers()
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
