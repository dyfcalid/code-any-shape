"""CAS-Bench: generate, execute and score, as in the paper's main table.

CAS-Bench is the configuration ``cas-bench`` of the dataset CAS-600K on the Hugging Face Hub: Parquet files whose rows
hold the item's ``id``, ``domain``, ``image`` (the model's input, the canonical render), ``mesh`` (the reference GLB)
and ``seed`` (the seed its programs run with).  A local directory works too: those Parquet files, or

    manifest.jsonl     one item per line: {"id", "domain", "image": "images/<id>.png", "mesh": "meshes/<id>.glb"}
    images/, meshes/   the files it names (the item id is then the seed key)

A run directory holds everything a run writes; every step skips the work already done:

    predictions_s<k>.jsonl   decode k: {"id", "text", "n_tokens", "finish"}
    exec_s<k>/glb/<id>.glb   the meshes the programs built
    scores_s<k>.jsonl        {"id", "domain", "exec", "chamfer", "fscore", "iou", "success", "error"}
    summary.json, summary.md the table

Every rate and mean is over all items, a failure counting as 0; with several decodes, the table is their mean.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

BENCH_DATA = "Dyfcalid/CAS-600K"
BENCH_FILES = "data/cas-bench"       # the Parquet files of configuration cas-bench in that repository
DOMAINS = ("PART", "ARCH", "ITEM", "EQPT", "ORGA")
MESH_SUFFIXES = (".glb", ".gltf", ".obj", ".ply", ".stl")
SCORE_TIMEOUT = 600      # seconds to score one item


def load_bench(data: str = BENCH_DATA, limit: int | None = None) -> list[dict]:
    """The items ``{"id", "domain", "image", "mesh", "seed"}`` of a Hub dataset (downloaded on first use) or a local
    directory; from Parquet, the image and the mesh are bytes, otherwise paths."""
    root = Path(data)
    if not root.exists():
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(data, repo_type="dataset", allow_patterns=f"{BENCH_FILES}/*")) / BENCH_FILES
    if (root / "manifest.jsonl").exists():
        rows = [json.loads(line) for line in open(root / "manifest.jsonl") if line.strip()]
        for r in rows:
            r["image"], r["mesh"] = str(root / r["image"]), str(root / r["mesh"])
    else:
        import pyarrow.parquet as pq

        files = sorted(root.glob("*.parquet"))
        if not files:
            raise SystemExit(f"{root}: no Parquet files and no manifest.jsonl")
        rows = [{**r, "image": r["image"]["bytes"], "mesh": r["mesh"]["bytes"]} for f in files
                for r in pq.read_table(f, columns=["id", "domain", "image", "mesh", "seed"]).to_pylist()]
        rows.sort(key=lambda r: r["id"])
    return rows[:limit] if limit else rows


def _read_jsonl(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


# --------------------------------------------------------------------------------------------------- generate
def generate(rows, run_dir, *, model: str, seeds=(0,), temperature: float = 0.0, top_p: float = 0.95,
             max_new_tokens: int = 12288, backend: str = "vllm", log=print) -> None:
    """Decode every item once per seed into predictions_s<seed>.jsonl (items already there are skipped); greedy by
    default, sampled with temperature > 0."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    todo = {s: [r for r in rows if r["id"] not in _read_jsonl(run_dir / f"predictions_s{s}.jsonl")] for s in seeds}
    if not any(todo.values()):
        return
    how = "greedy" if temperature == 0 else f"temperature {temperature}, top-p {top_p}"
    log(f"generate: {sum(map(len, todo.values()))} decodes ({backend}, {how})")
    files = {s: open(run_dir / f"predictions_s{s}.jsonl", "a") for s in seeds}
    try:
        if backend == "vllm":
            from .vllm_backend import generate_batch
            requests = [(s, r["id"], r["image"]) for s in seeds for r in todo[s]]
            for i, out in enumerate(generate_batch(requests, model=model, temperature=temperature, top_p=top_p,
                                                   max_new_tokens=max_new_tokens), 1):
                files[out["seed"]].write(json.dumps({k: out[k] for k in ("id", "text", "n_tokens", "finish")}) + "\n")
                if i % 256 == 0 or i == len(requests):
                    for f in files.values():
                        f.flush()
                    log(f"generate: {i} / {len(requests)}")
        else:
            from .model import CodeAnyShape
            from .vllm_backend import row_seed
            m = CodeAnyShape(model)
            for s in seeds:
                for i, r in enumerate(todo[s]):
                    g = m.generate(r["image"], temperature=temperature, top_p=top_p,
                                   seed=row_seed(s, r["id"]), max_new_tokens=max_new_tokens)
                    files[s].write(json.dumps({"id": r["id"], "text": g.text, "n_tokens": g.n_tokens,
                                               "finish": g.finish}) + "\n")
                    files[s].flush()
                    if (i + 1) % 50 == 0:
                        log(f"generate: seed {s}: {i + 1} / {len(todo[s])}")
    finally:
        for f in files.values():
            f.close()


# ---------------------------------------------------------------------------------------------------- execute
def execute(rows, run_dir, seed: int, *, workers: int = 8, blender: str | None = None, sandbox: bool = True,
            log=print) -> dict:
    """Run decode `seed`'s programs -> exec_s<seed>/glb/<id>.glb; -> {id: status record}."""
    from .execute import run_programs

    run_dir = Path(run_dir)
    preds = _read_jsonl(run_dir / f"predictions_s{seed}.jsonl")
    missing = [r["id"] for r in rows if r["id"] not in preds]
    if missing:
        raise SystemExit(f"predictions_s{seed}.jsonl has no prediction for {len(missing)} items (e.g. {missing[0]})")
    t0 = time.time()
    rec = run_programs([{"id": r["id"], "text": preds[r["id"]]["text"], "seed": r.get("seed")} for r in rows],
                       run_dir / f"exec_s{seed}", workers=workers, blender=blender, sandbox=sandbox)
    log(f"execute: decode {seed}: {sum(1 for v in rec.values() if v.get('ok'))} / {len(rows)} programs built a mesh "
        f"({time.time() - t0:.0f} s)")
    return rec


# ------------------------------------------------------------------------------------------------------ score
def _score_child(task, q):
    from .metrics import score
    item_id, pred, ref = task
    try:
        q.put({"id": item_id, **score(pred, ref)})
    except Exception as e:  # noqa: BLE001
        q.put({"id": item_id, "error": f"{type(e).__name__}: {e}"[:300]})


def _score_all(tasks, procs: int, timeout: float = SCORE_TIMEOUT):
    """metrics.score over (id, pred, ref) tasks, one forked process per item, at most `procs` at a time; an item that
    takes longer than `timeout` is a miss.  Yields one record per task."""
    import scipy.spatial  # noqa: F401  (imported once, inherited by every child)
    import trimesh  # noqa: F401

    from . import metrics  # noqa: F401

    ctx = mp.get_context("fork")
    pending, running = list(reversed(tasks)), {}
    while pending or running:
        while pending and len(running) < procs:
            t = pending.pop()
            q = ctx.Queue()
            p = ctx.Process(target=_score_child, args=(t, q))
            p.start()
            running[t[0]] = (p, time.time(), q)
        time.sleep(0.05)
        for item_id, (p, t0, q) in list(running.items()):
            try:
                res = q.get_nowait()
            except Exception:  # noqa: BLE001  (empty)
                res = None
            if res is None and not p.is_alive():
                try:
                    res = q.get(timeout=5)
                except Exception:  # noqa: BLE001
                    res = {"id": item_id, "error": f"the scorer died (exit {p.exitcode})"}
            if res is None and time.time() - t0 > timeout:
                p.kill()
                res = {"id": item_id, "error": f"scoring took longer than {timeout:.0f} s"}
            if res is not None:
                p.join(timeout=5)
                del running[item_id]
                yield res


def find_mesh(mesh_dir, item_id: str) -> str | None:
    for suffix in MESH_SUFFIXES:
        p = Path(mesh_dir) / f"{item_id}{suffix}"
        if p.exists() and p.stat().st_size > 0:
            return str(p)
    return None


def score(rows, run_dir, seed: int, *, exec_records: dict | None = None, mesh_dir=None, procs: int = 8,
          log=print) -> list[dict]:
    """Score decode `seed` (its built meshes) or, with `mesh_dir`, meshes made by any method (``<id>.glb`` etc.)
    -> scores_s<seed>.jsonl."""
    run_dir = Path(run_dir)
    out = run_dir / f"scores_s{seed}.jsonl"
    done = _read_jsonl(out)
    rec, tasks = {}, []
    for r in rows:
        if r["id"] in done:
            continue
        if mesh_dir is not None:
            pred, built = find_mesh(mesh_dir, r["id"]), None
        else:
            glb = run_dir / f"exec_s{seed}" / "glb" / f"{r['id']}.glb"
            built = bool((exec_records or {}).get(r["id"], {}).get("ok")) and glb.exists() and glb.stat().st_size > 0
            pred = str(glb) if built else None
        rec[r["id"]] = {"id": r["id"], "domain": r.get("domain"), "exec": built, "chamfer": None, "fscore": None,
                        "iou": None, "success": False}
        if pred is None:
            rec[r["id"]]["error"] = "no mesh"
        else:
            tasks.append((r["id"], pred, r["mesh"]))
    if tasks:
        t0 = time.time()
        with open(out, "a") as f:
            for res in _score_all(tasks, procs):
                row = rec.pop(res["id"])
                row.update(res)
                f.write(json.dumps(row) + "\n")
            for row in rec.values():
                f.write(json.dumps(row) + "\n")
        log(f"score: decode {seed}: {len(tasks)} meshes scored ({time.time() - t0:.0f} s)")
    elif rec:
        with open(out, "a") as f:
            for row in rec.values():
                f.write(json.dumps(row) + "\n")
    scores = _read_jsonl(out)
    return [scores[r["id"]] for r in rows]


# -------------------------------------------------------------------------------------------------- summarize
def summarize(rows, scores_by_seed: dict) -> dict:
    """The table: Exec, Succ., F@0.02 and IoU-s. over all items (x100) and success per domain, mean over decodes."""
    def one(scores):
        n = len(scores)
        res = {"exec": None if any(s["exec"] is None for s in scores) else 100 * sum(bool(s["exec"]) for s in scores) / n,
               "success": 100 * sum(bool(s["success"]) for s in scores) / n,
               "f@0.02": 100 * sum(s["fscore"] or 0.0 for s in scores) / n,
               "iou": 100 * sum(s["iou"] or 0.0 for s in scores) / n}
        for d in DOMAINS:
            sub = [s for s, r in zip(scores, rows) if r.get("domain") == d]
            res[d] = 100 * sum(bool(s["success"]) for s in sub) / len(sub) if sub else None
        return res

    per = {str(k): one(v) for k, v in scores_by_seed.items()}
    keys = next(iter(per.values())).keys()
    mean = {}
    for k in keys:
        vals = [p[k] for p in per.values()]
        mean[k] = None if any(v is None for v in vals) else round(sum(vals) / len(vals), 3)
    return {"items": len(rows), "decodes": list(per), "mean": mean,
            "per_decode": {s: {k: (None if v is None else round(v, 3)) for k, v in p.items()} for s, p in per.items()}}


def table(summary: dict) -> str:
    m = summary["mean"]
    fmt = lambda v: "/" if v is None else f"{v:.1f}"  # noqa: E731
    head = ["Exec", "Succ.", "F@0.02", "IoU-s.", *DOMAINS]
    vals = [m["exec"], m["success"], m["f@0.02"], m["iou"], *(m[d] for d in DOMAINS)]
    return "\n".join([f"CAS-Bench: {summary['items']} items, {len(summary['decodes'])} decode(s)", "",
                      "| " + " | ".join(head) + " |", "|" + "---:|" * len(head),
                      "| " + " | ".join(fmt(v) for v in vals) + " |"])


def write_summary(rows, run_dir, scores_by_seed: dict) -> dict:
    run_dir = Path(run_dir)
    s = summarize(rows, scores_by_seed)
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    (run_dir / "summary.md").write_text(table(s) + "\n")
    return s


def default_workers() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    return max(1, n - 1)
