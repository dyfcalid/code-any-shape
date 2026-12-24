"""Run GeoFunc programs: model output -> program -> mesh (GLB).

Programs run through the ``geofunc`` package: Blender 5.0.1 (or geofunc's bpy runtime), one thread, a sandbox, a reset
before every program and random draws seeded by the item's key, so a program builds the same mesh every time.  Model
outputs run in the permissive namespace, as in the paper's evaluation.
"""
from __future__ import annotations

import ast
from pathlib import Path

TIMEOUT = 600      # seconds one program may run
MEM_GB = 32        # memory cap of one program


def extract_code(text: str) -> str | None:
    """The Python program in a model output (code fences and surrounding prose tolerated), or None."""
    if not text or not text.strip():
        return None
    if "```" in text:
        blocks = [b[len("python"):] if b.startswith("python") else b for b in text.split("```")[1::2]]
        blocks = [b for b in blocks if "def " in b]
        if blocks:
            text = blocks[0]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    if all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in tree.body):
        return None
    return text


def run_program(program: str | Path, out_glb: str | Path, *, seed_key: str | None = None, timeout: int = TIMEOUT,
                mem_gb: int = MEM_GB, blender: str | None = None, sandbox: bool = True) -> dict:
    """One program (its text, a model output or a .py file) -> `out_glb`.  Returns geofunc's status record:
    ``ok``, ``glb`` when it built a mesh, ``error`` when not."""
    import geofunc

    is_file = isinstance(program, Path) or ("\n" not in program and program.endswith(".py"))
    path = Path(program) if is_file else None
    text = path.read_text() if path else program
    code = extract_code(text)
    if code is None:
        return {"ok": False, "error": "no Python program in the text"}
    key = seed_key or (path.stem if path else "program")
    return geofunc.run(code, str(out_glb), seed_key=key, blender=blender, timeout=timeout, mem_gb=mem_gb,
                       sandbox=sandbox, strict=False)


def run_programs(items, out_dir: str | Path, *, workers: int = 8, timeout: int = TIMEOUT, mem_gb: int = MEM_GB,
                 blender: str | None = None, sandbox: bool = True, log=None) -> dict:
    """Many programs, each in a Blender process of its own: items ``[{"id", "text", "seed"}]`` -> ``{id: status
    record}``, meshes in ``out_dir/glb/<id>.glb``.  Random draws start from the item's ``seed`` when it has one (as
    CAS-600K's rows do), else from its id as the seed key.  A second call with the same `out_dir` runs only the items
    without a result."""
    import geofunc

    work, records = [], {}
    for it in items:
        code = extract_code(it["text"])
        if code is None:
            records[it["id"]] = {"id": it["id"], "ok": False, "error": "no Python program in the text"}
        else:
            work.append({"id": it["id"], "text": code, **({"seed": it["seed"]} if it.get("seed") is not None else {})})
    if work:
        records.update(geofunc.run_many(work, str(out_dir), workers=workers, timeout=timeout, mem_gb=mem_gb,
                                        blender=blender, sandbox=sandbox, log=log, strict=False, isolate=True))
    return records
