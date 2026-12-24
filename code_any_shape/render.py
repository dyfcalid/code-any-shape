"""A mesh -> the model's input image: the canonical render of ``blender/render_canonical.py``, in Blender 5.0.1 or, with
GEOFUNC_RUNTIME=bpy, in the bpy module (``geofunc[bpy]`` or ``geofunc setup``)."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "blender" / "render_canonical.py"
MESH_TYPES = (".glb", ".gltf", ".obj", ".stl", ".ply", ".fbx")


def find_blender(blender: str | None = None) -> str:
    """The Blender binary: `blender`, else $GEOFUNC_BLENDER, else `blender` on PATH."""
    exe = blender or os.environ.get("GEOFUNC_BLENDER") or shutil.which("blender")
    if not exe:
        raise FileNotFoundError("no Blender 5.0.1 found: pass --blender or set GEOFUNC_BLENDER (or use the bpy module: "
                                "geofunc[bpy] or `geofunc setup`, then GEOFUNC_RUNTIME=bpy)")
    return exe


def render_command(blender: str | None = None) -> list[str]:
    """What runs the render script: the Blender binary (`find_blender`) or the Python of geofunc's bpy runtime.  The
    choice is geofunc's own, as for programs: `blender` is always the binary, else $GEOFUNC_RUNTIME decides."""
    from geofunc.exec import runtimes

    if runtimes.resolve(blender=blender) == "bpy":
        return [runtimes.select("bpy").exe, "-I", "-B", str(SCRIPT)]
    return [find_blender(blender), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "--python",
            str(SCRIPT)]


def rotation_matrix(spec: str | None):
    """'x90,z-90' (degrees, applied left to right, in Blender's Z-up world) -> a row-major 3x3 matrix, or None."""
    if not spec:
        return None
    m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for step in spec.replace(" ", "").split(","):
        axis, deg = step[0].lower(), float(step[1:])
        c, s = round(math.cos(math.radians(deg)), 12), round(math.sin(math.radians(deg)), 12)
        r = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
             "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
             "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
        m = [[sum(r[i][k] * m[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return m


def render_mesh(mesh: str | Path, out_png: str | Path, *, ref_glb: str | Path | None = None, rotate: str | None = None,
                blender: str | None = None, device: str = "CPU", threads: int = 0, timeout: int = 900) -> dict:
    """Render `mesh` (GLB, glTF, OBJ, STL, PLY or FBX) to `out_png` as the model's input.

    ref_glb: also write the mesh as a plain GLB (after `rotate`), the reference for the metrics.  rotate: turn the
    mesh before rendering, e.g. 'x90' to stand a Y-up mesh upright.  Returns the render record (normalization, camera)."""
    cmd = render_command(blender) + ["--", "--in", str(mesh), "--out", str(out_png), "--device", device.upper(),
                                     "--threads", str(threads)]
    if ref_glb:
        cmd += ["--ref-glb", str(ref_glb)]
    rot = rotation_matrix(rotate)
    if rot:
        cmd += ["--rot=" + ",".join(f"{x:.12g}" for row in rot for x in row)]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    for line in p.stdout.splitlines():
        if line.startswith("CAS_RENDER "):
            return json.loads(line[len("CAS_RENDER "):])
        if line.startswith("CAS_RENDER_ERROR "):
            raise RuntimeError(f"render of {mesh} failed: {line[len('CAS_RENDER_ERROR '):]}")
    tail = "\n".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-15:])
    raise RuntimeError(f"render of {mesh} failed (Blender exit {p.returncode}):\n{tail}")
