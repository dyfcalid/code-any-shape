"""Code-Any-Shape: one image of an object in, an editable 3D program out.

    from code_any_shape import CodeAnyShape, run_program

    model = CodeAnyShape()                                   # Dyfcalid/code-any-shape-4b
    program = model.generate("examples/images/gear.png").text
    run_program(program, "gear.glb")                         # Blender 5.0.1 through geofunc
"""
from .execute import extract_code, run_program, run_programs
from .images import prepare_image
from .metrics import chamfer_stats, voxel_iou
from .model import DEFAULT_MODEL, SYSTEM_PROMPT, USER_PROMPT, CodeAnyShape, Generation, load_image
from .render import render_mesh

__version__ = "1.0.0"

__all__ = ["CodeAnyShape", "Generation", "load_image", "prepare_image", "render_mesh", "extract_code", "run_program",
           "run_programs", "chamfer_stats", "voxel_iou", "DEFAULT_MODEL", "SYSTEM_PROMPT", "USER_PROMPT"]
