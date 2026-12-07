# geofunc core (geofunc_rt/_core): copied from procfunc 0.35.1 `nodes/texture.py` and trimmed to the statements gf-1 reaches (BSD-3: LICENSE, NOTICE)
"""
Texture node bindings for Blender (ShaderNodeTex*).

These pattern-generator nodes (noise, voronoi, etc.) work in BOTH shader and
geometry node trees. They live in their own module to avoid the misleading
implication that they are shader-only.
"""

import logging
from typing import Literal


logger = logging.getLogger(__name__)


TNoiseType = Literal[
    "MULTIFRACTAL",
    "FBM",
    "RIDGED_MULTIFRACTAL",
    "HYBRID_MULTIFRACTAL",
    "HETERO_TERRAIN",
]
TNoiseDimensions = Literal["1D", "2D", "3D", "4D"]
TDistanceMetric = Literal["EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI"]
TTextureInterpolationType = Literal["Linear", "Closest", "Cubic", "Smart"]  # TODO

_NOISE_OFFSET_TYPES = {"RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL", "HETERO_TERRAIN"}
_NOISE_GAIN_TYPES = {"RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL"}






































