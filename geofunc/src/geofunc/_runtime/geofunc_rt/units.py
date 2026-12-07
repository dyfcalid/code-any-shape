"""Unit conversions shared by the gf v0 runtime (geofunc_rt/gf_ns.py) and its tests.  Stdlib only.

gf text writes angles in radians (G14; exact pi multiples as `k * math.pi / q`).  The v0 lathe takes degrees and makes
ceil(resolution * deg / 360) segments, so a float round-trip error can add a segment: math.degrees(17 * math.pi / 12)
is 255.00000000000003, and ceil(24 * that / 360) = 18 instead of 17 (57 vs 60 vertices).  v0_degrees
snaps the converted value to 9 decimals when it lies within 1e-9 degrees of that, so every k * 180 / q angle
(q in 1, 2, 3, 4, 6, 8, 12) arrives as the exact degree literal the pf text wrote
(the development repository's drift test checks every such angle at resolutions 3..128).
"""
import math

SNAP_DECIMALS = 9
SNAP_TOL = 1e-9


def v0_degrees(angle):
    d = math.degrees(angle)
    r = round(d, SNAP_DECIMALS)
    return r if abs(d - r) < SNAP_TOL else d
