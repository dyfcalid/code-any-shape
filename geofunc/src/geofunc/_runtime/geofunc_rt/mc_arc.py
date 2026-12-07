"""MeshCoder's three-point arc, ported, and its centre form (spec 3, dual values).

`pf.shape.arc([p1, p2, p3])` (mc.py's Spec "arc3", realised by mc_bpylib.create_arc_by_3Dpoints) draws the circle
through the three points in a frame of its own (x = p1 - p2, z = -(p1 - p2) x (p1 - p3) normalised), takes the frame
angles of p1 and p3 in [0, 360), SORTS them and draws counter-clockwise (about the frame z) from the smaller to the
larger -- which need not be the arc through p2 -- as ceil(sweep / 90 deg) Bezier pieces.  This module ports that
geometry exactly (numpy, same operations) so that

  * the gf runtime can give the centre-form `gf.arc(r, start, sweep, at=)` a Spec whose three points MeshCoder turns
    into exactly that arc (`points_for`), and
  * a spelling rule can turn a three-point arc into the centre form of the arc MeshCoder actually draws
    (`centre_form`), refusing when the Bezier piece count would be ambiguous (a sweep within EPS_QUARTER of a multiple
    of 90 deg: ceil() could flip under rounding).

Module level: stdlib + numpy (Blender's bundled Python and conda).
"""
from __future__ import annotations

import math

import numpy as np

EPS_QUARTER = 1e-6        # deg: a drawn sweep this close to k * 90 deg makes the piece count ambiguous
HALF_PI = math.pi / 2
FRACTIONS = (0.5, 0.25, 0.75, 0.1, 0.9, 0.4, 0.6, 0.05, 0.95, 0.3, 0.7, 0.2, 0.8, 0.15, 0.85, 0.35, 0.65, 0.45, 0.55)


def cs(t):
    """(cos t, sin t), exact at multiples of pi / 2 (so a semicircle's end points carry no 1e-17 residue)"""
    k = t / HALF_PI
    kr = round(k)
    if abs(k - kr) < 1e-12:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(kr) % 4]
    return math.cos(t), math.sin(t)


def drawn(p1, p2, p3):
    """MeshCoder's arc through p1, p2, p3 (3-D): (centre, r, lo, hi, x_axis, y_axis); the drawn arc runs
    counter-clockwise about x_axis x y_axis from angle lo to hi (degrees, frame angles)"""
    p1, p2, p3 = (np.array(p, dtype=float) for p in (p1, p2, p3))
    n = np.cross(p1 - p2, p1 - p3)
    x = p1 - p2
    y = np.cross(p1 - p2, n)
    z = np.cross(x, y)
    if np.linalg.norm(x) < 1e-4:
        x = x * 1e5
    if np.linalg.norm(y) < 1e-4:
        y = y * 1e5
    if np.linalg.norm(z) < 1e-4:
        z = z * 1e5
    x, y, z = x / np.linalg.norm(x), y / np.linalg.norm(y), z / np.linalg.norm(z)
    M = np.array([x, y, z])
    q1, q2, q3 = M @ p1, M @ p2, M @ p3
    (x1, y1), (x2, y2), (x3, y3) = q1[:2], q2[:2], q3[:2]
    # find_circle (mc_bpylib.py), verbatim arithmetic (including its + 1e-10 on the denominator)
    D = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if D == 0:
        raise ValueError("collinear")
    cx = ((x1 ** 2 + y1 ** 2) * (y2 - y3) + (x2 ** 2 + y2 ** 2) * (y3 - y1) + (x3 ** 2 + y3 ** 2) * (y1 - y2)) / (D + 1e-10)
    cy = ((x1 ** 2 + y1 ** 2) * (x3 - x2) + (x2 ** 2 + y2 ** 2) * (x1 - x3) + (x3 ** 2 + y3 ** 2) * (x2 - x1)) / (D + 1e-10)
    r = math.sqrt((cx - x1) ** 2 + (cy - y1) ** 2)

    def ang(px, py):
        t = math.atan2(py - cy, px - cx)
        d = math.degrees(t)
        return d if t > 0 else d + 360
    s, e = ang(x1, y1), ang(x3, y3)
    lo, hi = min(s, e), max(s, e)
    c3 = M.T @ np.array([cx, cy, q1[2]])
    return c3, r, lo, hi, x, y


def pieces(sweep_deg):
    return int(math.ceil(sweep_deg / 90.0)) if sweep_deg > 90 else 1


def points_for(r, start, sweep, at=(0.0, 0.0), rotation=None, offset=None, directed=True, placements=None):
    """three 3-D points on the centre-form arc (z = 0; then turned by the XYZ Euler `rotation` and moved by `offset`
    when given: gf.place) whose MeshCoder arc is exactly that arc -- same circle, same end points, same side, same
    Bezier piece count, and (directed) the same direction: the Bezier starts at `start` -- in the profile frame and in
    the path frame; None when no trial middle point / order gives it.
    `placements` = [(rotation, offset), ...] replaces rotation / offset by a SEQUENCE of placements applied in order
    (gf.place(gf.place(arc, ...), ...): each one as transform_points does it, so a re-placed arc's points are the
    same float64 operations the GN side applies node by node)"""
    if placements is None:
        placements = [(rotation, offset)] if (rotation is not None or offset is not None) else []
    cx, cy = float(at[0]), float(at[1])
    a0, a1 = float(start), float(start) + float(sweep)

    def P(t):
        c, s = cs(t)
        return (cx + r * c, cy + r * s, 0.0)
    want = abs(math.degrees(sweep))
    tm = a0 + 0.5 * (a1 - a0)
    # the frame (x = p1 - p2) decides which of the two arcs MeshCoder draws: try middle points, then the reversed order
    for rev in (False, True):
        for f in FRACTIONS:
            pts = [P(a0), P(a0 + f * (a1 - a0)), P(a1), P(tm), P(a0)]
            if rev:
                pts = [pts[2], pts[1], pts[0], pts[3], pts[4]]
            for rot_k, off_k in placements:
                pts = transform_points(pts, rot_k or (0.0, 0.0, 0.0), off_k or (0.0, 0.0, 0.0))
            if _draws(pts[0], pts[1], pts[2], r, want, pts[3], start_point=pts[4] if directed else None):
                return pts[:3]
    return None


def mc_frame(p):
    """mc._m: a Z-up point in MeshCoder's frame (a sweep PATH is realised there; a profile in its own plane)"""
    return (float(p[0]), float(p[2]), -float(p[1]))


def _draws(p1, p2, p3, r, want, mid_point, start_point=None):
    """does MeshCoder draw the wanted arc (radius, sweep, mid point) from these points, with ONE Bezier piece count,
    in the profile frame (the points as given) AND in the path frame (mc._m)?  (The piece count is
    ceil(drawn sweep / 90 deg) of the DRAWN sweep: find_circle's + 1e-10 on its denominator biases the centre by
    ~1e-10 / D, so an off-centre semicircle can come out 180.00000007 deg = 3 pieces -- exactly as the original
    three-point text does; the spelling rule compares drawn_pieces of both.)"""
    seen = set()
    for frame in (lambda p: p, mc_frame):
        q1, q2, q3, qm = frame(p1), frame(p2), frame(p3), frame(mid_point)
        try:
            c3, rr, lo, hi, xa, ya = drawn(q1, q2, q3)
        except Exception:  # noqa: BLE001  (collinear / degenerate)
            return False
        # (find_circle's + 1e-10 bias moves the drawn circle by ~1e-10 / D: the side test allows 1e-4 deg / 1e-5 r,
        # far from the other arc)
        if abs(rr - abs(r)) > 1e-5 * max(1.0, abs(r)) or abs((hi - lo) - want) > 1e-4:
            return False
        seen.add(pieces(hi - lo))
        mid = math.radians((lo + hi) / 2.0)
        pm = c3 + rr * (math.cos(mid) * xa + math.sin(mid) * ya)
        if float(np.max(np.abs(pm - np.array(qm)))) > 1e-5 * max(1.0, abs(r)):
            return False
        if start_point is not None:
            # the DIRECTION: MeshCoder's Bezier starts at the frame angle lo; it must be the arc's own start, or a
            # sweep along it turns its profile the other way (2e-3 of the extent on MC chairs)
            t0 = math.radians(lo)
            ps = c3 + rr * (math.cos(t0) * xa + math.sin(t0) * ya)
            if float(np.max(np.abs(ps - np.array(frame(start_point))))) > 1e-5 * max(1.0, abs(r)):
                return False
    return len(seen) == 1


def drawn_pieces(pts):
    """the Bezier piece counts MeshCoder draws for three points, in the profile and in the path frame"""
    out = set()
    for frame in (lambda p: p, mc_frame):
        _c, _r, lo, hi, _x, _y = drawn(*[frame(p) for p in pts])
        out.add(pieces(hi - lo))
    return out


def transform_points(pts, rotation, at):
    """gf.place on the Spec's points: XYZ Euler, then translate (exact signed permutations for quarter turns, as
    cad.transform builds them)"""
    M = euler_matrix(rotation)
    t = np.array([float(c) for c in at], dtype=float)
    return [tuple(float(c) for c in (M @ np.array(p, dtype=float) + t)) for p in pts]


def euler_matrix(rotation):
    """the 3 x 3 matrix of an XYZ Euler (Blender's: Rz Ry Rx), exact signed permutations for quarter turns (cs),
    float64 sin / cos otherwise -- as cad.transform builds it"""
    rot = [float(c) for c in rotation]

    def rx(c, s):
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)

    def ry(c, s):
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)

    def rz(c, s):
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    return rz(*cs(rot[2])) @ ry(*cs(rot[1])) @ rx(*cs(rot[0]))


def centre_form(p1, p2, p3, tol=1e-9):
    """the centre form of the arc MeshCoder draws through p1, p2, p3, when it lies in a plane z = const parallel to
    XY: {'r', 'start' (the end MeshCoder's Bezier starts at), 'sweep' (radians; < 0 = clockwise, the drawn direction
    kept), 'at' (cx, cy), 'z'}; None otherwise"""
    c3, r, lo, hi, xa, ya = drawn(p1, p2, p3)
    nz = np.cross(xa, ya)
    if abs(abs(nz[2]) - 1.0) > tol:
        return None
    sw = hi - lo
    if min(abs(sw - 90.0 * k) for k in range(1, 5)) < EPS_QUARTER:
        amb = True
    else:
        amb = False

    def world_angle(frame_deg):
        t = math.radians(frame_deg)
        v = math.cos(t) * xa + math.sin(t) * ya
        return math.atan2(v[1], v[0])
    # MeshCoder's Bezier runs from lo to hi, counter-clockwise about its frame z: keep that DIRECTION (a sweep along the
    # arc turns its profile with it) -- counter-clockwise about +Z (sweep > 0) or clockwise (sweep < 0)
    start = world_angle(lo)
    if start <= -math.pi + 1e-12:          # atan2 of a -0.0: the same point as +pi
        start += 2 * math.pi
    sgn = 1.0 if nz[2] > 0 else -1.0
    return {"r": r, "start": start, "sweep": sgn * math.radians(sw), "at": (float(c3[0]), float(c3[1])), "z": float(c3[2]),
            "pieces": pieces(sw), "ambiguous": amb}


def euler_xyz(R):
    """XYZ Euler angles (a, b, c) of a rotation matrix R = Rz(c) Ry(b) Rx(a); None near gimbal lock"""
    R = np.asarray(R, dtype=float)
    sb = -R[2, 0]
    if abs(sb) > 1 - 1e-9:
        return None
    b = math.asin(max(-1.0, min(1.0, sb)))
    a = math.atan2(R[2, 1], R[2, 2])
    c = math.atan2(R[1, 0], R[0, 0])
    return a, b, c


def oblique_form(p1, p2, p3):
    """the arc MeshCoder draws through p1, p2, p3 as gf.place(gf.arc(r, 0, sweep), at=centre, rotation=(a, b, c)):
    the local +X runs from the centre to the arc's start, the local +Z is the axis it turns counter-clockwise about"""
    c3, r, lo, hi, xa, ya = drawn(p1, p2, p3)
    n = np.cross(xa, ya)
    t = math.radians(lo)
    u = math.cos(t) * xa + math.sin(t) * ya
    v = np.cross(n, u)
    R = np.column_stack([u, v, n])
    e = euler_xyz(R)
    sw = hi - lo
    return {"r": r, "sweep": math.radians(sw), "at": tuple(float(x) for x in c3), "rotation": e,
            "pieces": pieces(sw), "ambiguous": min(abs(sw - 90.0 * k) for k in range(1, 5)) < EPS_QUARTER}
