"""    blend(parts, *, voxel, radius)                                                              -> Mesh   (5.7)
    coil(profile, r, pitch, turns, *, growth=1, segments=32, lefthand=False, caps=False,
         at=(0, 0, 0), rotation=(0, 0, 0), tag=None)                                            -> Mesh   (5.3)
    loft(sections, ..., spine=points)  (the spine feature of gf.loft@v1: spine_sections below; cad_loft.loft_v1)

coil -- the self-similar growth sweep of a MERIDIAN profile about +Z (Raup's coiling model: shells, horns; with
growth = 1 a screw sweep of a thread profile, the CAD helical sweeps of a profile in a plane through the axis).  For u
in [0, turns] (n = max(int(float32(segments) * float32(turns)), 1) steps, u_k = turns * k / n, as gf.helix):
    s(u) = growth ** u          theta(u) = +-2 pi u (+ counter-clockwise seen from +Z; lefthand=True -> -)
    rho(u) = r * s(u)           z(u) = pitch * (s(u) - 1) / ln(growth)   (growth = 1: pitch * u)
and the profile point (x, y) (x radial, y along +Z, about the spiral point) lands at radius rho(u) + s(u) x, height
z(u) + s(u) y, angle theta(u): the whole section scales by s(u) about the apex -- the curve z = c (rho - r) is a cone,
pitch is the rise per turn at u = 0, growth the per-turn scale factor (Raup's W).  Faces: quads between consecutive
rings, outward for a counter-clockwise profile (the winding follows the profile's orientation and the hand); caps=True
closes both ends with one n-gon each.  `profile` = a closed list of 2-D points or a closed 2-D profile value (gf.circle,
gf.ellipse, gf.rect, gf.polygon, ...: its evaluated points, sketch plane z = 0); then rotation (XYZ Euler) and at.
Refusals: |turns * ln(growth)| > ln(1e6) (the section scales past 1e6 or below 1e-6:
refuse:coil(growth), computed in logs so no overflow), r + min(profile x) < 0 (the profile crosses the axis: a
self-intersecting body, refuse:coil(axis)), more than STEPS_MAX rings (refuse:coil(steps)).
Lowering: an island (the vertices computed in float64 from the formula, bmesh-free from_pydata, the spec 8.1 exit
order) -- the formula IS the semantics (probe: vertices vs the formula, max error float32 rounding).
"""
from __future__ import annotations

import math
import numbers

import numpy as np

VERSION = "gf_organic-2026-10-21c"
WORDS = ("blend",)
BAND_PAD = 3                    # voxels of narrow band beyond the radius (the closing's second grid reads -radius)
BAND_MAX = 64                   # voxels: a larger band is refused (memory; radius > 61 voxels)
PROFILE_MAX = 100000            # profile / section points
F32_MAX = 3.4028234663852886e+38
PLANAR_TOL = 1e-9               # |z| of a realised 2-D profile point
SPINE_CONE = 0.75               # |T_0 . Z| >= SPINE_CONE (within 41.41 deg of vertical): N_0 = +Y projected, else +Z
SPINE_CONE_GAP = 1e-3
VOXELS_MAX = 2.0e6              # blend: estimated narrow-band voxels sum(part area) / voxel^2 * band (a heuristic;
TURN_TOL = 1e-9                 # a spine reversal (the two segment directions opposite) is refused


class Refused(ValueError):
    """refuse rather than approximate (spec 5.6 / 8.4); `note` = the row note refuse:<word>(<reason>)"""

    def __init__(self, word, reason, detail=""):
        self.word, self.reason, self.note = word, reason, f"refuse:{word}({reason})"
        super().__init__(f"gf.{word}: {self.note}" + (f": {detail}" if detail else ""))


# ================================================================================================ helpers
def _real(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _socket(v):
    return any(c.__name__ == "ProcNode" for c in type(v).__mro__)


def _finite(word, name, v):
    if not _real(v):
        raise TypeError(f"gf.{word}: {name} takes a number, got {type(v).__name__}")
    f = float(v)
    if not math.isfinite(f) or abs(f) > F32_MAX:
        raise ValueError(f"gf.{word}: {name} = {v!r} is not a finite float32 number")
    return f


def _vec3(word, name, v):
    if isinstance(v, (str, bytes)) or _socket(v):
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}")
    try:
        t = tuple(v)
    except TypeError:
        raise TypeError(f"gf.{word}: {name} takes 3 numbers, got {v!r}") from None
    if len(t) != 3:
        raise ValueError(f"gf.{word}: {name} takes 3 numbers, got {len(t)}")
    return tuple(_finite(word, name, c) for c in t)


def _node(node_type, inputs, attrs=None):
    from .._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=dict(attrs or {}))


def _mesh_value(word, name, v):
    if isinstance(v, (list, tuple)):
        raise TypeError(f"gf.{word}: {name} takes ONE value, got a {type(v).__name__}")
    if not _socket(v):
        raise TypeError(f"gf.{word}: {name} takes a geometry value, got {type(v).__name__}")
    try:
        from ..edge_ops import layer as _layer
        _mc = _layer("mc")
        if _mc._spec_of(v) is not None:
            raise TypeError(f"gf.{word}: {name} is a MeshCoder curve Spec (a profile), not a closed body")
    except ImportError:  # pragma: no cover
        pass
    return v


def _is_point2(p):
    return isinstance(p, (tuple, list)) and len(p) in (2, 3) and all(_real(c) for c in p)


def profile_points(prof, word, name="profile"):
    """a closed 2-D profile -> (m, 2) float64 points in order, the closing duplicate dropped.  A list of (x, y) points
    (or (x, y, 0)) as written; a profile VALUE -> its evaluated points (one cyclic spline, sketch plane z = 0;
    geofunc_rt/words/cad_loft._realize_splines, the loft / solid realisation)."""
    if isinstance(prof, (list, tuple)) and prof and all(_is_point2(p) for p in prof):
        P = []
        for p in prof:
            c = [_finite(word, name, x) for x in p]
            if len(c) == 3 and c[2] != 0.0:
                raise ValueError(f"gf.{word}: {name} points are 2-D (x, y); got z = {c[2]!r}")
            P.append(c[:2])
        P = np.asarray(P, dtype=np.float64)
        if len(P) >= 2 and np.array_equal(P[0], P[-1]):
            P = P[:-1]
    elif _socket(prof):
        from . import cad_loft
        try:
            from ..edge_ops import layer as _layer
            _mc = _layer("mc")
            sp = _mc._spec_of(prof)
        except ImportError:  # pragma: no cover
            sp = None
        if sp is not None and getattr(sp, "kind", None) not in ("circle", "rect", "ellipse", "polygon"):
            raise TypeError(f"gf.{word}: {name} is a MeshCoder {sp.kind} curve, not a closed 2-D profile")
        sps = cad_loft._realize_splines([prof])
        if len(sps) != 1:
            raise ValueError(f"gf.{word}: {name} has {len(sps)} splines; one closed 2-D curve")
        V, cyc, _tag = sps[0]
        if not cyc:
            raise ValueError(f"gf.{word}: {name} is an open curve; a closed 2-D profile")
        if np.abs(V[:, 2]).max(initial=0.0) > PLANAR_TOL:
            raise ValueError(f"gf.{word}: {name} is not in its sketch plane z = 0 (a 2-D profile; place the result)")
        P = np.asarray(V[:, :2], dtype=np.float64)
    else:
        raise TypeError(f"gf.{word}: {name} takes a closed list of 2-D points or a 2-D profile value, got "
                        f"{type(prof).__name__}")
    if len(P) < 3:
        raise ValueError(f"gf.{word}: {name} needs at least 3 points, got {len(P)}")
    if len(P) > PROFILE_MAX:
        raise Refused(word, "points", f"{len(P)} > {PROFILE_MAX} profile points")
    return P


# ================================================================================================ blend
def blend(parts, *, voxel, radius):
    """gf.blend (spec 5.7): the SDF smooth union of closed bodies (module docstring)"""
    w = "blend"
    if not isinstance(parts, (list, tuple)) or not parts:
        raise TypeError("gf.blend: parts takes a non-empty list of closed bodies")
    ps = [_mesh_value(w, f"parts[{i}]", p) for i, p in enumerate(parts)]
    vx = _finite(w, "voxel", voxel)
    if not vx > 0:
        raise ValueError(f"gf.blend: voxel = {voxel!r} must be > 0")
    rr = _finite(w, "radius", radius)
    if not rr > 0:
        raise ValueError(f"gf.blend: radius = {radius!r} must be > 0 (a voxel union of the parts is "
                         "gf.remesh(gf.assembly(parts), voxel))")
    band = BAND_PAD + int(math.ceil(rr / vx))
    if band > BAND_MAX:
        raise Refused(w, "band", f"radius / voxel = {rr / vx:.4g}: a narrow band of {band} > {BAND_MAX} voxels")
    check_parts(ps, vx, band)
    grids = [_node("GeometryNodeMeshToSDFGrid", {"Mesh": _realized(p), "Voxel Size": vx, "Band Width": band})
             for p in ps]
    u = grids[0] if len(grids) == 1 else _node("GeometryNodeSDFGridBoolean", {"Grid 2": grids},
                                               {"operation": "UNION"})
    m1 = _node("GeometryNodeGridToMesh", {"Grid": u, "Threshold": rr, "Adaptivity": 0.0})
    g2 = _node("GeometryNodeMeshToSDFGrid", {"Mesh": m1, "Voxel Size": vx, "Band Width": band})
    return _node("GeometryNodeGridToMesh", {"Grid": g2, "Threshold": -rr, "Adaptivity": 0.0})


def _realized(p):
    return _node("GeometryNodeRealizeInstances", {"Geometry": p, "Selection": True, "Realize All": True, "Depth": 0})


def check_parts(ps, vx, band):
    """realise each part once and refuse what blend cannot read (module docstring): no inside -> refuse:blend(open),
    too many narrow-band voxels -> refuse:blend(voxels); a non-mesh component -> TypeError (seledit._enter).  The
    Blender state a program can see is restored (query._scoped).  Returns (total area, estimated voxels)."""
    from . import query
    return query._scoped(_check_parts)(ps, vx, band)


def _check_parts(ps, vx, band):
    from . import seledit
    area = 0.0
    for i, p in enumerate(ps):
        ob = seledit._enter(p, "blend", f"parts[{i}]")
        try:
            me = ob.data
            nf, ne = len(me.polygons), len(me.edges)
            if nf == 0:
                raise Refused("blend", "open", f"parts[{i}] has no faces: blend reads closed bodies (an inside)")
            li = np.empty(len(me.loops), dtype=np.int32)
            me.loops.foreach_get("edge_index", li)
            nb = int((np.bincount(li, minlength=ne) < 2).sum())
            if nb:
                raise Refused("blend", "open", f"parts[{i}] has {nb} edges on fewer than two faces (an open sheet / a "
                                               "wire): blend reads closed bodies (an inside)")
            a = np.empty(nf, dtype=np.float32)
            me.polygons.foreach_get("area", a)
            area += float(a.astype(np.float64).sum())
        finally:
            seledit._drop(ob)
    est = area / (vx * vx) * band
    if est > VOXELS_MAX:
        raise Refused("blend", "voxels", f"about {est:.3g} narrow-band voxels (part area {area:.4g} / voxel^2 * band "
                                         f"{band}) > {VOXELS_MAX:.3g}: a larger voxel")
    return area, est


# ================================================================================================ loft spine=
def spine_frames(spine, word="loft"):
    """spine -> (P (m, 3), T, N, X): the rotation-minimising frames of the module docstring (float64)"""
    if isinstance(spine, (str, bytes)) or _socket(spine):
        raise TypeError(f"gf.{word}: spine= takes a list of 3-D points")
    try:
        pts = list(spine)
    except TypeError:
        raise TypeError(f"gf.{word}: spine= takes a list of 3-D points") from None
    if len(pts) < 2:
        raise ValueError(f"gf.{word}: spine= needs at least 2 points")
    P = np.asarray([_vec3(word, "spine", p) for p in pts], dtype=np.float64)
    D = np.diff(P, axis=0)
    L = np.linalg.norm(D, axis=1)
    if (L <= 0).any():
        raise ValueError(f"gf.{word}: spine= has two equal consecutive points")
    U = D / L[:, None]
    m = len(P)
    T = np.empty_like(P)
    T[0], T[-1] = U[0], U[-1]
    for i in range(1, m - 1):
        b = U[i - 1] + U[i]
        nb = np.linalg.norm(b)
        if nb <= TURN_TOL:
            raise ValueError(f"gf.{word}: spine= reverses at point {i} (no tangent)")
        T[i] = b / nb
    Z = np.array([0.0, 0.0, 1.0])
    cz = abs(float(T[0] @ Z))
    if abs(cz - SPINE_CONE) < SPINE_CONE_GAP:
        raise Refused(word, "spine_frame", f"the spine starts {math.degrees(math.acos(min(cz, 1.0))):.4f} degrees from "
                                           f"vertical, on the frame switch (|T_0 . Z| = {cz:.6g}, within "
                                           f"{SPINE_CONE_GAP:g} of {SPINE_CONE}): write the spine turned and place it")
    up = np.array([0.0, 1.0, 0.0]) if cz >= SPINE_CONE else Z
    N = np.empty_like(P)
    n0 = up - (up @ T[0]) * T[0]
    N[0] = n0 / np.linalg.norm(n0)
    for i in range(1, m):
        v1 = P[i] - P[i - 1]
        c1 = float(v1 @ v1)
        rL = N[i - 1] - (2.0 / c1) * float(v1 @ N[i - 1]) * v1
        tL = T[i - 1] - (2.0 / c1) * float(v1 @ T[i - 1]) * v1
        v2 = T[i] - tL
        c2 = float(v2 @ v2)
        ni = rL if c2 <= 1e-30 else rL - (2.0 / c2) * float(v2 @ rL) * v2
        ni = ni - float(ni @ T[i]) * T[i]
        N[i] = ni / np.linalg.norm(ni)
    X = np.cross(N, T)
    return P, T, N, X


def spine_sections(sections, spine, word="loft"):
    """the sections placed on the spine: a list of closed lists of 3-D points (float), one per section"""
    if not isinstance(sections, (list, tuple)):
        raise TypeError(f"gf.{word}: sections takes a list (with spine=)")
    P, T, N, X = spine_frames(spine, word)
    if len(sections) != len(P):
        raise ValueError(f"gf.{word}: {len(sections)} sections for {len(P)} spine points (one point per section)")
    out = []
    for i, sec in enumerate(sections):
        S = profile_points(sec, word, f"sections[{i}]")
        Q = P[i][None, :] + S[:, 0:1] * X[i][None, :] + S[:, 1:2] * N[i][None, :]
        out.append([tuple(float(c) for c in q) for q in Q])
    return out


# ================================================================================================ exports
def _label(fn, word):
    fn._gf_impl = f"gf_words.organic.{word}_v1"
    return fn


IMPLEMENTATIONS = {w: {"v1": _label(f, w)} for w, f in (("blend", blend),)}

NODE_INPUTS = {
    "blend": {
        "GeometryNodeRealizeInstances (per part)": {"Geometry": "<link: part>", "Selection": True, "Realize All": True,
                                                    "Depth": 0},
        "GeometryNodeMeshToSDFGrid (per part)": {"Mesh": "<link: realised part>", "Voxel Size": "<voxel>",
                                                 "Band Width": f"<{BAND_PAD} + ceil(radius / voxel)>"},
        "GeometryNodeSDFGridBoolean (two or more parts)": {"@operation": "UNION", "Grid 2": "<links: the part grids, "
                                                           "in parts order>",
                                                           "Grid 1": "(unavailable for UNION: not read)"},
        "GeometryNodeGridToMesh (dilate)": {"Grid": "<link: union>", "Threshold": "<radius>",
                                                        "Adaptivity": 0.0},
        "GeometryNodeMeshToSDFGrid (re-distance)": {"Mesh": "<link: dilated mesh>",
                                                                "Voxel Size": "<voxel>", "Band Width": "<band>"},
        "GeometryNodeGridToMesh (erode)": {"Grid": "<link>", "Threshold": "<-radius>",
                                                       "Adaptivity": 0.0},
    },
}

SEMANTICS = {
    "blend": "blend(parts, *, voxel, radius) -> Mesh: the SDF smooth union of closed bodies -- each part realised "
             "(Realize Instances) to an SDF grid (Mesh to SDF Grid, Voxel Size = voxel, Band Width = 3 + ceil(radius "
             "/ voxel)), the grids' UNION (SDF Grid Boolean; one part: its grid), then the morphological CLOSING by "
             "a ball of the radius -- Grid to Mesh at +radius, Mesh to SDF Grid (same voxel / band), Grid to Mesh at "
             "-radius: concave creases are rounded by the rolling ball, convex parts kept (to the voxel's "
             "precision).  Blender 5.0.1's SDF Grid Fillet has no radius: not used.  voxel > 0, radius > 0 (a voxel "
             "union is gf.remesh(gf.assembly(parts), voxel)); every part a closed mesh body (no face, or an edge on "
             "fewer than two faces: refuse:blend(open); a curve / points / volume: TypeError); a band over 64 voxels "
             "is refused (refuse:blend(band)), so are more than 2e6 estimated narrow-band voxels, sum(part area) / "
             "voxel^2 * band (refuse:blend(voxels); a heuristic cost bound per call: 17 s at 1.94e6).  Probe: two "
             "spheres vs the analytic rolling-ball neck; canon1 (k-scaled program = k-scaled geometry).",
}
