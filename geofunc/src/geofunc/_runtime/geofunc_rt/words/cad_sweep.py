"""    helix(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0))      Path
    sweep(path, profile, *, caps=False, frame='min_twist', tilt=0, radius=None, corner='miter')              Mesh
    solid(profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, twist_angle=0)              Mesh
    polar(x, count, *, axis='Z', angle=2 * math.pi, center=(0, 0, 0))                     Group (Profile in, Profile out)

The full semantics are in SEMANTICS (the registry `versions['v1']` text) and the per-node inputs in NODE_INPUTS.  In
short:

Construction labels (spec 6.1): ALWAYS written (native-new v1 words write construction labels always, v0 words
unchanged; best effort -- a labelling failure is an `attr_fail` event and the geometry is unchanged; LABELS = False
forces them off for tests): gf_role (sweep side / start / end; twisted solid
top / bottom / side), gf_seg (profile piece tag on the faces it sweeps), smooth groups (geofunc_rt/edge_ops.py
label_groups), gf_crv / gf_cax (straight piece x straight path = known flat; circular profile piece x straight path
= circle-swept about the profile circle's axis; any piece x arc path or round corner = circle-swept about the arc /
bend axis, faces normal to it flat; caps flat; helix / free curves no fact; a polygon-source profile = straight sides,
hard points).  polar turns gf_cax / gf_cax2 with each copy of a single value or of every list item, only where the value
has them (Transform Geometry does not rotate vector attributes; a GN Switch on the attribute's Exists), in every
program (an unlabelled value passes unchanged).

Module level: stdlib + numpy (Blender's bundled Python); bpy / mathutils / procfunc / the pf layer modules lazily.
"""
from __future__ import annotations

import math
import numbers
import sys

import numpy as np

from .. import registry as _R
from .. import _names

VERSION = "gf_cad_sweep-2026-10-18b"
WELD = _R.WELD
G1_TOL = 2.0e-3                # rad: a junction whose tangents turn by more is a CORNER (edge_ops.G1_TOL)
ROUND_SEGMENTS = 64
TWIST_SEGMENTS_PER_TURN = 128  # solid(twist_angle=): rings per full turn of twist (probe:
#                                "twist faceting")
TWIST_EDGE_FACTOR = 0.5        # solid(twist_angle=): profile edges split to <= this x rho_max x the ring step angle:
#                                a twisted quad's diagonal leaves the helicoid by ~ edge x step / 4 (first order), the
#                                ring chord by rho x step^2 / 8; the split makes both ~ rho_max x step^2 / 8
FULL_TURN_TOL = 1e-9           # polar: |angle| within this of 2 pi is a full turn
ZUP_EPS = 1e-4                 # Blender calculate_normals_z_up / minimum twist: |t.x| + |t.y| below -> normal (1, 0, 0)
BISECT_EPS = 1e-6              # Blender direction_bisect: almost_equal_relative epsilon
SCREW_TOL_REL = 4e-6           # a piece is a rigid screw step when every step fits within this x its size (+ float32)
PLANAR_TOL_REL = 1e-6          # profile planarity (caps need a planar profile)
UTURN_TOL = 1e-3               # rad: a corner turning by more than pi - this is refused (miter stretch > 2,000)
LABELS = None                  # None: always; False: force off (tests: geometry identity)

_HELIX = {}                    # id(value) -> (value, params): gf.helix values (exact tangents of conical helices)
EVENTS = []                    # per-program events (also forwarded to the runtime recorder when it runs)


# ================================================================================================ small helpers
def reset():
    """per program: side tables and events.  HARD precondition of wiring IMPLEMENTATIONS: the
    runtime calls this from runtime.reset(); without it _HELIX (id -> the gf.helix value, kept alive) and EVENTS grow
    over every program an executor runs"""
    _HELIX.clear()
    EVENTS.clear()


def _event(word, kind, payload=None):
    EVENTS.append((word, kind, payload))
    rt = sys.modules.get(_names.mod("runtime"))
    if rt is not None:
        try:
            rt.STATE.recorder.event(word, kind, payload)
        except Exception:  # noqa: BLE001
            pass


def _labels_on():
    """construction labels on?  Always, unless a test forces LABELS = False (native-new v1
    words write construction labels always, not only in edge programs as the construct twins of v0 words do)"""
    if LABELS is not None:
        return bool(LABELS)
    return True


def _num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _vec(v, n=3, name="value"):
    try:
        t = tuple(v)
    except TypeError:
        raise TypeError(f"{name}: expected {n} numbers, got {type(v).__name__}") from None
    if len(t) == 2 and n == 3:
        t = t + (0.0,)
    if len(t) != n or not all(_num(c) for c in t):
        raise TypeError(f"{name}: expected {n} numbers, got {v!r}")
    return np.array([float(c) for c in t], dtype=np.float64)


def _unit(v, eps=1e-300):
    n = float(np.linalg.norm(v))
    return v / n if n > eps else v * 0.0


def _rot(axis, ang):
    """right-handed rotation matrix about a unit axis (Rodrigues; exact entries at quarter turns about X / Y / Z)"""
    a = _unit(np.asarray(axis, dtype=np.float64))
    c, s = math.cos(ang), math.sin(ang)
    k = round(ang / (math.pi / 2))
    if abs(ang - k * math.pi / 2) < 1e-12:
        c, s = (1.0, 0.0, -1.0, 0.0)[k % 4], (0.0, 1.0, 0.0, -1.0)[k % 4]
    x, y, z = a
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]], dtype=np.float64)


def _minrot(a, b):
    """the minimal rotation taking unit vector a to unit vector b (Blender calculate_next_normal's rotation)"""
    a, b = _unit(a), _unit(b)
    cr = np.cross(a, b)
    s = float(np.linalg.norm(cr))
    c = float(np.clip(a @ b, -1.0, 1.0))
    if s < 1e-15:
        if c > 0:
            return np.eye(3)
        p = _unit(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]))
        return _rot(p, math.pi)
    return _rot(cr / s, math.atan2(s, c))


def _euler(rotation):
    """XYZ Euler (R = Rz Ry Rx) with exact quarter turns (.quarter_turns)"""
    rot = _vec(rotation, 3, "rotation")
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    ks = _cad.quarter_turns(tuple(rot))
    if ks is not None:
        return np.array(_cad.quarter_turn_matrix(ks), dtype=np.float64)
    return _rot([0, 0, 1], rot[2]) @ _rot([0, 1, 0], rot[1]) @ _rot([1, 0, 0], rot[0])


def matrix_to_euler(R):
    """XYZ Euler angles (R = Rz Ry Rx) of a rotation matrix: the ' helper for `rotation=` (emitters write the profile placement of an as-drawn section, as_drawn())"""
    R = np.asarray(R, dtype=np.float64)
    sy = -R[2, 0]
    if abs(sy) < 1.0 - 1e-12:
        y = math.asin(max(-1.0, min(1.0, sy)))
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:                                   # gimbal lock: x = 0
        y = math.copysign(math.pi / 2, sy)
        x = 0.0
        z = math.atan2(-R[0, 1], R[1, 1])
    return (x, y, z)


# ================================================================================================ procfunc / bpy
def _pf():
    from .. import _core as pf
    return pf


def _node(node_type, inputs, attrs=None):
    from .._core.nodes import types as nt
    return nt.ProcNode.from_nodetype(node_type=node_type, inputs=inputs, attrs=attrs or {})


def _dt(name):
    from .._core.nodes.util.bpy_node_info import NodeDataType
    return NodeDataType(name)


def _mesh_arrays(value):
    """realise a GN value -> (V (n, 3), E (m, 2), faces [list], point INT attrs {name: (n,)}) and drop the object"""
    from .. import edge_ops as E
    from .. import rt_base
    ob = rt_base.item(_pf().nodes.execute.execute.to_mesh_object(value))
    me = ob.data
    n, m = len(me.vertices), len(me.edges)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    Ed = np.empty(m * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", Ed)
    faces = [tuple(p.vertices) for p in me.polygons]
    attrs = {}
    for a in me.attributes:
        if a.domain == "POINT" and a.data_type in ("INT", "INT8") and not a.name.startswith("."):
            arr = np.empty(n, dtype=np.int64)
            a.data.foreach_get("value", arr)
            attrs[a.name] = arr
    E._drop_obj(ob)
    return V.reshape(n, 3), Ed.reshape(m, 2), faces, attrs


def _curve_from_loops(loops):
    """a GN curve value whose splines are the given point loops [(pts (n, 3), cyclic)] in order (a bpy mesh island
    with the loops as edge chains -> Mesh to Curve)"""
    import bpy
    from .. import edge_ops as E
    verts, edges = [], []
    for pts, cyc in loops:
        o = len(verts)
        k = len(pts)
        verts += [tuple(float(c) for c in p) for p in pts]
        edges += [(o + i, o + i + 1) for i in range(k - 1)]
        if cyc and k > 2:
            edges.append((o + k - 1, o))
    me = bpy.data.meshes.new(E._nm("cm"))
    me.from_pydata(verts, edges, [])
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    g = E.handback(ob)
    return _pf().nodes.geo.mesh_to_curve(g)


# ================================================================================================ pieces
def _is_point(p):
    return isinstance(p, (tuple, list)) and len(p) in (2, 3) and all(_num(c) for c in p)


def _is_point_list(x):
    if isinstance(x, np.ndarray):
        return x.ndim == 2 and x.shape[1] in (2, 3) and len(x) >= 2
    return isinstance(x, (list, tuple)) and len(x) >= 2 and all(_is_point(p) for p in x)


def _flat(x):
    from ..edge_ops import layer as _layer
    _mc = _layer("mc")
    out = []
    for s in (x if isinstance(x, (list, tuple)) else [x]):
        if isinstance(s, (list, tuple)):
            out += _flat(s)
        elif s is None:
            continue
        elif isinstance(s, _mc.Spec):
            raise TypeError(f"a MeshCoder {s.kind} curve is not a v1 sweep / polar input (sweep@v0 realises it); "
                            "write the curve with GN words (circle / arc / line / rect / polygon / helix / place)")
        else:
            out.append(s)
    return out


def _pieces(x, word):
    """GN curve pieces -> [{pts (n, 3), cyclic, tag, piece}] in input order (one realisation)"""
    geo = _pf().nodes.geo
    vals = _flat(x)
    if not vals:
        raise ValueError(f"gf.{word}: empty curve")
    tagged = [geo.store_named_attribute(v, name="_gfw_pi", value=i + 1, domain="CURVE", data_type=_dt("INT"))
              for i, v in enumerate(vals)]
    j = tagged[0] if len(tagged) == 1 else geo.join_geometry(tagged)
    V, Ed, _, at = _mesh_arrays(geo.curve_to_mesh(j))
    pi = at.get("_gfw_pi")
    seg = at.get("gf_seg")
    if pi is None:
        raise ValueError(f"gf.{word}: the curve realised to no points")
    # splines = connected components of the edge graph, each in vertex (= point) order
    nV = len(V)
    nbr = [[] for _ in range(nV)]
    for a, b in Ed.tolist():
        nbr[a].append(b)
        nbr[b].append(a)
    seen = np.zeros(nV, dtype=bool)
    out = []
    for v0 in range(nV):
        if seen[v0]:
            continue
        comp = []
        stack = [v0]
        seen[v0] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in nbr[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        comp.sort()
        ne = sum(len(nbr[u]) for u in comp) // 2
        k = len(comp)
        cyc = k > 2 and ne == k
        if k >= 2 and comp != list(range(comp[0], comp[0] + k)):
            raise ValueError(f"gf.{word}: a curve whose points are not contiguous (internal)")
        out.append(dict(pts=V[comp].copy(), cyclic=bool(cyc), piece=int(pi[comp[0]]) - 1,
                        tag=int(seg[comp[0]]) if seg is not None else 0, src=vals[int(pi[comp[0]]) - 1]))
    out.sort(key=lambda d: (d["piece"],))
    for d in out:
        if len(d["pts"]) < 2:
            raise ValueError(f"gf.{word}: a curve piece with fewer than 2 points")
    return out


# ------------------------------------------------------------------------------------------------ source kinds
# what a GN curve piece IS comes from the node that made it -- read through the nodes
# that keep its shape class (placements, attribute writes) -- never from its points alone: three points always lie on
# a circle, and a regular polygon's points are a rigid screw sequence like a circle's
SRC_ARC = "arc"            # Curve Arc (Connect Center literal False) / Curve Circle, placed by similarities only
SRC_SPIRAL = "spiral"      # Curve Spiral (gf.helix), placed by similarities only
SRC_SMOOTH = "smooth"      # other smooth primitives (Bezier segment, quadratic Bezier) or an arc / spiral scaled
SRC_LINE = "line"          # Curve Line
SRC_POLY = "poly"          # Quadrilateral / Star: straight sides, every point a corner
_SRC_NODES = {"GeometryNodeCurveArc": SRC_ARC, "GeometryNodeCurvePrimitiveCircle": SRC_ARC,
              "GeometryNodeCurveSpiral": SRC_SPIRAL,
              "GeometryNodeCurvePrimitiveBezierSegment": SRC_SMOOTH, "GeometryNodeCurveQuadraticBezier": SRC_SMOOTH,
              "GeometryNodeCurvePrimitiveLine": SRC_LINE,
              "GeometryNodeCurvePrimitiveQuadrilateral": SRC_POLY, "GeometryNodeCurveStar": SRC_POLY}
_SRC_PASS = ("GeometryNodeStoreNamedAttribute", "GeometryNodeSetCurveTilt", "GeometryNodeSetCurveNormal",
             "GeometryNodeSetCurveRadius", "GeometryNodeSetSplineResolution")
SHARP_TURN = 2.0 * math.pi / 8   # rad: a point of a piece of UNKNOWN source turning by more is sharp (the prism rule of
#                                  edge_ops.SMOOTH_MIN_SIDES = 8 sides per turn): refused inside a path piece, a hard
#                                  (not soft) profile point
_LABEL_SWITCH = "gf_cad_sweep_label_switch"   # metadata mark of polar@v1's label switch (the walker passes it)


def _similarity_ok(node):
    """a Transform Geometry node whose linear part is a similarity (rotation x uniform scale, literal values)"""
    from .._core import compute_graph as cg
    if (node.attrs or {}).get("mode", "COMPONENTS") != "MATRIX":
        s = node.kwargs.get("Scale", (1.0, 1.0, 1.0))
        try:
            s = [float(c) for c in s]
        except Exception:  # noqa: BLE001
            return False
        return len(s) == 3 and abs(s[0]) > 0 and all(abs(abs(c) - abs(s[0])) <= 1e-12 * abs(s[0]) for c in s)
    m = node.kwargs.get("Transform")
    if not isinstance(m, cg.ProceduralNode) or m.node_type != "FunctionNodeCombineMatrix":
        return False
    M = np.full((3, 3), np.nan)
    for key, v in m.kwargs.items():
        k = str(key).lower().replace(" ", "_")
        if k.startswith("column_") and "_row_" in k:
            j, i = int(k[7]) - 1, int(k.split("_row_")[1][0]) - 1
            if i < 3 and j < 3:
                if isinstance(v, cg.Node) or not _num(v):
                    return False
                M[i, j] = float(v)
    if np.isnan(M).any():                    # an entry left at the node default / not readable: not known similar
        return False
    G = M.T @ M
    s2 = float(G[0, 0])
    return s2 > 0 and bool(np.all(np.abs(G - s2 * np.eye(3)) <= 1e-12 * s2))


def _source_kind(value):
    """SRC_* of the GN curve value a piece came from, or None (unknown: a mesh-to-curve, a resample, a join, ...)"""
    from .._core import compute_graph as cg
    n = value.item() if hasattr(value, "item") else value
    similar = True
    for _ in range(256):
        if isinstance(n, cg.GetAttributeNode):
            n = n.args[0]
            continue
        if not isinstance(n, cg.ProceduralNode):
            return None
        t = n.node_type
        if t == "GeometryNodeTransform":
            similar = similar and _similarity_ok(n)
            n = n.kwargs.get("Geometry")
            continue
        if t in _SRC_PASS:
            n = n.kwargs.get("Geometry", n.kwargs.get("Curve"))
            continue
        if t == "GeometryNodeSwitch" and (n.metadata or {}).get(_LABEL_SWITCH):
            n = n.kwargs.get("False")
            continue
        k = _SRC_NODES.get(t)
        if k == SRC_ARC and t == "GeometryNodeCurveArc" and n.kwargs.get("Connect Center", False) is not False:
            return None
        if k in (SRC_ARC, SRC_SPIRAL) and not similar:
            return SRC_SMOOTH
        return k
    return None


def _turns(P, cyclic):
    """the turn angle at every point (0 at an open piece's ends)"""
    n = len(P)
    out = np.zeros(n)
    for i in range(n):
        if not cyclic and (i == 0 or i == n - 1):
            continue
        a, m, b = P[(i - 1) % n], P[i], P[(i + 1) % n]
        out[i] = math.acos(max(-1.0, min(1.0, float(_unit(m - a) @ _unit(b - m)))))
    return out


def _screw(pts, cyclic, three_point=False):
    """exact unit tangents of a piece whose consecutive points are related by ONE rigid motion (a line, a circle or
    circular arc, a cylindrical helix), else None.  Returns (kind, tangents, meta).  Only for pieces whose SOURCE is
    such a curve (_source_kind; a line is a line whatever its source); three_point=True (the source is a Curve Arc /
    Circle) also takes a 3-point open piece as the arc through its points."""
    P = np.asarray(pts, dtype=np.float64)
    n = len(P)
    size = float(np.linalg.norm(P.max(0) - P.min(0)))
    tol = SCREW_TOL_REL * max(size, 1e-12) + 2e-7 * float(np.abs(P).max(initial=0.0)) + 1e-12
    if n == 2 and not cyclic:
        t = _unit(P[1] - P[0])
        return "line", np.repeat(t[None], 2, axis=0), {"dir": t}
    c0 = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c0, full_matrices=False)
    u = vt[0]
    off = (P - c0) - np.outer((P - c0) @ u, u)
    if float(np.linalg.norm(off, axis=1).max()) <= tol and not cyclic:
        t = _unit(P[-1] - P[0])
        return "line", np.repeat(t[None], n, axis=0), {"dir": t}
    if n == 3 and not cyclic:            # three points: the circle through them (Kabsch needs three pairs)
        if not three_point:
            return None
        a, b = P[1] - P[0], P[2] - P[0]
        nn = np.cross(a, b)
        if float(np.linalg.norm(nn)) <= tol * max(float(np.linalg.norm(a)), 1e-300):
            return None
        ax = _unit(nn)
        c = P[0] + (np.cross(nn, a) * (b @ b) + np.cross(b, nn) * (a @ a)) / (2.0 * (nn @ nn))
        T = np.cross(ax, P - c)
        if abs(float(np.linalg.norm(P[0] - c)) - float(np.linalg.norm(P[1] - c))) > tol:
            return None
        return "circle", T / np.linalg.norm(T, axis=1, keepdims=True), {"axis": ax, "center": c, "rise": 0.0}
    A = P[:-1]
    B = P[1:]
    if cyclic:
        A = np.vstack([A, P[-1:]])
        B = np.vstack([B, P[:1]])
    if len(A) < 3:
        return None
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cb - R @ ca
    if float(np.linalg.norm(A @ R.T + t - B, axis=1).max()) > tol:
        return None
    phi = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if phi < 1e-9:
        return None                       # equal translations but not collinear: impossible for a rigid step
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(w) < 1e-12:         # phi ~ pi: axis from (R + I)
        M = R + np.eye(3)
        w = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
    ax = _unit(w)
    h = float(t @ ax)
    c = np.linalg.lstsq(np.eye(3) - R, t - h * ax, rcond=None)[0]
    vel = phi * np.cross(ax, P - c) + h * ax
    T = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    kind = "circle" if abs(h) <= tol else "helix"
    return kind, T, {"axis": ax, "center": c, "step": phi, "rise": h}


def _helix_tangents(src, n):
    """exact tangents of a gf.helix value's n points (side table), else None"""
    e = _HELIX.get(id(src))
    if e is None or e[0] is not src:
        return None
    p = e[1]
    if p["n"] + 1 != n:
        return None
    k = np.arange(n, dtype=np.float64)
    s = 1.0 if p["ccw"] else -1.0
    th = s * p["dth"] * k
    rk = p["r"] + p["dr"] * k
    d = np.stack([p["dr"] * np.cos(th) - rk * s * p["dth"] * np.sin(th),
                  p["dr"] * np.sin(th) + rk * s * p["dth"] * np.cos(th),
                  np.full(n, p["dz"])], axis=1) @ p["R"].T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _blender_tangents(P, cyclic):
    """Blender's poly tangents (bke curves poly::calculate_tangents / direction_bisect), in float64"""
    n = len(P)
    T = np.zeros((n, 3))
    if n == 1:
        T[0] = (0.0, 0.0, 1.0)
        return T

    def eq(a, b):
        return bool(np.all(np.abs(a - b) <= BISECT_EPS * np.maximum(np.abs(a), np.abs(b))))

    def bis(a, m, b):
        pe, ne = eq(a, m), eq(m, b)
        if pe and ne:
            return np.zeros(3)
        if pe:
            return _unit(b - m)
        if ne:
            return _unit(m - a)
        r = _unit(_unit(m - a) + _unit(b - m))
        return r if np.linalg.norm(r) > 0 else np.array([0.0, 0.0, 1.0])
    for i in range(1, n - 1):
        T[i] = bis(P[i - 1], P[i], P[i + 1])
    if cyclic:
        T[0] = bis(P[-1], P[0], P[1])
        T[-1] = bis(P[-2], P[-1], P[0])
    else:
        T[0] = _unit(P[1] - P[0])
        T[-1] = _unit(P[-1] - P[-2])
    return T


def _piece_info(pc):
    """tangents + kind of one piece (exact where its source says so: _source_kind).  kind: 'line' (any source, the
    points collinear), 'circle' / 'helix' (an arc / circle / spiral source whose points are a rigid screw sequence, or a
    gf.helix value: exact tangents), 'poly' (a polygon source: straight sides, every point a corner), 'free' (Blender's
    poly tangents; smooth = the source is a smooth curve)"""
    P = pc["pts"]
    src = pc.get("src")
    sk = _source_kind(src) if src is not None else None
    pc["src_kind"] = sk
    s = _screw(P, pc["cyclic"], three_point=sk == SRC_ARC)
    if s is not None and (s[0] == "line" or sk in (SRC_ARC, SRC_SPIRAL)):
        return dict(kind=s[0], T=s[1], meta=s[2], smooth=True)
    T = _helix_tangents(src, len(P))
    if T is not None:
        return dict(kind="helix", T=T, meta={}, smooth=True)
    if sk == SRC_POLY:
        return dict(kind="poly", T=None, meta={}, smooth=False)
    return dict(kind="free", T=_blender_tangents(P, pc["cyclic"]), meta={},
                smooth=sk in (SRC_ARC, SRC_SPIRAL, SRC_SMOOTH))


# ================================================================================================ paths
class _Path:
    """the chained path: points P (m, 3), cyclic, per point the incoming / outgoing exact tangents, the piece kind
    of the segment that follows each point, and the corner flags"""

    def __init__(self, P, cyclic, t_in, t_out, seg_kind, seg_meta, straight_in, straight_out):
        self.P, self.cyclic = P, cyclic
        self.t_in, self.t_out = t_in, t_out
        self.seg_kind, self.seg_meta = seg_kind, seg_meta
        self.straight_in, self.straight_out = straight_in, straight_out
        turn = np.array([math.acos(max(-1.0, min(1.0, float(a @ b)))) for a, b in zip(t_in, t_out)])
        self.turn = turn
        self.corner = turn > G1_TOL
        if not cyclic and len(P):
            self.corner[0] = self.corner[-1] = False


def _chain_pieces(pcs, word):
    """order + orient pieces end to end (welded within WELD); the first piece fixes the direction"""
    if len(pcs) == 1:
        return [(pcs[0], False)], bool(pcs[0]["cyclic"])
    for pc in pcs:
        if pc["cyclic"]:
            raise ValueError(f"gf.{word}: a closed curve piece cannot be chained with other pieces")
    ends = [(pc["pts"][0], pc["pts"][-1]) for pc in pcs]

    def near(a, b):
        return float(np.linalg.norm(a - b)) <= WELD
    deg = []
    for i, (a, b) in enumerate(ends):
        da = sum(1 for j, (c, d) in enumerate(ends) if j != i and (near(a, c) or near(a, d)))
        db = sum(1 for j, (c, d) in enumerate(ends) if j != i and (near(b, c) or near(b, d)))
        if da > 1 or db > 1:
            raise ValueError(f"gf.{word}: the path pieces branch (a point joins more than two pieces)")
        deg.append((da, db))
    free = sum(1 for da, db in deg for x in (da, db) if x == 0)
    if free not in (0, 2):
        raise ValueError(f"gf.{word}: the path pieces do not form one chain")
    cyclic = free == 0
    first_rev = (not cyclic) and deg[0][0] == 1 and deg[0][1] == 0
    order = [(0, first_rev)]
    used = {0}
    cur = ends[0][0] if first_rev else ends[0][1]
    while len(used) < len(pcs):
        nxt = None
        for j, (c, d) in enumerate(ends):
            if j in used:
                continue
            if near(cur, c):
                nxt = (j, False)
                break
            if near(cur, d):
                nxt = (j, True)
                break
        if nxt is None:
            if not cyclic and deg[order[0][0]][0 if not order[0][1] else 1] == 1:
                raise ValueError(f"gf.{word}: the first path piece is not at an end of the chain")
            raise ValueError(f"gf.{word}: the path pieces do not form one chain")
        used.add(nxt[0])
        order.append(nxt)
        cur = ends[nxt[0]][0] if nxt[1] else ends[nxt[0]][1]
    if cyclic and not near(cur, ends[0][1] if first_rev else ends[0][0]):
        raise ValueError(f"gf.{word}: the path pieces do not close")
    if not cyclic and deg[0][1 if first_rev else 0] != 0:
        raise ValueError(f"gf.{word}: the first path piece is not at an end of the chain")
    return [(pcs[i], rev) for i, rev in order], cyclic


def _build_path(path, word):
    """path value -> _Path"""
    if _is_point_list(path):
        Q = np.array([_vec(p, 3, "path point") for p in path], dtype=np.float64)
        cyc = len(Q) >= 4 and float(np.linalg.norm(Q[0] - Q[-1])) <= WELD
        if cyc:
            Q = Q[:-1]
        if len(Q) < 2:
            raise ValueError(f"gf.{word}: a point path needs two points")
        d = np.diff(np.vstack([Q, Q[:1]]) if cyc else Q, axis=0)
        if float(np.linalg.norm(d, axis=1).min()) <= WELD:
            raise ValueError(f"gf.{word}: consecutive path points closer than {WELD}")
        segs = [dict(pts=np.vstack([Q[i], Q[(i + 1) % len(Q)]]), cyclic=False, tag=0, piece=i, src=None)
                for i in range(len(d))]
        chain = [(s, False) for s in segs]
        cyclic = cyc
    else:
        pcs = []
        infos = {}
        for pc in _pieces(path, word):
            info = _piece_info(pc)
            if info["kind"] == "poly":
                # a polygon source (Quadrilateral / Star): its sides as 2-point line pieces, every point a corner --
                # what the same corners give as a point list
                Q = pc["pts"]
                m = len(Q)
                ne = m if pc["cyclic"] else m - 1
                if float(min(np.linalg.norm(Q[(i + 1) % m] - Q[i]) for i in range(ne))) <= WELD:
                    raise ValueError(f"gf.{word}: a polygon path piece with points closer than {WELD}")
                for i in range(ne):
                    seg = dict(pts=np.vstack([Q[i], Q[(i + 1) % m]]), cyclic=False, tag=pc["tag"],
                               piece=pc["piece"], src=None)
                    pcs.append(seg)
                    infos[id(seg)] = _piece_info(seg)
                continue
            if info["kind"] == "free" and not info["smooth"]:
                tr = _turns(pc["pts"], pc["cyclic"])
                if len(tr) and float(tr.max()) > SHARP_TURN + 1e-9:
                    i = int(tr.argmax())
                    raise ValueError(
                        f"gf.{word}: a sharp point (turn {math.degrees(float(tr[i])):.1f} deg > "
                        f"{math.degrees(SHARP_TURN):.0f}) inside one path piece of unknown source (point {i}): write "
                        "the corners as a point list or as line pieces (corner=), or the curve with a smooth word")
            pcs.append(pc)
            infos[id(pc)] = info
        chain, cyclic = _chain_pieces(pcs, word)
    Ps, tin, tout, sk, sm, sti, sto = [], [], [], [], [], [], []
    for k, (pc, rev) in enumerate(chain):
        info = _piece_info(pc) if _is_point_list(path) else infos[id(pc)]
        P, T = pc["pts"], info["T"]
        if rev:
            P, T = P[::-1], -T[::-1]
        if pc["cyclic"]:                  # a single closed piece: every point once
            for i in range(len(P)):
                Ps.append(P[i])
                tin.append(T[i])
                tout.append(T[i])
                sk.append(info["kind"])
                sm.append(info["meta"])
                st = info["kind"] == "line"
                sti.append(st)
                sto.append(st)
            continue
        straight = info["kind"] == "line"
        for i in range(len(P)):
            if i == 0 and k > 0:          # the junction with the previous piece: its outgoing side
                tout[-1] = T[0]
                sk[-1] = info["kind"]
                sm[-1] = info["meta"]
                sto[-1] = straight
                continue
            Ps.append(P[i])
            tin.append(T[i])
            tout.append(T[i])
            sk.append(info["kind"] if i < len(P) - 1 else None)
            sm.append(info["meta"])
            sti.append(straight)
            sto.append(straight)
    if cyclic and len(chain) > 1:         # the closing junction: last point == first point
        tin[0] = tin[-1]
        sti[0] = sti[-1]
        Ps.pop()
        tin.pop()
        tout.pop()
        sk.pop()
        sm.pop()
        sti.pop()
        sto.pop()
    P = np.array(Ps, dtype=np.float64)
    if not cyclic:
        sk[-1] = None
    return _Path(P, cyclic, np.array(tin), np.array(tout), sk, sm, np.array(sti), np.array(sto))


# ================================================================================================ frames
def _zup_normal(t):
    if abs(t[0]) + abs(t[1]) < ZUP_EPS:
        return np.array([1.0, 0.0, 0.0])
    return _unit(np.array([t[1], -t[0], 0.0]))


def _angle_signed_on_axis(v1, v2, axis):
    """Blender angle_signed_on_axis_v3v3_v3: angle from v1 to v2 projected on the plane normal to axis, [0, 2 pi)"""
    a = _unit(v1 - (v1 @ axis) * axis)
    b = _unit(v2 - (v2 @ axis) * axis)
    ang = math.acos(max(-1.0, min(1.0, float(a @ b))))
    if float(np.cross(b, a) @ axis) < 0.0:           # Blender crosses (v2, v1): the angle from v2 back to v1
        ang = 2.0 * math.pi - ang
    return ang


def _normals(T, cyclic, frame):
    """per tangent sample: Blender's Set Curve Normal on these (exact) tangents"""
    n = len(T)
    N = np.zeros((n, 3))
    if isinstance(frame, str):
        f = frame.lower()
        if f == "z_up":
            for i in range(n):
                N[i] = _zup_normal(T[i])
            return N
        if f != "min_twist":
            raise ValueError(f"frame={frame!r}: 'min_twist', 'z_up' or a direction (x, y, z) (the FREE mode)")
        N[0] = _zup_normal(T[0])
        for i in range(1, n):
            N[i] = _minrot(T[i - 1], T[i]) @ N[i - 1] if float(np.linalg.norm(np.cross(T[i - 1], T[i]))) > 0 \
                else N[i - 1]
        if cyclic and n > 1:
            last = _minrot(T[-1], T[0]) @ N[-1]
            corr = _angle_signed_on_axis(N[0], last, T[0])
            if corr > math.pi:
                corr -= 2.0 * math.pi
            step = corr / n
            for i in range(n):
                N[i] = _rot(T[i], step * i) @ N[i]
        return N
    d = _vec(frame, 3, "frame")
    d = _unit(d)
    for i in range(n):
        v = d - (d @ T[i]) * T[i]
        if np.linalg.norm(v) < 1e-6:
            raise ValueError(f"frame={tuple(frame)!r}: parallel to the path tangent at a path point (FREE normal "
                             "undefined)")
        N[i] = _unit(v)
    return N


def _param_t(P, cyclic):
    """Blender's Spline Parameter Factor at the points (length fraction)"""
    d = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if cyclic else P, axis=0), axis=1)
    L = np.concatenate([[0.0], np.cumsum(d)])
    tot = L[-1] if L[-1] > 0 else 1.0
    return L[:len(P)] / tot


def _per_point(v, P, cyclic, name, word, default):
    n = len(P)
    if v is None:
        return np.full(n, float(default))
    if _num(v):
        return np.full(n, float(v))
    if callable(v):
        t = _param_t(P, cyclic)
        try:
            out = np.asarray(v(t), dtype=np.float64)
        except Exception as e:  # noqa: BLE001
            raise TypeError(f"gf.{word}({name}=fn): fn(t) must accept a numpy array t (the spline parameter "
                            f"factor): {type(e).__name__}: {e}") from None
        return np.broadcast_to(out, (n,)).astype(np.float64).copy()
    try:
        arr = np.array([float(c) for c in v], dtype=np.float64)
    except Exception:  # noqa: BLE001
        raise TypeError(f"gf.{word}({name}=): a number, a per-point list or fn(t)") from None
    if len(arr) != n:
        raise ValueError(f"gf.{word}({name}=): {len(arr)} values for {n} path points")
    return arr


# ================================================================================================ profiles
class _Loop:
    def __init__(self, pts, cyclic, edge_piece, edge_tag, soft, kinds):
        self.pts, self.cyclic = pts, cyclic
        self.edge_piece, self.edge_tag = edge_piece, edge_tag
        self.soft = soft                      # per point: its swept (longitudinal) edges are soft
        self.kinds = kinds                    # per edge: 'line' / 'circle' (+ axis, centre) / 'free'

    def subdivide(self, lmax):
        """split every edge longer than lmax into equal parts (inserted points: soft, the edge's piece / tag / kind)"""
        n = len(self.pts)
        ne = n if self.cyclic else n - 1
        pts, soft, epc, etg, knd = [], [], [], [], []
        for j in range(ne):
            a, b = self.pts[j], self.pts[(j + 1) % n]
            k = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / lmax - 1e-9)))
            for i in range(k):
                pts.append(a + (b - a) * (i / k))
                soft.append(bool(self.soft[j]) if i == 0 else True)
                epc.append(self.edge_piece[j])
                etg.append(self.edge_tag[j])
                knd.append(self.kinds[j])
        if not self.cyclic:
            pts.append(self.pts[-1])
            soft.append(bool(self.soft[-1]))
        self.pts = np.array(pts, dtype=np.float64)
        self.soft = np.array(soft, dtype=bool)
        self.edge_piece, self.edge_tag, self.kinds = epc, etg, knd

    def split_at(self, dirs):
        """insert a point wherever an edge crosses one of the planes q . u = 0 (u in dirs, profile local): a round
        corner's revolved outer part meets its trimmed inner part along such a line (inserted points are not soft:
        the meeting line is a crease there)"""
        if not dirs:
            return
        n = len(self.pts)
        ne = n if self.cyclic else n - 1
        pts, soft, epc, etg, knd = [], [], [], [], []
        for j in range(ne):
            a, b = self.pts[j], self.pts[(j + 1) % n]
            ts = []
            for u in dirs:
                sa, sb = float(a @ u), float(b @ u)
                if sa * sb < 0:
                    t = sa / (sa - sb)
                    if 1e-9 < t < 1 - 1e-9:
                        ts.append(t)
            pts.append(a)
            soft.append(bool(self.soft[j]))
            epc.append(self.edge_piece[j])
            etg.append(self.edge_tag[j])
            knd.append(self.kinds[j])
            for t in sorted(set(ts)):
                pts.append(a + (b - a) * t)
                soft.append(False)
                epc.append(self.edge_piece[j])
                etg.append(self.edge_tag[j])
                knd.append(self.kinds[j])
        if not self.cyclic:
            pts.append(self.pts[-1])
            soft.append(bool(self.soft[-1]))
        self.pts = np.array(pts, dtype=np.float64)
        self.soft = np.array(soft, dtype=bool)
        self.edge_piece, self.edge_tag, self.kinds = epc, etg, knd

    def reverse(self):
        n = len(self.pts)
        self.pts = self.pts[::-1].copy()
        self.soft = self.soft[::-1].copy()
        if self.cyclic:
            # edge j joined points (j, j+1); after reversal point i' = n-1-i, edge j' joins (j', j'+1) = old edge
            # (n-2-j') for j' < n-1 and the closing edge stays the closing edge
            idx = [n - 2 - j for j in range(n - 1)] + [n - 1]
        else:
            idx = [n - 2 - j for j in range(n - 1)]
        self.edge_piece = [self.edge_piece[i] for i in idx]
        self.edge_tag = [self.edge_tag[i] for i in idx]
        self.kinds = [self.kinds[i] for i in idx]


def _profile_loops(profile, word):
    """profile pieces -> welded loops / open chains (_Loop list)"""
    pcs = _pieces(profile, word)
    infos = []
    softs = []                     # per piece: per point, its swept edge is soft (interior / cyclic points)
    for pc in pcs:
        info = _piece_info(pc)
        n = len(pc["pts"])
        kd = info["kind"]
        if kd == "circle":
            infos.append(("circle", info["meta"]))
        elif kd == "line":
            infos.append(("line", info["meta"]))
        elif kd == "poly":                     # a polygon source: straight sides (known flat), every point hard
            infos.append(("line", {}))
        else:                                  # helix / free: no construction fact
            infos.append(("free", {}))
        if kd in ("line", "poly") or n <= 2:
            softs.append(np.zeros(n, dtype=bool))
        elif kd in ("circle", "helix") or info["smooth"]:
            softs.append(np.ones(n, dtype=bool))
        else:                                  # unknown source: soft unless sharp (the prism rule)
            softs.append(_turns(pc["pts"], pc["cyclic"]) <= SHARP_TURN + 1e-9)
    loops = []
    rest = []
    for k, pc in enumerate(pcs):
        if pc["cyclic"]:
            n = len(pc["pts"])
            loops.append(_Loop(pc["pts"].copy(), True, [k] * n, [pc["tag"]] * n, softs[k].copy(), [infos[k]] * n))
        else:
            rest.append(k)
    # chain the open pieces into loops / open chains
    used = set()
    for k0 in rest:
        if k0 in used:
            continue
        used.add(k0)
        chain = [(k0, False)]
        # grow forward from the end, then backward from the start

        def grow(chain, forward):
            while True:
                k, rev = chain[-1] if forward else chain[0]
                P = pcs[k]["pts"]
                endp = (P[0] if rev else P[-1]) if forward else (P[-1] if rev else P[0])
                hit = None
                for j in rest:
                    if j in used:
                        continue
                    Q = pcs[j]["pts"]
                    if np.linalg.norm(Q[0] - endp) <= WELD:
                        hit = (j, not forward)
                        break
                    if np.linalg.norm(Q[-1] - endp) <= WELD:
                        hit = (j, forward)
                        break
                if hit is None:
                    return
                used.add(hit[0])
                if forward:
                    chain.append(hit)
                else:
                    chain.insert(0, hit)
        grow(chain, True)
        grow(chain, False)
        pts, epc, etg, knd, soft = [], [], [], [], []
        for idx, (k, rev) in enumerate(chain):
            P = pcs[k]["pts"][::-1] if rev else pcs[k]["pts"]
            sp = softs[k][::-1] if rev else softs[k]
            for i in range(len(P)):
                if i == 0 and idx > 0:
                    continue
                pts.append(P[i])
                soft.append(bool(sp[i]) and 0 < i < len(P) - 1)
            for i in range(len(P) - 1):
                epc.append(k)
                etg.append(pcs[k]["tag"])
                knd.append(infos[k])
        pts = np.array(pts, dtype=np.float64)
        soft = np.array(soft, dtype=bool)
        closed = len(pts) > 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= WELD
        if closed:
            pts = pts[:-1]
            soft = soft[:-1]
        lp = _Loop(pts, closed, epc, etg, soft, knd)
        # G1 junctions inside the chain (and at the closing point) are soft too (spec 6.1.1 (iii))
        n = len(pts)
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                continue
            a = pts[i - 1] if i > 0 else pts[-1]
            b = pts[(i + 1) % n]
            u0, u1 = _unit(pts[i] - a), _unit(b - pts[i])
            ei, eo = (i - 1) % len(epc), i % len(epc)
            if epc[ei] == epc[eo]:
                continue
            curved = knd[ei][0] != "line" or knd[eo][0] != "line"
            if curved and math.acos(max(-1.0, min(1.0, float(u0 @ u1)))) <= 0.5 * _max_step(pts, n, i) + G1_TOL:
                lp.soft[i] = True
        loops.append(lp)
    return loops


def _max_step(pts, n, i):
    """the larger turn of the two edges next to point i's neighbours (half an arc step test of edge_ops)"""
    def turn(j):
        a, m, b = pts[(j - 1) % n], pts[j % n], pts[(j + 1) % n]
        return math.acos(max(-1.0, min(1.0, float(_unit(m - a) @ _unit(b - m)))))
    return max(turn(i - 1), turn(i + 1))


def _plane(loops):
    """best-fit plane of the profile points -> (origin, unit normal, planarity residual)"""
    X = np.vstack([lp.pts for lp in loops])
    c = X.mean(0)
    _, sv, vt = np.linalg.svd(X - c, full_matrices=False)
    nrm = vt[2] if len(sv) >= 3 else np.array([0.0, 0.0, 1.0])
    res = float(np.abs((X - c) @ nrm).max()) if len(X) else 0.0
    if float(sv[1] if len(sv) > 1 else 0.0) < 1e-12:
        raise ValueError("the profile is degenerate (collinear points)")
    return c, _unit(nrm), res


def _orient_loops(loops, nref):
    """even-odd nesting in the profile plane; outer loops counter-clockwise about nref, holes clockwise"""
    closed = [lp for lp in loops if lp.cyclic]
    if not closed:
        return
    e1 = _unit(np.cross(nref, [1.0, 0.0, 0.0] if abs(nref[0]) < 0.9 else [0.0, 1.0, 0.0]))
    e2 = np.cross(nref, e1)

    def p2(P):
        return np.stack([P @ e1, P @ e2], axis=1)

    def inside(q, Q):
        x, y = q
        c = False
        n = len(Q)
        for i in range(n):
            x0, y0 = Q[i]
            x1, y1 = Q[(i + 1) % n]
            if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-300) + x0:
                c = not c
        return c
    flat = [p2(lp.pts) for lp in closed]
    for i, lp in enumerate(closed):
        depth = sum(1 for j in range(len(closed)) if j != i and inside(flat[i][0], flat[j]))
        Q = flat[i]
        area = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
        want = 1.0 if depth % 2 == 0 else -1.0
        if area * want < 0:
            lp.reverse()


def _cap_faces(loops, c, nrm, word):
    """the profile's Fill Curve (N-gons) as faces over (loop, point) pairs, in the profile plane"""
    geo = _pf().nodes.geo
    e1 = _unit(np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0]))
    e2 = np.cross(nrm, e1)
    if abs(nrm[2]) > 1.0 - 1e-12:                     # a z = 0 profile keeps its own x / y axes
        e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, math.copysign(1.0, nrm[2]), 0.0])
    flat = []
    for lp in loops:
        q = lp.pts - c
        flat.append((np.stack([q @ e1, q @ e2, np.zeros(len(q))], axis=1), True))
    cur = _curve_from_loops(flat)
    V, _, F, _ = _mesh_arrays(geo.fill_curve(curve=cur, mode="N-gons"))
    allp = np.vstack([f[0] for f in flat])
    owner = np.concatenate([np.full(len(f[0]), i) for i, f in enumerate(flat)])
    local = np.concatenate([np.arange(len(f[0])) for f in flat])
    size = float(np.linalg.norm(allp.max(0) - allp.min(0))) or 1.0
    m = np.empty(len(V), dtype=np.int64)
    for i, v in enumerate(V):
        d = np.linalg.norm(allp - v, axis=1)
        j = int(d.argmin())
        if d[j] > 1e-5 * size + 1e-9:
            raise ValueError(f"gf.{word}: the profile's Fill Curve added a vertex (self-intersecting loops?)")
        m[i] = j
    used = set(m.tolist())
    if len(used) != len(allp):
        _event(word, "cap_unused_profile_points", len(allp) - len(used))
    faces = [[(int(owner[m[v]]), int(local[m[v]])) for v in f] for f in F]
    # Fill Curve's faces face +z of (e1, e2): normal e1 x e2 = nrm
    return faces


# ================================================================================================ ring construction
class _Ring:
    __slots__ = ("P", "A", "proj", "kind", "smooth", "axis", "point", "knuckle", "Af")

    def __init__(self, P, A, proj=None, kind=None, smooth=True, axis=None, point=0, knuckle=None, Af=None):
        self.P, self.A, self.proj = P, A, proj      # proj: (plane normal b, direction tin) -> project along tin
        self.kind, self.smooth, self.axis, self.point = kind, smooth, axis, point
        self.knuckle = knuckle                      # round corner ring: (bend axis, angle, bisector, t_in, inner dir)
        self.Af = A if Af is None else Af           # the frame of the faces that FOLLOW this ring (construction
        #                                             facts): a corner ring's outgoing frame


def _rings(path, frame, tilt, radius, corner, word, first_only=False):
    """rings along the path: samples (corner points give two tangent samples), frames, corner joins (first_only:
    the first ring alone -- start_frame)"""
    P = path.P
    m = len(P)
    # tangent samples
    samp_T, samp_pt = [], []
    for i in range(m):
        if path.corner[i]:
            samp_T += [path.t_in[i], path.t_out[i]]
            samp_pt += [i, i]
        else:
            t = _unit(path.t_in[i] + path.t_out[i]) if path.turn[i] > 0 else path.t_in[i]
            samp_T.append(t)
            samp_pt.append(i)
    T = np.array(samp_T)
    N = _normals(T, path.cyclic, frame)
    tl = _per_point(tilt, P, path.cyclic, "tilt", word, 0.0)
    rd = _per_point(radius, P, path.cyclic, "radius", word, 1.0)
    if np.any(~np.isfinite(rd)) or np.any(rd <= 0):
        raise ValueError(f"gf.{word}(radius=): every radius must be > 0")
    for k, i in enumerate(samp_pt):
        if tl[i] != 0.0:
            N[k] = _rot(T[k], tl[i]) @ N[k]
    rings = []
    k = 0
    cmode = str(corner).lower()
    if cmode not in ("miter", "round"):
        raise ValueError(f"corner={corner!r}: 'miter' or 'round'")
    for i in range(1 if first_only else m):
        s = rd[i]
        kind = path.seg_kind[i]
        axis = path.seg_meta[i].get("axis") if kind in ("circle",) else None
        if not path.corner[i]:
            A = np.stack([N[k], np.cross(T[k], N[k]), T[k]], axis=1) * s
            rings.append(_Ring(P[i], A, kind=kind, smooth=True, axis=axis, point=i))
            k += 1
            continue
        Tin, Tout = T[k], T[k + 1]
        Nin, Nout = N[k], N[k + 1]
        Ain = np.stack([Nin, np.cross(Tin, Nin), Tin], axis=1) * s
        theta = float(path.turn[i])
        if theta > math.pi - UTURN_TOL:
            raise ValueError(f"gf.{word}: the path turns back on itself at point {i} (turn within {UTURN_TOL} rad "
                             "of pi: no miter / round corner exists)")
        if not (path.straight_in[i] and path.straight_out[i]):
            raise ValueError(f"gf.{word}(corner={cmode!r}): a sharp corner next to a curved path piece at point "
                             f"{i} (OCC trims / intersects the swept surfaces there: not exact in v1; refuse the row)")
        b = _unit(Tin + Tout)
        # both joins assume a RIGID bend: the outgoing frame is the incoming one turned about the bend axis (always
        # so for min_twist; z_up / a FREE direction / a tilt change can twist the section across a corner)
        nb = _unit(np.cross(Tin, Tout))
        Nrev = _rot(nb, theta) @ Nin
        psi = math.atan2(float(np.cross(Nrev, Nout) @ Tout), float(np.clip(Nrev @ Nout, -1, 1)))
        if abs(psi) > 1e-9:
            raise ValueError(f"gf.{word}(corner={cmode!r}): the frame twists across the corner at point {i} "
                             f"({psi:.3g} rad: a frame / tilt that is not a rigid bend there)")
        Aout = np.stack([Nout, np.cross(Tout, Nout), Tout], axis=1) * s
        if cmode == "miter":
            rings.append(_Ring(P[i], Ain, proj=(b, Tin), kind=kind, smooth=False, axis=axis, point=i, Af=Aout))
        else:
            # OCC RoundCorner (BRepFill_TrimShellCorner): the section's OUTER part (away from the bend centre) is
            # revolved about the bend axis through the corner point; its INNER part is where the two straight tubes
            # overlap, trimmed by each other = the bisector plane (the miter); coincident inner points are merged
            w_in = _unit(Tout - float(Tout @ Tin) * Tin)
            ks = max(1, int(math.ceil(theta / (2 * math.pi) * ROUND_SEGMENTS - 1e-9)))
            for j in range(ks + 1):
                rings.append(_Ring(P[i], Ain, kind="knuckle" if j < ks else kind, smooth=True,
                                   axis=nb if j < ks else axis, point=i,
                                   knuckle=(nb, theta * j / ks, b, Tin, w_in), Af=Aout if j == ks else None))
        k += 2
    return rings


def _ring_points(ring, Q):
    """profile local points Q (n, 3) -> world"""
    V = ring.P + Q @ ring.A.T
    if ring.knuckle is not None:
        nb, a, b, tin, w = ring.knuckle
        q = V - ring.P
        inner = (q @ w) > 0.0
        out = ring.P + q @ _rot(nb, a).T
        if inner.any():
            qi = q[inner]
            out[inner] = ring.P + qi - ((qi @ b) / float(tin @ b))[:, None] * tin[None]
        return out
    if ring.proj is not None:
        b, tin = ring.proj
        V = V - (((V - ring.P) @ b) / float(tin @ b))[:, None] * tin[None]
    return V


def _assemble(rings, loops, cyclic_path, caps, cap_faces, roles, word):
    """vertices + faces (+ per-face construction facts) of the swept solid"""
    verts = []
    faces = []
    finfo = []                 # per face: (kind 'side' / cap role, loop, edge index, ring index)
    ring_base = []             # per ring: start index per loop
    for r, ring in enumerate(rings):
        bases = []
        for lp in loops:
            bases.append(len(verts))
            verts.extend(_ring_points(ring, lp.pts))
        ring_base.append(bases)
    nr = len(rings)
    pairs = [(r, r + 1) for r in range(nr - 1)]
    if cyclic_path:
        pairs.append((nr - 1, 0))
    for li, lp in enumerate(loops):
        n = len(lp.pts)
        ne = n if lp.cyclic else n - 1
        for (r0, r1) in pairs:
            b0, b1 = ring_base[r0][li], ring_base[r1][li]
            for j in range(ne):
                j1 = (j + 1) % n
                faces.append((b0 + j, b0 + j1, b1 + j1, b1 + j))
                finfo.append(("side", li, j, r0))
    if caps and not cyclic_path and cap_faces is not None:
        want = {"start": caps in (True, "start"), "end": caps in (True, "end")}
        for which, r in (("start", 0), ("end", nr - 1)):
            if not want[which]:
                continue
            T = rings[r].A[:, 2]
            for f in cap_faces:
                idx = [ring_base[r][li] + j for li, j in f]
                pts = np.array([verts[v] for v in idx])
                nv = np.zeros(3)
                for a in range(len(pts)):                 # Newell normal
                    p, q = pts[a], pts[(a + 1) % len(pts)]
                    nv += np.array([(p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]),
                                    (p[0] - q[0]) * (p[1] + q[1])])
                out_dir = -T if which == "start" else T
                if float(nv @ out_dir) < 0:
                    idx = idx[::-1]
                faces.append(tuple(idx))
                finfo.append((roles[which], -1, -1, r))
    verts = np.array(verts, dtype=np.float64)
    if any(rg.knuckle is not None for rg in rings):
        verts, faces, finfo = _merge_coincident(verts, faces, finfo)
    return verts, faces, finfo


def _merge_coincident(verts, faces, finfo):
    """merge bit-identical vertices (a round corner's inner points), drop repeated corners and faces left with
    fewer than three"""
    _, first, inv = np.unique(verts, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    keep = np.sort(first)
    newid = np.full(len(verts), -1, dtype=np.int64)
    newid[keep] = np.arange(len(keep))
    remap = newid[first[inv]]
    nf, ni = [], []
    for f, info in zip(faces, finfo):
        g = [int(remap[v]) for v in f]
        h = [v for k, v in enumerate(g) if v != g[k - 1]] if len(g) > 1 else g
        if len(set(h)) >= 3 and len(h) == len(set(h)):
            nf.append(tuple(h))
            ni.append(info)
    return verts[keep], nf, ni


def _emit(verts, faces, label=None, word="sweep"):
    """a bpy mesh island (from_pydata, no weld, faces as built) handed back as a GN value; the labels are best effort
    (edge_ops.twin's rule, as cad_loft): a failure is an `attr_fail` event, the geometry is the same either way"""
    import bpy
    from .. import edge_ops as E
    me = bpy.data.meshes.new(E._nm("sw"))
    me.from_pydata([tuple(v) for v in verts.tolist()], [], [list(f) for f in faces])
    me.update()
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    if label is not None:
        try:
            label(ob)
        except Exception as exc:  # noqa: BLE001  labels are best effort; geometry unchanged
            _event(word, "attr_fail", f"{type(exc).__name__}: {exc}"[:200])
    return E.handback(ob)


# ================================================================================================ labels
def _write_labels(ob, rings, loops, finfo, role_side, path_kind_fn):
    """gf_role / gf_seg / smooth groups / gf_crv + gf_cax on the island (spec 6.1)"""
    from .. import edge_ops as E
    from .. import sel as S
    me = ob.data
    md = E.MeshData(me)
    nF = md.n_faces
    role = np.zeros(nF, dtype=np.int64)
    seg = np.zeros(nF, dtype=np.int64)
    crv = np.zeros(nF, dtype=np.int64)
    cax = np.zeros((nF, 3))
    is_side = np.zeros(nF, dtype=bool)
    for f, (kind, li, j, r) in enumerate(finfo):
        if kind == "side":
            is_side[f] = True
            role[f] = S.ROLES[role_side]
            lp = loops[li]
            seg[f] = lp.edge_tag[j]
            c, ax = path_kind_fn(rings, r, lp, j, md.face_normal[f])
            crv[f] = c
            if ax is not None:
                cax[f] = ax
        else:
            role[f] = S.ROLES[kind]
            crv[f] = -1
    E._write_attr(me, E.ATTR["role"], "FACE", "INT", role)
    E._write_attr(me, E.ATTR["seg"], "FACE", "INT", seg)
    # smooth groups (from the faces' construction indices, so merged vertices do not matter): two side faces of the
    # same profile edge on consecutive rings join where the path is smooth at their shared ring; two side faces of
    # consecutive profile edges on the same ring join where the profile point between them is soft
    fl = np.array([x[1] for x in finfo], dtype=np.int64)
    fj = np.array([x[2] for x in finfo], dtype=np.int64)
    fr = np.array([x[3] for x in finfo], dtype=np.int64)
    nr = len(rings)
    ring_smooth = np.array([rg.smooth for rg in rings], dtype=bool)
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    base = two & is_side[f0] & is_side[f1] & (fl[f0] == fl[f1])
    join = np.zeros(md.n_edges, dtype=bool)
    lng = base & (fj[f0] == fj[f1]) & (fr[f0] != fr[f1])
    if lng.any():
        r0, r1 = fr[f0[lng]], fr[f1[lng]]
        shared = np.where((r1 - r0) % nr == 1, r1, r0) % nr
        join[np.nonzero(lng)[0]] = ring_smooth[shared]
    rng_ = base & (fr[f0] == fr[f1]) & (fj[f0] != fj[f1])
    if rng_.any():
        idx = np.nonzero(rng_)[0]
        for e, a0, b0, li in zip(idx, fj[f0[idx]], fj[f1[idx]], fl[f0[idx]]):
            n = len(loops[li].pts)
            pt = b0 if (b0 - a0) % n == 1 else a0
            join[e] = bool(loops[li].soft[pt % n])
    E.label_groups(me, md, join)
    E.write_circles(me, E.MeshData(me), crv == 1, cax, flat=crv == -1)


def _side_fact(rings, r, lp, j, fnormal):
    """(gf_crv, gf_cax) of a sweep side face between ring r and r + 1 from profile edge j"""
    ring = rings[r]
    pk = lp.kinds[j]
    if ring.kind == "line" or (ring.kind is None and r + 1 < len(rings) and rings[r + 1].kind == "line"):
        if pk[0] == "line":
            return -1, None
        if pk[0] == "circle":
            ax = _unit(ring.Af @ pk[1]["axis"])
            return 1, ax
        return 0, None
    if ring.kind in ("circle", "knuckle") and ring.axis is not None:
        ax = _unit(np.asarray(ring.axis, dtype=np.float64))
        if abs(float(_unit(fnormal) @ ax)) > 1.0 - 1e-6:
            return -1, None
        return 1, ax
    return 0, None


# ================================================================================================ helix
def helix_v1(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0)):
    """gf.helix@v1 (spec 5.2): GN Curve Spiral + rotation / at"""
    for nm, v in (("r", r), ("pitch", pitch), ("turns", turns)):
        if not _num(v):
            raise TypeError(f"gf.helix: {nm} must be a number, got {v!r}")
    if r_end is not None and not _num(r_end):
        raise TypeError(f"gf.helix: r_end must be a number or None, got {r_end!r}")
    if not (r > 0) or (r_end is not None and r_end < 0):
        raise ValueError("gf.helix: r > 0 and r_end >= 0")
    if not (turns > 0):
        raise ValueError("gf.helix: turns > 0")
    if isinstance(segments, bool) or not (isinstance(segments, numbers.Integral) or
                                          (_num(segments) and float(segments).is_integer())) or segments < 3:
        raise ValueError(f"gf.helix: segments (per turn) must be an integer >= 3, got {segments!r}")
    if not isinstance(lefthand, (bool, np.bool_)):
        raise TypeError("gf.helix: lefthand must be True / False")
    seg = int(segments)
    re_ = float(r if r_end is None else r_end)
    g = _node("GeometryNodeCurveSpiral",
              {"Resolution": seg, "Rotations": float(turns), "Start Radius": float(r), "End Radius": re_,
               "Height": float(pitch) * float(turns), "Reverse": not bool(lefthand)})
    at_v, rot_v = _vec(at, 3, "at"), _vec(rotation, 3, "rotation")
    R = _euler(rot_v)
    if np.any(at_v != 0) or np.any(rot_v != 0):
        from ..edge_ops import layer as _layer
        _cad = _layer("cad")
        g = _cad.transform(g, translation=tuple(at_v), rotation=tuple(rot_v))
    # Blender: totalpoints = max(int(resolution * rotations), 1) in float32
    n = max(int(np.float32(seg) * np.float32(turns)), 1)
    _HELIX[id(g)] = (g, {"n": n, "r": float(r), "dr": (re_ - float(r)) / n, "dz": float(pitch) * float(turns) / n,
                         "dth": 2 * math.pi * float(turns) / n, "ccw": not bool(lefthand), "R": R, "at": at_v})
    return g


def helix_points(r, pitch, turns, *, r_end=None, lefthand=False, segments=32, at=(0, 0, 0), rotation=(0, 0, 0)):
    """the points gf.helix makes (float64"""
    seg = int(segments)
    n = max(int(np.float32(seg) * np.float32(turns)), 1)
    re_ = float(r if r_end is None else r_end)
    k = np.arange(n + 1, dtype=np.float64)
    s = -1.0 if lefthand else 1.0
    th = s * 2 * math.pi * float(turns) / n * k
    rk = float(r) + (re_ - float(r)) / n * k
    P = np.stack([rk * np.cos(th), rk * np.sin(th), float(pitch) * float(turns) / n * k], axis=1)
    return P @ _euler(_vec(rotation, 3, "rotation")).T + _vec(at, 3, "at")


# ================================================================================================ sweep
def sweep_v1(path, profile, *, caps=False, frame="min_twist", tilt=0, radius=None, corner="miter"):
    """gf.sweep@v1 (spec 5.3: frame= / tilt="""
    word = "sweep"
    if caps not in (False, True, "start", "end"):
        raise ValueError(f"gf.sweep: caps={caps!r} (False / True / 'start' / 'end')")
    pth = _build_path(path, word)
    loops = _profile_loops(profile, word)
    size = float(np.linalg.norm(np.ptp(np.vstack([lp.pts for lp in loops]), axis=0))) or 1.0
    any_open = any(not lp.cyclic for lp in loops)
    if caps and pth.cyclic:
        _event(word, "caps_on_closed_path", None)
    want_caps = bool(caps) and not pth.cyclic
    if want_caps and any_open:
        raise ValueError("gf.sweep(caps=): the profile has an open chain (caps need closed loops)")
    c = nrm = None
    if any(lp.cyclic for lp in loops):
        c, nrm, res = _plane(loops)
        if want_caps and res > PLANAR_TOL_REL * size + 1e-9:
            raise ValueError("gf.sweep(caps=): the profile is not planar")
        # orientation reference: the profile plane normal turned towards local +z (the start tangent)
        if abs(float(nrm[2])) < 1e-9:
            if want_caps:
                raise ValueError("gf.sweep: the profile plane contains the path tangent (a zero-volume sweep)")
        nref = nrm if nrm[2] >= 0 else -nrm
        _orient_loops(loops, nref)
        nrm = nref
    rings = _rings(pth, frame, tilt, radius, corner, word)
    # round corners: the profile split where the revolved outer part meets the trimmed inner part
    dirs = []
    for rg in rings:
        if rg.knuckle is not None and rg.knuckle[1] == 0.0:
            dirs.append(rg.A.T @ rg.knuckle[4])          # inner side: (A q) . w > 0  <=>  q . (A^T w) > 0
    for lp in loops:
        lp.split_at(dirs)
    cap_faces = _cap_faces(loops, c, nrm, word) if want_caps else None
    verts, faces, finfo = _assemble(rings, loops, pth.cyclic, caps if want_caps else False, cap_faces,
                                    {"start": "start", "end": "end"}, word)
    lab = None
    if _labels_on():
        def lab(ob):
            _write_labels(ob, rings, loops, finfo, "side", _side_fact)
    return _emit(verts, faces, lab)


def start_frame(path, frame="min_twist", tilt=0):
    """(P0, N0, B0, T0) of a path's first ring as sweep@v1 builds it: the ' helper to express an AS-DRAWN section in the profile's local coordinates (as_drawn)"""
    pth = _build_path(path, "sweep")
    A = _rings(pth, frame, tilt, None, "miter", "sweep", first_only=True)[0].A
    return pth.P[0], A[:, 0].copy(), A[:, 1].copy(), A[:, 2].copy()


def as_drawn(path, R_world, o_world, frame="min_twist", tilt=0, radius=1.0):
    """CadQuery / OCC MakePipeShell(WithContact=False, WithCorrection=False) sweeps the section where it is DRAWN:
    the section placed by (R_world, o_world) (its 2-D sketch x / y axes = R_world's columns 0 / 1, origin o_world)
    -> (at, rotation) of gf.place(profile2d, at=, rotation=) as the profile argument of gf.sweep(path, ...) with
    this frame / tilt / (start) radius, so that the first ring IS the drawn section"""
    P0, N0, B0, T0 = start_frame(path, frame, tilt)
    F = np.stack([N0, B0, T0], axis=1) * float(radius)
    Fi = np.linalg.inv(F)
    Rl = Fi @ np.asarray(R_world, dtype=np.float64)
    U, _, Vt = np.linalg.svd(Rl)
    Rl = U @ Vt
    at = Fi @ (np.asarray(o_world, dtype=np.float64) - P0)
    return tuple(float(v) for v in at), matrix_to_euler(Rl)


# ================================================================================================ solid(twist_angle=)
DRAFT_IMPL = None             # the solid(draft=) implementation of another word module (composition by the runtime)


def solid_v1(profiles, depth, *, base=0, at=(0, 0, 0), rotation=(0, 0, 0), draft=0, twist_angle=0):
    """gf.solid@v1: twist_angle (this module)"""
    word = "solid"
    for nm, v in (("depth", depth), ("base", base), ("draft", draft), ("twist_angle", twist_angle)):
        if not _num(v):
            raise TypeError(f"gf.solid: {nm} must be a number, got {v!r}")
    if draft != 0 and twist_angle != 0:
        raise NotImplementedError("gf.solid(draft=, twist_angle=): both at once are refused")
    if draft != 0:
        if DRAFT_IMPL is None:
            raise NotImplementedError("gf.solid(draft=): not served by cad_sweep (twist_angle only)")
        return DRAFT_IMPL(profiles, depth, base=base, at=at, rotation=rotation, draft=draft)
    if twist_angle == 0:
        from ..edge_ops import layer as _layer
        _shape = _layer("shape")
        return _shape.solid(profiles, depth, base=base, at=tuple(at), rotation=tuple(rotation))
    if depth == 0:
        raise ValueError("gf.solid: depth 0")
    loops = _profile_loops(profiles, word)
    if any(not lp.cyclic for lp in loops):
        raise ValueError("gf.solid(twist_angle=): every profile loop must be closed")
    X = np.vstack([lp.pts for lp in loops])
    size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    if float(np.abs(X[:, 2]).max()) > PLANAR_TOL_REL * size + 1e-9:
        raise ValueError("gf.solid(twist_angle=): the profile must lie in z = 0 (a Profile)")
    for lp in loops:
        lp.pts = lp.pts.copy()
        lp.pts[:, 2] = 0.0
    nz = np.array([0.0, 0.0, 1.0])
    _orient_loops(loops, nz)
    z0, z1 = float(base), float(base) + float(depth)
    lo, hi = min(z0, z1), max(z0, z1)
    tw = float(twist_angle)
    n = max(1, int(math.ceil(abs(tw) * TWIST_SEGMENTS_PER_TURN / (2 * math.pi) - 1e-9)))
    rho = float(np.linalg.norm(X[:, :2], axis=1).max())
    if rho > 0:
        lmax = TWIST_EDGE_FACTOR * rho * abs(tw) / n
        for lp in loops:
            lp.subdivide(lmax)
    cap_faces = _cap_faces(loops, np.zeros(3), nz, word)
    R = _euler(rotation)
    o = _vec(at, 3, "at")
    rings = []
    for i in range(n + 1):
        z = lo + (hi - lo) * i / n
        phi = tw * (z - z0) / float(depth)
        c, s = math.cos(phi), math.sin(phi)
        A = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        rings.append(_Ring(R @ np.array([0.0, 0.0, z]) + o, R @ A, kind="twist", smooth=True,
                           axis=R @ nz, point=i))
    verts, faces, finfo = _assemble(rings, loops, False, True, cap_faces, {"start": "bottom", "end": "top"}, word)

    def fact(rings_, r, lp, j, fnormal):
        pk = lp.kinds[j]
        if pk[0] == "circle" and float(np.linalg.norm(np.asarray(pk[1]["center"])[:2])) <= 1e-6 * size + 1e-9:
            return 1, _unit(rings_[r].A[:, 2])
        return 0, None
    lab = None
    if _labels_on():
        def lab(ob):
            _write_labels(ob, rings, loops, finfo, "side", fact)
    return _emit(verts, faces, lab, "solid")


# ================================================================================================ polar
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _axis_vec(axis):
    if isinstance(axis, str):
        a = axis.strip().upper()
        sg = -1.0 if a.startswith("-") else 1.0
        a = a.lstrip("+-")
        if a not in _AXES:
            raise ValueError(f"gf.polar: axis={axis!r} ('X' / 'Y' / 'Z', optionally signed, or a direction)")
        return sg * np.array(_AXES[a])
    v = _vec(axis, 3, "axis")
    if np.linalg.norm(v) < 1e-12:
        raise ValueError("gf.polar: zero axis")
    return _unit(v)


def polar_steps(count, angle=2 * math.pi):
    """the rotation angle of every copy (copy 0 = 0): the convention table of spec 5.5 / SEMANTICS"""
    if isinstance(count, bool) or not (isinstance(count, numbers.Integral) or
                                       (_num(count) and float(count).is_integer())):
        raise TypeError(f"gf.polar: count must be an integer, got {count!r}")
    count = int(count)
    if count < 1:
        raise ValueError("gf.polar: count >= 1")
    if not _num(angle):
        raise TypeError(f"gf.polar: angle must be a number, got {angle!r}")
    if angle == 0:
        raise ValueError("gf.polar: angle 0 (every copy coincides)")
    kt = round(float(angle) / (2 * math.pi))
    if abs(kt) >= 2 and abs(float(angle) - kt * 2 * math.pi) <= FULL_TURN_TOL * abs(kt):
        raise ValueError(f"gf.polar: angle {float(angle):.6g} is {kt} full turns (copies 0 and count - 1 coincide); "
                         "only +-2 pi is the full-turn form")
    full = abs(abs(float(angle)) - 2 * math.pi) <= FULL_TURN_TOL
    if count == 1:
        return [0.0]
    step = float(angle) / count if full else float(angle) / (count - 1)
    return [step * i for i in range(count)]


def _matrix_node(M):
    """GN Transform Geometry by a 4x4 matrix (Combine Matrix, column-major keys as .transform builds it)"""
    return _pf().nodes.func.combine_matrix(**{f"column_{j + 1}_row_{i + 1}": float(M[i][j])
                                             for i in range(3) for j in range(4)})


def _turn_labels(v, ax, a):
    """every program (labels always): the copy's gf_cax / gf_cax2 FACE vectors turned with it (Transform Geometry turns positions and
    normals only), and only where the value HAS them: per attribute Named Attribute -> Vector Rotate ->
    Store Named Attribute, chosen by a Switch on Attribute Statistic (FACE) Max of the attribute's Exists output -- so
    an unlabelled value (or a curve: no FACE domain) passes unchanged, with no zero-valued attribute added"""
    for nm in ("gf_cax", "gf_cax2"):
        na = _node("GeometryNodeInputNamedAttribute", {"Name": nm}, {"data_type": _dt("FLOAT_VECTOR")})
        rot = _node("ShaderNodeVectorRotate", {"Vector": na._output_socket("attribute"), "Center": (0.0, 0.0, 0.0),
                                               "Axis": tuple(float(c) for c in ax), "Angle": float(a)},
                    {"rotation_type": "AXIS_ANGLE", "invert": False})
        stored = _node("GeometryNodeStoreNamedAttribute", {"Geometry": v, "Name": nm, "Selection": True, "Value": rot},
                       {"domain": "FACE", "data_type": _dt("FLOAT_VECTOR")})
        st = _node("GeometryNodeAttributeStatistic", {"Geometry": v, "Selection": True,
                                                       "Attribute": na._output_socket("exists")},
                   {"domain": "FACE", "data_type": _dt("FLOAT")})
        sw = _node("GeometryNodeSwitch", {"Switch": st._output_socket("max"), "False": v, "True": stored},
                   {"input_type": _dt("GEOMETRY")})
        sw.item().metadata[_LABEL_SWITCH] = True
        v = sw
    return v


def polar_v1(x, count, *, axis="Z", angle=2 * math.pi, center=(0, 0, 0)):
    """gf.polar@v1 (spec 5.5)"""
    geo = _pf().nodes.geo
    angs = polar_steps(count, angle)
    ax = _axis_vec(axis)
    cv = _vec(center, 3, "center")
    labels = _labels_on()

    def copy(v, a):
        if a == 0.0:
            return v
        Rm = _rot(ax, a)
        t = cv - Rm @ cv
        M = [[Rm[i][0], Rm[i][1], Rm[i][2], t[i]] for i in range(3)]
        g = geo.transform_by_matrix(geometry=v, matrix=_matrix_node(M))
        return _turn_labels(g, ax, a) if labels else g
    if isinstance(x, (list, tuple)):
        items = _flat(x)
        # every item of a list (meshes too) gets its labels turned; profile curves pass unchanged
        return [copy(v, a) for a in angs for v in items]
    _flat(x)                                  # refuse MeshCoder Specs
    if len(angs) == 1:
        return x
    return geo.join_geometry([copy(x, a) for a in angs])


# ================================================================================================ exports
IMPLEMENTATIONS = {
    "helix": {"v1": helix_v1},
    "sweep": {"v1": sweep_v1},
    "solid": {"v1": solid_v1},
    "polar": {"v1": polar_v1},
}
for _w, _vs in IMPLEMENTATIONS.items():
    for _v, _f in _vs.items():
        _f._gf_impl = f"cad_sweep.{_w}_{_v}"
del _w, _vs, _v, _f

SEMANTICS = {
    "helix": "GN Curve Spiral (Resolution = segments per turn, Rotations = turns, Start Radius = r, End Radius = "
             "r_end or r, Height = pitch * turns, Reverse = not lefthand: counter-clockwise seen from +Z = right-handed "
             "for pitch > 0) -> rotation (XYZ Euler, exact quarter turns) -> at; first point (r, 0, 0) of the helix "
             "frame; max(1, int(f32(segments) * f32(turns))) + 1 points, evenly in angle, radius and height. "
             "CadQuery Wire.makeHelix(pitch, height, radius, center, dir, angle, lefthand): turns = height / pitch; "
             "angle = 360 -> helix(radius, pitch, turns); a taper angle a (degrees) -> pitch' = pitch * cos(a), "
             "r_end = radius + height * sin(a) (the generatrix parameter of Geom_ConicalSurface); dir != Z -> "
             "rotation = the frame gp_Ax3(center, dir) (OCC's automatic X direction), at = center",
    "sweep": "the planar profile rigidly attached to the path frame: local (x, y, z) -> x N + y (T x N) + z T times "
             "the radius (Blender Curve to Mesh); frame 'min_twist' / 'z_up' = Blender Set Curve Normal MINIMUM_TWIST "
             "/ Z_UP on EXACT tangents (by the piece's SOURCE node: Curve Arc / Circle / Spiral placed by "
             "similarities and stepping as a rigid screw -- arcs (three points: the arc through them), circles, "
             "cylindrical helices --, gf.helix values, collinear points = a line; else Blender's poly tangents), a "
             "polygon source (Quadrilateral / Star) = its sides with a corner at every point, an unknown-source piece "
             "with a point turning by more than 45 deg refused; a direction (x, y, z) = FREE with N = the direction "
             "orthogonalised per point (Blender's raw FREE normal would shear); tilt (rad, right-handed about T) and radius per point (number / per-point "
             "list / fn(t), t = spline parameter factor); corners (tangent jump > G1_TOL): 'miter' = incoming straight "
             "tube cut by the bisector plane (OCC RightCorner; straight neighbours only), 'round' = section revolved "
             "about the bend axis (OCC RoundCorner); caps = the profile's Fill Curve (N-gons, even-odd holes) on the "
             "first / last ring, outward; a closed path has no caps; path = GN curve / list of pieces chained end to "
             "end (WELD 2e-4, first piece fixes the direction) / 3-D point list (polyline)",
    "solid": "twist_angle a != 0: the z = 0 profile swept along local +Z from base to base + depth, section at height "
             "z turned about the local Z axis by a * (z - base) / depth (frame FREE = sketch X + linear tilt), "
             f"{TWIST_SEGMENTS_PER_TURN} rings per turn, caps = Fill Curve N-gons at both ends, then rotation / at; "
             "CadQuery twistExtrude(d, deg) = twist_angle radians(deg) (negative d: twist_angle = -radians(deg), "
             "probe); twist_angle 0 = solid@v0; draft is another package's",
    "polar": "copy i of x turned by i * step about the axis (X / Y / Z, signed, or a direction) through center, "
             "right-handed; step = angle / count for a full turn (|angle| = 2 pi within 1e-9), else angle / (count - "
             "1); k full turns with |k| >= 2 refused (copies 0 and count - 1 coincide); copy 0 is x itself; a list "
             "gives the flat instance-major list of copies (a Profile stays a Profile), a single value GN Join "
             "Geometry of the copies (no boolean); gf_cax / gf_cax2 turned with each copy of a "
             "single value or list item, only where the value has them (Switch on the attribute's Exists)",
}

NODE_INPUTS = {
    "helix": {"v1": {
        "GeometryNodeCurveSpiral": {"Resolution": "segments", "Rotations": "turns", "Start Radius": "r",
                                    "End Radius": "r_end if not None else r", "Height": "pitch * turns",
                                    "Reverse": "not lefthand"},
        "cad.transform": {"translation": "at", "rotation": "rotation", "scale": (1, 1, 1),
                             "note": "only when at / rotation is not zero; exact quarter turns (Matrix mode)"}}},
    "sweep": {"v1": {
        "GeometryNodeStoreNamedAttribute": {"Name": "_gfw_pi", "Value": "piece index + 1", "Domain": "CURVE",
                                            "Data Type": "INT", "Selection": True},
        "GeometryNodeJoinGeometry": {"Geometry": "the pieces in order"},
        "GeometryNodeCurveToMesh": {"Profile Curve": None, "Fill Caps": False, "note": "piece realisation"},
        "GeometryNodeMeshToCurve": {"Selection": True, "Mode": "EDGES", "note": "profile loops for Fill Curve"},
        "GeometryNodeFillCurve": {"Group ID": 0, "Mode": "N-gons"},
        "frames (replicated Blender 5.0.1, float64)": {
            "SetCurveNormal": "MINIMUM_TWIST / Z_UP (z-up fallback |t.x| + |t.y| < 1e-4 -> (1, 0, 0)) / FREE "
                              "(orthogonalised direction)",
            "SetCurveTilt": "tilt (rad)", "SetCurveRadius + CurveToMesh Scale <- Radius": "radius (None = 1.0)",
            "poly tangents": "direction_bisect epsilon 1e-6; end chords"},
        "island": {"bmesh": "Mesh.from_pydata(verts, [], faces) (no weld, no normal recalculation)",
                   "GeometryNodeObjectInfo": {"Transform Space": "RELATIVE", "As Instance": False}},
        "constants": {"WELD": WELD, "G1_TOL": G1_TOL, "ROUND_SEGMENTS": ROUND_SEGMENTS, "SHARP_TURN": SHARP_TURN},
        "source kinds (read from the graph, no node added)": {
            "exact screw / arc": sorted(k for k, v in _SRC_NODES.items() if v in (SRC_ARC, SRC_SPIRAL)),
            "polygon (corners)": sorted(k for k, v in _SRC_NODES.items() if v == SRC_POLY),
            "passed through": ["GeometryNodeTransform (similarity: arc / spiral kept, else smooth)"] + list(_SRC_PASS)},
        "note": "v1 is a bmesh island over the replicated frame law, NOT the literal Set Curve Normal / Set Curve Tilt "
                "/ Curve to Mesh chain of spec 5.3 (exact arc-end rings, miter / round corners, holed caps, outward "
                "walls); NODE_INPUTS lists the nodes v1 builds and the constants of the replicated law"}},
    "solid": {"v1": {
        "twist rings": {"TWIST_SEGMENTS_PER_TURN": TWIST_SEGMENTS_PER_TURN, "frame": "FREE (1, 0, 0)",
                        "tilt": "linear a * (z - base) / depth"},
        "GeometryNodeFillCurve": {"Group ID": 0, "Mode": "N-gons"},
        "island": "as sweep", "twist_angle == 0": "solid@v0",
        "note": "a bmesh island over the twist law, not spec 5.3's Fill Curve caps + Join Geometry + Merge by Distance "
                "chain (the profile's own Fill Curve N-gons ARE the caps, sharing the ring vertices)"}},
    "polar": {"v1": {
        "FunctionNodeCombineMatrix": {"column_j_row_i": "R(axis, i * step) about center (exact at quarter turns)"},
        "GeometryNodeTransform": {"Mode": "Matrix (transform_by_matrix)"},
        "GeometryNodeJoinGeometry": {"Geometry": "copies 0 .. count - 1 (copy 0 = x)"},
        "labels, every program (per copy i > 0, per attribute gf_cax / gf_cax2)": {
            "GeometryNodeInputNamedAttribute": {"Name": "gf_cax / gf_cax2", "Data Type": "FLOAT_VECTOR",
                                                "outputs": "Attribute -> Vector Rotate, Exists -> Attribute Statistic"},
            "ShaderNodeVectorRotate": {"Type": "AXIS_ANGLE", "Invert": False, "Center": (0, 0, 0), "Axis": "axis",
                                       "Angle": "i * step"},
            "GeometryNodeStoreNamedAttribute": {"Geometry": "the copy", "Name": "gf_cax / gf_cax2", "Selection": True,
                                                "Value": "Vector Rotate", "Domain": "FACE",
                                                "Data Type": "FLOAT_VECTOR"},
            "GeometryNodeAttributeStatistic": {"Geometry": "the copy", "Selection": True, "Attribute": "Exists",
                                               "Domain": "FACE", "Data Type": "FLOAT"},
            "GeometryNodeSwitch": {"Type": "GEOMETRY", "Switch": "Statistic Max (> 0: present)",
                                   "False": "the copy", "True": "Store Named Attribute"}}}},
}
