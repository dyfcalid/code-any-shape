"""`gf.sel` / `pf.sel`: typed, index-free selectors (spec sections 5.12, 6.2).

A selector is an immutable predicate tree.  It is never evaluated where it is written: the word that consumes it
(`fillet`, `chamfer`, `tag`, ...: geofunc_rt/edge_ops.py) evaluates it on ITS OWN input, in the domain it needs
(EDGE for fillet / chamfer, FACE for tag), against a `MeshData` snapshot of that input.

PLANAR RULE: a face is planar (CadQuery's PLANE) when its construct says so (gf_crv = -1,
"known flat": straight-segment sides and caps of `solid`, box faces, cylinder / cone / tube caps, prism sides, lathe /
revolve faces whose normal is along the axis, partial-sweep end caps) or, with no construction fact (gf_crv = 0), when
it belongs to no smooth group (gf_sg <= 0).  A flat face that sits in a smooth group (the side of a rounded rectangle,
joined to its arcs at G1 junctions; a lathe annulus, joined round the axis) is planar by the first clause.  Values no
twin labelled (MeshCoder lofts / sweeps, GN graphs, `pf.x` modifiers) carry no facts: their facets count as planar and
their edges as straight (an open question: selectors on untwinned curved values should be refused at emission).

Universe: the consumer passes the set of elements a selector may pick from.  For edge consumers that is the
FEATURE edges (spec 6.2: manifold, not soft -- softness by face smooth groups, geofunc_rt/edge_ops.py SOFT MODEL --
and FEATURE_EPS < angle < pi - DEGENERATE_EPS); `extreme` measures its maximum over the universe, `grow` grows
inside it.

Module level: stdlib + numpy only (runs under Blender's bundled Python and in any conda env).
"""
from __future__ import annotations

import math

import numpy as np

# registry-pinned runtime constants (never written in program text) ---------------------------------------
FEATURE_EPS = 0.0175          # rad; spec 6.2: an edge is a feature candidate above ~1 deg
SHARP_MARGIN = 1e-6           # rad; spec 6.2: sharp(a) = angle > a + 1e-6 (12-segment cylinder side edges sit at
#                               pi/6 + 1.5e-8 .. 7.4e-8 and must NOT be sharp(pi/6))
SEL_TOL = 1e-4                # program length units: `extreme` ties.  CadQuery's DirectionMinMaxSelector uses 1e-4 in
ANG_TOL = 1e-3                # rad: `parallel` / `normal` direction tests
CIRC_TOL = 1e-3              # |cos| between an edge and its face's circle axis: the edge lies in the circle's plane
# gf_crv values (registry GF_CRV, spec v0.3 6.1(5)), named so the registry can compare them by value
# (the development repository's registry test checks the names): renaming only
CRV_FLAT = -1                 # known flat (solid caps, straight-segment sides, box faces, ...)
CRV_UNKNOWN = 0               # no construction fact (untwinned values, or the attribute absent)
CRV_CIRCLE = 1                # swept by a circle / arc; axis in gf_cax (+ gf_cax2)
CRV_SPHERE = 2                # on a sphere (no axis)
ROLES = {"top": 1, "bottom": 2, "side": 3, "cap": 4, "start": 5, "end": 6,
         "+X": 7, "-X": 8, "+Y": 9, "-Y": 10, "+Z": 11, "-Z": 12}
DOMAINS = ("POINT", "EDGE", "FACE")

_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def axis_vector(axis, signed=True):
    """'X' / '+Y' / '-Z' / (x, y, z) -> unit numpy vector (unsigned names mean +)."""
    if isinstance(axis, str):
        s = axis.strip().upper()
        sign = -1.0 if s.startswith("-") else 1.0
        key = s.lstrip("+-")
        if key not in _AXES:
            raise ValueError(f"gf.sel: unknown axis {axis!r} (X / Y / Z, optionally signed, or a 3-vector)")
        v = np.array(_AXES[key]) * (sign if signed else 1.0)
    else:
        v = np.asarray([float(c) for c in axis], dtype=np.float64)
        if v.shape != (3,):
            raise ValueError(f"gf.sel: an axis is 3-D, got {axis!r}")
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("gf.sel: zero axis")
    return v / n


class _Pos:
    """Element positions handed to `where(fn)`: numpy columns with field-like attribute access.
    p.x / p.y / p.z / p.center (positions), p.length (EDGE: edge lengths), p.area (FACE: face areas); a field the
    domain does not have is None."""

    def __init__(self, P, length=None, area=None):
        self.xyz = P
        self.center = P
        self.x, self.y, self.z = P[:, 0], P[:, 1], P[:, 2]
        self.length = length
        self.area = area

    def __getitem__(self, i):
        return self.xyz[:, i]

    def __len__(self):
        return 3


class Sel:
    """A lazy selector: a node of the predicate tree.  Immutable; evaluate with `evaluate(sel, md, domain)`."""
    __slots__ = ("op", "args")

    def __init__(self, op, *args):
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "args", args)

    def __setattr__(self, k, v):
        raise AttributeError("gf.sel selectors are immutable")

    def __and__(self, other):
        return Sel("and", self, _as_sel(other))

    def __or__(self, other):
        return Sel("or", self, _as_sel(other))

    def __sub__(self, other):
        return Sel("minus", self, _as_sel(other))

    def __repr__(self):
        # deterministic (event payloads, status lines): a function prints as its qualified name, never its address
        inner = ", ".join(_arg_repr(a) for a in self.args)
        return f"gf.sel.{self.op}({inner})"

    def __eq__(self, other):
        return isinstance(other, Sel) and self.op == other.op and self.args == other.args

    def __hash__(self):
        return hash((self.op, repr(self.args)))


def _arg_repr(a):
    if callable(a) and not isinstance(a, Sel):
        return f"<{getattr(a, '__qualname__', type(a).__name__)}>"
    return repr(a)


def _as_sel(x):
    if isinstance(x, Sel):
        return x
    raise TypeError(f"gf.sel: cannot combine a selector with {type(x).__name__}")


# ------------------------------------------------------------------ constructors (the vocabulary)
def all():  # noqa: A001  (the spec's name)
    return Sel("all")


def tag(name):
    return Sel("tag", str(name))


def role(name):
    if str(name) not in ROLES:
        raise ValueError(f"gf.sel.role: unknown role {name!r}; known {sorted(ROLES)}")
    return Sel("role", str(name))


def seam(a=None, b=None):
    return Sel("seam", None if a is None else str(a), None if b is None else str(b))


def between(a, b):
    return Sel("between", str(a), str(b))


def parallel(axis):
    return Sel("parallel", tuple(axis_vector(axis, signed=False).tolist()))


def normal(axis):
    return Sel("normal", tuple(axis_vector(axis).tolist()))


def extreme(axis):
    return Sel("extreme", tuple(axis_vector(axis).tolist()))


def perpendicular(axis):
    return Sel("perpendicular", tuple(axis_vector(axis, signed=False).tolist()))


def circular():
    return Sel("circular")


def edges_of(face_sel):
    return Sel("edges_of", _as_sel(face_sel))


def sharp(angle):
    a = float(angle)
    if not (0.0 <= a < math.pi):
        raise ValueError(f"gf.sel.sharp: angle in [0, pi) radians, got {angle!r}")
    return Sel("sharp", a)


def boundary():
    return Sel("boundary")


def loose():
    return Sel("loose")


def grow(sel, n=1):
    n = int(n)
    if n < 0:
        raise ValueError("gf.sel.grow: n >= 0")
    return Sel("grow", _as_sel(sel), n)


def where(fn):
    if not callable(fn):
        raise TypeError("gf.sel.where: a function p -> bool is required")
    return Sel("where", fn)


__all__ = ["all", "tag", "role", "seam", "between", "parallel", "perpendicular", "normal", "extreme", "sharp",
           "boundary", "loose", "circular", "edges_of", "grow", "where", "Sel", "evaluate", "ROLES", "FEATURE_EPS",
           "SHARP_MARGIN", "SEL_TOL", "ANG_TOL", "CIRC_TOL", "circular_edge_axes"]


# ------------------------------------------------------------------ evaluation
def _edges_of_faces(md, fmask):
    """EDGE mask: edges with at least one selected adjacent face."""
    sel = np.zeros(md.n_edges, dtype=bool)
    ce = md.corner_edge[np.repeat(fmask, md.loop_total)]
    sel[ce] = True
    return sel


def _faces_of_edges(md, emask):
    """FACE mask: faces with at least one selected edge."""
    hit = emask[md.corner_edge]
    out = np.zeros(md.n_faces, dtype=bool)
    np.logical_or.at(out, md.corner_face, hit)
    return out


def _points_of_faces(md, fmask):
    out = np.zeros(md.n_verts, dtype=bool)
    out[md.corner_vert[np.repeat(fmask, md.loop_total)]] = True
    return out


def _points_of_edges(md, emask):
    out = np.zeros(md.n_verts, dtype=bool)
    out[md.E[emask].ravel()] = True
    return out


def _from_faces(md, fmask, domain):
    if domain == "FACE":
        return fmask
    if domain == "EDGE":
        return _edges_of_faces(md, fmask)
    return _points_of_faces(md, fmask)


def _from_edges(md, emask, domain):
    if domain == "EDGE":
        return emask
    if domain == "FACE":
        return _faces_of_edges(md, emask)
    return _points_of_edges(md, emask)


def _positions(md, domain):
    if domain == "FACE":
        return md.face_center
    if domain == "EDGE":
        return md.edge_mid
    return md.V


def _tag_mask(md, attr, value_id):
    vals = md.face_int(attr)
    if vals is None or value_id is None:
        return np.zeros(md.n_faces, dtype=bool)
    return vals == value_id


NAME_ATTRS = ("gf_tag", "gf_seg")      # a name lives on a face as a construct tag or a profile-segment tag


def _member(md, value_id):
    """FACE mask of the faces carrying a name: construct tag (gf_tag) or profile-segment tag (gf_seg, spec 6.1.1;
    separate attributes, so a body tag never erases a segment tag)"""
    m = np.zeros(md.n_faces, dtype=bool)
    if value_id is None:
        return m
    for attr in NAME_ATTRS:
        m |= _tag_mask(md, attr, value_id)
    return m


def evaluate(sel, md, domain, universe=None, tag_ids=None):
    """Boolean mask over `domain` ('POINT' / 'EDGE' / 'FACE') of md's elements selected by `sel`, restricted to
    `universe` (a mask over the same domain; default everything).  `tag_ids` maps tag names to the program's
    integer ids (geofunc_rt/edge_ops.py keeps the program-level string table)."""
    if domain not in DOMAINS:
        raise ValueError(f"gf.sel: domain {domain!r}")
    n = {"POINT": md.n_verts, "EDGE": md.n_edges, "FACE": md.n_faces}[domain]
    uni = np.ones(n, dtype=bool) if universe is None else np.asarray(universe, dtype=bool)
    tag_ids = tag_ids or {}
    return _eval(_as_sel(sel), md, domain, uni, tag_ids) & uni


def _eval(s, md, domain, uni, tag_ids):
    op, a = s.op, s.args
    if op == "all":
        return uni.copy()
    if op == "and":
        return _eval(a[0], md, domain, uni, tag_ids) & _eval(a[1], md, domain, uni, tag_ids)
    if op == "or":
        return _eval(a[0], md, domain, uni, tag_ids) | _eval(a[1], md, domain, uni, tag_ids)
    if op == "minus":
        return _eval(a[0], md, domain, uni, tag_ids) & ~_eval(a[1], md, domain, uni, tag_ids)
    if op == "tag":
        return _from_faces(md, _member(md, tag_ids.get(a[0])), domain)
    if op == "role":
        return _from_faces(md, _tag_mask(md, "gf_role", ROLES[a[0]]), domain)
    if op == "between":
        return _from_edges(md, _between(md, tag_ids.get(a[0]), tag_ids.get(a[1])), domain)
    if op == "seam":
        return _from_edges(md, _seam(md, a[0], a[1], tag_ids), domain)
    if op in ("parallel", "perpendicular"):
        # CadQuery's |Z / #Z test LINE edges and PLANE faces only: circle / arc edges and curved faces never match
        d = np.asarray(a[0])
        if domain == "EDGE":
            c = np.abs(md.edge_dir @ d)
            em = c >= math.cos(ANG_TOL) if op == "parallel" else c <= math.sin(ANG_TOL)
            return em & ~_circular_edges(md)
        c = np.abs(md.face_normal @ d)
        fm = c >= math.cos(ANG_TOL) if op == "parallel" else c <= math.sin(ANG_TOL)
        return _from_faces(md, fm & _planar_faces(md), domain)
    if op == "normal":
        fm = (md.face_normal @ np.asarray(a[0])) >= math.cos(ANG_TOL)
        return _from_faces(md, fm & _planar_faces(md), domain)
    if op == "circular":
        if domain == "FACE":
            return _crv_faces(md)[0]
        return _from_edges(md, _circular_edges(md), domain)
    if op == "edges_of":
        fm = _eval(a[0], md, "FACE", np.ones(md.n_faces, dtype=bool), tag_ids)
        return _from_faces(md, fm, domain)
    if op == "extreme":
        h = _positions(md, domain) @ np.asarray(a[0])
        if not uni.any():
            return np.zeros_like(uni)
        top = float(h[uni].max())
        return h >= top - SEL_TOL
    if op == "sharp":
        em = md.edge_angle > a[0] + SHARP_MARGIN
        return _from_edges(md, em, domain)
    if op == "boundary":
        return _from_edges(md, md.edge_nfaces == 1, domain)
    if op == "loose":
        if domain == "POINT":
            used = np.zeros(md.n_verts, dtype=bool)
            used[md.E.ravel()] = True
            return ~used
        if domain == "EDGE":
            return md.edge_nfaces == 0
        return np.zeros(md.n_faces, dtype=bool)
    if op == "grow":
        cur = _eval(a[0], md, domain, uni, tag_ids)
        for _ in range(a[1]):
            cur = (cur | _neighbours(md, cur, domain)) & uni
        return cur
    if op == "where":
        length = md.edge_len if domain == "EDGE" else None
        area = _face_areas(md) if domain == "FACE" else None
        out = a[0](_Pos(_positions(md, domain), length=length, area=area))
        out = np.asarray(out, dtype=bool)
        if out.shape == ():
            out = np.full(len(uni), bool(out))
        if out.shape != uni.shape:
            raise ValueError(f"gf.sel.where: fn returned shape {out.shape}, expected {uni.shape}")
        return out
    raise ValueError(f"gf.sel: unknown selector {op!r}")


def _crv_faces(md):
    """(faces swept by a circle / arc, their circle axes, their second axes) from the construction metadata gf_crv /
    gf_cax / gf_cax2 (gf_cax2: zero where the face has none)"""
    crv = md.face_int("gf_crv")
    vec = getattr(md, "face_vec", None)
    cax = vec("gf_cax") if vec is not None else None
    cax2 = vec("gf_cax2") if vec is not None else None
    z = np.zeros((md.n_faces, 3))
    if crv is None or cax is None:
        return np.zeros(md.n_faces, dtype=bool), z, z
    return crv == CRV_CIRCLE, cax, (z if cax2 is None else cax2)


def circular_edge_axes(md):
    """(EDGE mask, (n_edges, 3) circle axes): an edge with a circle-swept face (gf_crv) on either side that runs
    perpendicular to one of that face's circle axes (gf_cax, or gf_cax2 where set) -- it lies in the circle's plane:
    a rim, a parallel of a surface of revolution, the end arc of a fillet strip, the rail of a strip along a circular
    edge; the swept face's rulings run along the axis and are not circular.  The axis is the one the edge fits
    (zero for non-circular edges)."""
    crv, cax, cax2 = _crv_faces(md)
    out = np.zeros(md.n_edges, dtype=bool)
    axes = np.zeros((md.n_edges, 3))
    raw = md.face_int("gf_crv")
    if raw is None:
        return out, axes
    if crv.any():
        has2 = np.linalg.norm(cax2, axis=1) > 0.5
        for ef in (md.ef0, md.ef1):
            f = np.maximum(ef, 0)
            ok = (ef >= 0) & crv[f] & (md.edge_nfaces >= 1)
            for A, need in ((cax, None), (cax2, has2)):
                c = np.abs(np.einsum("ij,ij->i", md.edge_dir, A[f]))
                hit = ok & (c <= CIRC_TOL) & (True if need is None else need[f]) & ~out
                axes[hit] = A[f][hit]
                out |= hit
    # a plane cuts a sphere in a circle: an edge between a sphere face (gf_crv = 2) and a known-flat face (-1); its
    # axis is the plane's normal
    sph, flat = raw == CRV_SPHERE, raw == CRV_FLAT
    if sph.any() and flat.any():
        two = md.edge_nfaces == 2
        f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
        for fs, fp in ((f0, f1), (f1, f0)):
            hit = two & sph[fs] & flat[fp] & ~out
            axes[hit] = md.face_normal[fp[hit]]
            out |= hit
    return out, axes


def _circular_edges(md):
    return circular_edge_axes(md)[0]


def _planar_faces(md):
    """CadQuery's PLANE faces by the PLANAR RULE (module docstring): gf_crv = -1 (known flat), or gf_crv = 0 (no
    construction fact) and no smooth group (gf_sg <= 0)"""
    g = md.face_int("gf_sg")
    crv = md.face_int("gf_crv")
    nog = np.ones(md.n_faces, dtype=bool) if g is None else g <= 0
    if crv is None:
        return nog
    return (crv == CRV_FLAT) | ((crv == CRV_UNKNOWN) & nog)


def _face_areas(md):
    me = getattr(md, "me", None)
    if me is None or not hasattr(me, "polygons"):
        return None
    out = np.empty(md.n_faces)
    me.polygons.foreach_get("area", out)
    return out


def _between(md, ida, idb):
    """edges with an `a` face on one side and a `b` face on the other (names: gf_tag or gf_seg)"""
    m = np.zeros(md.n_edges, dtype=bool)
    if ida is None or idb is None:
        return m
    A, B = _member(md, ida), _member(md, idb)
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    return two & ((A[f0] & B[f1]) | (B[f0] & A[f1]))


def _seam(md, a, b, tag_ids):
    """seam(): the last boolean's Intersecting Edges (gf_seam) when the value carries them, else the edges where
    the face tag changes.  seam(a, b): edges between an `a` face and a `b` face (face tags survive booleans
    exactly, gf_seam does not: EXACT copies it onto later booleans' new edges); seam(a): edges between an
    `a` face and any other face."""
    tags = md.face_int("gf_tag")
    two = md.edge_nfaces == 2
    if a is None and b is None:
        seam_attr = md.edge_bool("gf_seam")
        if seam_attr is not None:
            return seam_attr & two
        if tags is None:
            return np.zeros(md.n_edges, dtype=bool)
        t0 = np.where(two, tags[np.maximum(md.ef0, 0)], -1)
        t1 = np.where(two, tags[np.maximum(md.ef1, 0)], -1)
        return two & (t0 != t1)
    if a is not None and b is not None:
        return _between(md, tag_ids.get(a), tag_ids.get(b))
    ia = tag_ids.get(a if a is not None else b)
    if ia is None:
        return np.zeros(md.n_edges, dtype=bool)
    A = _member(md, ia)
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    return two & (A[f0] != A[f1])


def _neighbours(md, mask, domain):
    """Elements sharing a vertex with a selected one."""
    if domain == "POINT":
        pts = mask
    elif domain == "EDGE":
        pts = _points_of_edges(md, mask)
    else:
        pts = _points_of_faces(md, mask)
    if domain == "POINT":
        e_hit = pts[md.E[:, 0]] | pts[md.E[:, 1]]
        return _points_of_edges(md, e_hit)
    if domain == "EDGE":
        return pts[md.E[:, 0]] | pts[md.E[:, 1]]
    hit = pts[md.corner_vert]
    out = np.zeros(md.n_faces, dtype=bool)
    np.logical_or.at(out, md.corner_face, hit)
    return out
