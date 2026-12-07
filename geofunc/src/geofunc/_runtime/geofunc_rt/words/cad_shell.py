"""GeoFunc CAD coverage words, native v1: shell / offset2d / hole (spec 5.1 `offset2d`, 5.3 `hole`,
5.6 `shell`, 6.1, 6.2, 8.1, 8.4,
10 rule 3).

    shell(x, t, open=None)                                   delete the faces `open` selects -> Solidify island
                                                             (v2: + OCC's arc joins where v1 refuses)
    offset2d(profile, d, join='round', d2=None)              exact 2-D offset of line / arc profiles (PY)
    hole(body, d, depth=None, at=, axis='-Z', cbore=None, csink=None, tip=None)
                                                             PY expansion: lathe section placed at `at` along
                                                             `axis`, cut from the body

hole (PY expansion; CadQuery hole / cboreHole / cskHole, Onshape std hole.fs)
------------------------------------------------------------------------------------------------------------------
    hole(body, d, depth, at, axis, cbore, csink, tip) = cut(body, [place(lathe(section, segments=64), at=at,
    rotation=R)]) with R the rotation taking +Z to `axis` (an axis name or a 3-vector: the drilling direction) and
    `section` the (r, z) outline, z down the hole from `at`:
        core       radius d / 2 to depth (None = through: past the body's far side along the axis)
        cbore      (D, h): radius D / 2 from z = 0 to h                         (CadQuery cboreHole, Onshape C_BORE)
        csink      (D, angle) or D (angle pi / 2): a cone of included `angle` from radius D / 2 at z = 0 down to d / 2
                                                                                (CadQuery cskHole, Onshape C_SINK)
        tip        the included angle of a drill point below the core (None = flat; Onshape BLIND holes: 118 deg)
    depth is the length of the full-diameter core from `at` (Onshape holeDepth; CadQuery `depth`), so a tip adds
    (d / 2) / tan(tip / 2) below it.  Illegal: d <= 0, depth <= 0, cbore D <= d or h <= 0 or h >= depth, csink D <= d,
    angle outside (0, pi), a countersink cone reaching d / 2 at or below depth (Onshape's csink_too_deep), tip outside
    (0, pi): ValueError.  Construction labels ALWAYS (native-new v1 words write them in every
    program, not only in edge programs; LABELS = False forces them off for tests): the tool is labelled before the
    cut (the lathe twin), so the hole's faces carry construction facts (bore / cone faces circle-swept about `axis`,
    gf_crv 1; cbore floors / flat bottoms known flat) and one smooth group per bore surface; best effort (a labelling
    failure is an `attr_fail` event, the geometry is unchanged).  The cut is pf.shape.cut at call time (in an edge
    program the boolean twin: gf_seam = the hole's rims; elsewhere the body's faces keep no labels: unknown, gf_sg 0).
    Shading: once placed, the labelled tool's faces normal to
    the drilling axis (|n . axis| > 1 - FLAT_AXIS_TOL: a blind hole's floor, a counterbore's step, the tool's top) are
    shaded flat (_flat_axis_faces), the bore and cone faces stay smooth; the EXACT boolean carries the face flag into
    the result, so a floor renders flat as a gf.cut tool's cap does (before, the floor's corner normals blended with
    the bore's on the ring they share).  A face flag only: positions, faces and their order are untouched (h_geo
    unchanged); the GLB splits the ring vertices of a flat face from the bore's (more GLB vertices).  With LABELS =
    False (a test switch, never in a program run) the tool keeps the lathe's smooth shading.

Error / event semantics: spec 8.4; events go to the runtime recorder (geofunc_rt/runtime.py STATE.recorder.event) and
the edge-op event list (edge_ops.EVENTS).

Exports: IMPLEMENTATIONS {word: {'v1': fn}}, NODE_INPUTS {word: {'v1': {node /
modifier / bmesh op: {input: value}}}}, SEMANTICS {word: {'v1': text}}, SHELL_TOL, Refused.

Module level: stdlib + numpy (+ geofunc_rt.sel); bpy / bmesh / mathutils / procfunc / edge_ops / pf modules are
imported lazily, so `import geofunc_rt.words.cad_shell` works in a conda interpreter for the static tables and for the
pure-geometry offset2d core (offset_loops).
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from .. import sel as S

VERSION = "gf_cad_shell-2026-11-08a"

# ------------------------------------------------------------------------------------------------ pinned values
SHELL_TOL = 1e-4          # x bbox diagonal: the shell's estimated / measured error line (spec 10 rule 3: max error
#                           <= 1e-4 of the diagonal against OCC; calibrated by a probe)
SHELL_MODE = "EXTRUDE"   # the Solidify mode building v1's topology (probed); positions are
#                           placed exactly afterwards (offset_vectors); NON_MANIFOLD kept for the probe
ON_REFUSE = "raise"       # "raise" (default: never approximate) | "event" (miter result + event; statistics only)
LABELS = None             # construction labels: None = always; False forces them off (tests)
FLOAT_REL = 4e-7          # float32 position noise allowance in the verification, x max |coordinate| (2^-23 = 1.2e-7)
FOLD_FRAC = 0.01          # a new face is folded when its area vector points against its source by > this x its area
APEX_RATIO = 3.0          # a smooth region is SINGULAR at a vertex (a cone's apex) when its facets tilt from the region
#                           normal (angle-weighted mean gamma) > APEX_RATIO x the same tilt at the neighbouring
#                           vertices AND the miter error there |t| (sec gamma - 1) exceeds the line (a regular vertex
#                           of a coarse tessellation has neighbours tilted alike; an apex's neighbours are flat)
NM_MERGE = 1e-6           # Solidify NON_MANIFOLD merge threshold (absolute; Blender's default 1e-4 merges real
#                           features of canon1-unit parts); probe-checked
SOLIDIFY_COMMON = dict(
    thickness_clamp=0.0, use_thickness_angle_clamp=False, thickness_vertex_group=0.0,
    edge_crease_inner=0.0, edge_crease_outer=0.0, edge_crease_rim=0.0, bevel_convex=0.0,
    material_offset=1, material_offset_rim=2,          # the island's own face classes (restored afterwards)
    vertex_group="", shell_vertex_group="", rim_vertex_group="", invert_vertex_group=False,
    use_rim=True, use_rim_only=False, use_flat_faces=False, use_flip_normals=False,
    use_quality_normals=False)
SOLIDIFY_V1 = {
    "NON_MANIFOLD": dict(SOLIDIFY_COMMON, solidify_mode="NON_MANIFOLD", use_even_offset=True,
                         nonmanifold_thickness_mode="CONSTRAINTS", nonmanifold_boundary_mode="FLAT",
                         nonmanifold_merge_threshold=NM_MERGE),
    "EXTRUDE": dict(SOLIDIFY_COMMON, solidify_mode="EXTRUDE", use_even_offset=True,
                    nonmanifold_thickness_mode="CONSTRAINTS", nonmanifold_boundary_mode="FLAT",
                    nonmanifold_merge_threshold=NM_MERGE),
}
BM_DELETE = dict(context="FACES_ONLY")                 # bmesh.ops.delete(bm, geom=<open faces>, context=...)
BM_DELETE_LOOSE_E = dict(context="EDGES")              # then the edges / vertices no remaining face uses
BM_DELETE_LOOSE_V = dict(context="VERTS")
BM_REVERSE = dict(flip_multires=False)                 # bmesh.ops.reverse_faces (t < 0: every face of the shell)
HOLE_SEGMENTS = 64
CSINK_ANGLE = math.pi / 2  # csink=D alone: Onshape's default countersink angle (CadQuery's is 82 deg: write it)
THROUGH_MARGIN = 0.01     # x body diagonal: how far past the body's far side a through hole's core reaches
ENTRY_MARGIN = 0.01
ENTRY_PROBE = 8           # rim directions of the clearance probe (+ the axis), at 0.5 and 1 x the margin
FLAT_AXIS_TOL = 1e-6      # a placed hole tool's face is normal to the drilling axis when
#                           |n . axis| > 1 - FLAT_AXIS_TOL (its float32 face normals lie within ~1e-7 of the axis; a
#                           bore face has |n . axis| = 0, a cone face the sine of its half angle): those faces -- a
#                           blind hole's floor, a counterbore's step, the tool's top -- are shaded flat
JOINS = ("round", "miter")
OFFSET_ARC_STEP = math.radians(2.0)   # self-intersection test: arcs sampled at <= 2 deg
OFFSET_EPS = 1e-9         # relative (x profile size): vanishing elements, tangent corners
ARC_RES_SNAP = 1e-4       # an offset arc's point count: sweep / 2 pi x 64 within this of an integer counts as it
TANGENT_TOL = 1e-5        # rad: a corner turning less is tangent (G1).  The pieces are realised in float32 (Blender
#                           positions): a fitted arc's tangent at a line junction is off by ~1e-7 rad
TOUCH_EPS = 1e-7          # relative (x profile size): two loops of an offset result closer than this touch (float32
#                           realisation noise of the pieces is ~1e-7 x |co|): refused like a crossing


class Refused(ValueError):
    """A gf word refused an input it cannot reproduce within the probe line (spec 5.6 / 8.4: refuse rather than
    approximate).  `note` = the row note an emitter writes (refuse:<word>(<reason>))."""

    def __init__(self, word, reason, detail=""):
        self.word, self.reason, self.note = word, reason, f"refuse:{word}({reason})"
        super().__init__(f"gf.{word}: {self.note}" + (f": {detail}" if detail else ""))


# ================================================================================================ small helpers
def _event(word, kind, detail=None):
    if _EVBUF is not None:                                   # shell v2: v1 runs with its events buffered
        _EVBUF.append((word, kind, detail))
        return
    try:
        from .. import runtime as RT
        RT.STATE.recorder.event(word, kind, detail)
    except Exception:  # noqa: BLE001  (static use / outside the runtime)
        pass
    try:
        from .. import edge_ops
        edge_ops._event_local(word, kind, detail=detail)       # recorded above already (no second count)
    except Exception:  # noqa: BLE001
        pass


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _real(v, word, name):
    if not _is_num(v) or not math.isfinite(float(v)):
        raise ValueError(f"gf.{word}: {name} must be a finite number, got {v!r}")
    return float(v)


def _vec(v, n, word, name):
    try:
        a = np.asarray([float(c) for c in v], dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"gf.{word}: {name} must be a {n}-vector, got {v!r}") from None
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"gf.{word}: {name} must be a finite {n}-vector, got {v!r}")
    return a


def _unit(v, word, name):
    if isinstance(v, str):
        try:
            return S.axis_vector(v)
        except ValueError as e:
            raise ValueError(f"gf.{word}: {name}: {e}") from None
    a = _vec(v, 3, word, name)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError(f"gf.{word}: {name} must not be the zero vector")
    return a / n


def _labels_on():
    """construction labels on?  Always, unless a test forces LABELS = False (native-new v1 words write construction
    labels always, not only in
    edge programs as the construct twins of v0 words do)"""
    if LABELS is not None:
        return bool(LABELS)
    return True


def _canon(me):
    """spec 8.1: canonical element order at the island exit -- the one definition (geofunc_rt/words/seledit.py)"""
    from . import seledit
    seledit.canon_mesh(me)


def _refuse(word, reason, detail, ob=None):
    _event(word, f"refuse:{reason}", detail)
    if ON_REFUSE == "raise":
        if ob is not None:
            from .. import edge_ops
            edge_ops._drop_obj(ob)
        raise Refused(word, reason, detail)


# ================================================================================================ shell
def _signed_volume(md):
    """signed volume of a closed mesh (fan triangulation of every face); > 0 = faces point outward"""
    if md.n_faces == 0:
        return 0.0
    ls, lt, cv, V = md.loop_start, md.loop_total, md.corner_vert, md.V
    j = np.arange(len(cv), dtype=np.int64)
    f = md.corner_face
    k = j - ls[f]
    m = (k >= 1) & (k <= lt[f] - 2)
    a, b, c = V[cv[ls[f[m]]]], V[cv[j[m]]], V[cv[j[m] + 1]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def _area_vectors(V, cv, ls, lt):
    """per face: the area vector (Newell: half the sum of cross products of consecutive corners; |.| = area, the
    direction the winding's normal)"""
    nF = len(ls)
    cf = np.repeat(np.arange(nF), lt)
    j = np.arange(len(cv))
    nxt = j + 1
    last = ls + lt - 1
    nxt[last] = ls
    cr = np.cross(V[cv[j]], V[cv[nxt]])
    out = np.zeros((nF, 3))
    np.add.at(out, cf, cr)
    return 0.5 * out


def _face_planes(md):
    """per face: unit normal (Blender's) and a point on it (the centre)"""
    return md.face_normal.copy(), md.face_center.copy()


def _open_regions(md, mask):
    """connected regions (sharing an edge) of the faces in mask -> list of face index arrays"""
    from .. import edge_ops
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    j = two & mask[f0] & mask[f1]
    comp = edge_ops._components(md.n_faces, f0[j], f1[j])
    return [np.flatnonzero(mask & (comp == r)) for r in np.unique(comp[mask])]


def _plane_fit_err(P, n, p0):
    return float(np.abs((P - p0) @ n).max()) if len(P) else 0.0


def estimate_shell(md, t, open_mask, soft=None):
    """The pre-Solidify arc estimate (module docstring, Exactness): over the FEATURE edges the shell keeps on the
    parting side (concave for t > 0, convex for t < 0), the miter-vs-arc distance |t| * (sec(phi / 2) - 1); soft
    edges need none (their vertices are placed on the smooth offset surface: offset_vectors).  Returns (max, index of
    that edge or -1, counts)."""
    from .. import edge_ops
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    kept = two & ~open_mask[f0] & ~open_mask[f1]
    phi = np.clip(md.edge_angle, 0.0, math.pi)
    if soft is None:
        soft = edge_ops.soft_mask(md)
    feat = kept & ~soft & (phi > edge_ops.FEATURE_EPS)
    parting = feat & (~md.edge_convex if t > 0 else md.edge_convex)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.where(parting, abs(t) * (1.0 / np.cos(phi / 2.0) - 1.0), 0.0)
    dev = np.where(np.isfinite(dev), dev, np.inf)
    i = int(np.argmax(dev)) if len(dev) else -1
    worst = float(dev[i]) if i >= 0 else 0.0
    return worst, (i if worst > 0 else -1), dict(parting=int(parting.sum()), soft=int((kept & soft).sum()),
                                                 feature=int(feat.sum()))


def shell_ambiguity(md, t, open_mask, soft=None):
    """The labelling ambiguity (module docstring, reason `ambiguous`).  A kept edge that is soft
    only by INFERENCE (spec 6.1 (4): both faces unknown, gf_sg 0, and the dihedral <= edge_ops.SOFT_INFER_MAX under
    the profile's soft 'infer') may be a smooth surface's facet edge or a shallow FEATURE edge; the mesh alone cannot
    tell.  The two readings put its vertices |t| (sec(phi / 2) - 1) apart: smooth = |t| along the region's averaged
    normal (what offset_vectors does with the inferred mask); sharp = the offset planes' intersection where they
    overlap, OCC's radius-|t| arc where they part (the arc passes through the smooth reading's vertex and its
    chords stay within |t| (1 - cos(phi / 2)) < the same bound).  Returns (max over those edges, index of that edge
    or -1, number of inferred edges); 0 when every face is labelled (or the profile's soft is 'attr')."""
    from .. import edge_ops
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    kept = two & ~open_mask[f0] & ~open_mask[f1]
    if soft is None:
        soft = edge_ops.soft_mask(md)
    inferred = kept & soft & ~edge_ops.soft_mask(md, "attr")
    phi = np.clip(md.edge_angle, 0.0, math.pi / 2)
    dev = np.where(inferred, abs(float(t)) * (1.0 / np.cos(phi / 2.0) - 1.0), 0.0)
    i = int(np.argmax(dev)) if len(dev) else -1
    worst = float(dev[i]) if i >= 0 else 0.0
    return worst, (i if worst > 0 else -1), int(inferred.sum())


def _corner_angles(md):
    """interior angle of every face corner (rad)"""
    cv, nx = md.corner_vert, md.corner_next
    pv = np.empty_like(nx)
    pv[nx] = np.arange(len(nx))
    a = md.V[cv[pv]] - md.V[cv]
    b = md.V[cv[nx]] - md.V[cv]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    c = np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, 1e-300)
    return np.arccos(np.clip(c, -1.0, 1.0))


def offset_vectors(md, t, rim_planes, soft=None, tol=0.0):
    """Exact offset of every vertex of md (the mesh after the open faces were removed).  Each vertex gets one
    constraint n . o = -t per SMOOTH REGION around it (its corners joined across soft edges, spec 6.1 (4), or across
    coplanar faces; the region's corner-angle weighted normal: a vertex on a smooth surface moves along the surface
    normal, onto the true offset surface) and n . o = 0 per removed face plane at a boundary vertex (the rim lies in
    the removed face's plane, as OCC's).  o = the minimum-norm least-squares solution: exact (plane intersection) for
    <= 3 independent constraints.  rim_planes: (n_edges,) index into the planes table (-1 none) with `planes` its
    normals.  A SINGULAR region at a vertex (APEX_RATIO; tol = the line, absolute) whose offset facets overlap takes one
    constraint per facet instead (their planes' intersection: a hollow cone's inner tip); one whose facets part is
    reported.  Returns (o (n_verts, 3), residual (n_verts,), info: apex = singular regions placed by their facets,
    apex_part = singular regions whose facets part (the caller refuses), apex_vert = such a vertex or -1)."""
    from .. import edge_ops
    nV = md.n_verts
    two = md.edge_nfaces == 2
    if soft is None:
        soft = edge_ops.soft_mask(md)
    join = two & (soft | (md.edge_angle <= 1e-6))
    cf, cv = md.corner_face, md.corner_vert
    key = cf * nV + cv
    order = np.argsort(key, kind="stable")
    skey = key[order]

    def corner_of(f, v):
        k = f * nV + v
        i = np.searchsorted(skey, k)
        return order[np.minimum(i, len(order) - 1)]
    ja, jb = [], []
    e_idx = np.flatnonzero(join)
    if len(e_idx):
        f0, f1 = md.ef0[e_idx], md.ef1[e_idx]
        for vcol in (0, 1):
            v = md.E[e_idx, vcol]
            ja.append(corner_of(f0, v))
            jb.append(corner_of(f1, v))
    comp = edge_ops._components(len(cv), np.concatenate(ja) if ja else np.zeros(0, np.int64),
                                np.concatenate(jb) if jb else np.zeros(0, np.int64))
    alpha = _corner_angles(md)
    rn = np.zeros((len(cv), 3))
    np.add.at(rn, comp, alpha[:, None] * md.face_normal[cf])
    roots, inv = np.unique(comp, return_inverse=True)
    rnorm = rn[roots]
    rnorm /= np.maximum(np.linalg.norm(rnorm, axis=1, keepdims=True), 1e-300)
    # singular regions (a cone's apex): the facets' tilt from the region normal (corner-angle weighted mean), against
    # the same tilt at the neighbouring vertices (the other corners of the region's faces)
    nR = len(roots)
    fn = md.face_normal[cf]
    g = np.arccos(np.clip(np.einsum("ij,ij->i", fn, rnorm[inv]), -1.0, 1.0))      # per corner
    wsum = np.zeros(nR)
    np.add.at(wsum, inv, alpha)
    gsum = np.zeros(nR)
    np.add.at(gsum, inv, alpha * g)
    gam = gsum / np.maximum(wsum, 1e-300)                                          # per region-at-vertex
    gc = gam[inv]                                                                  # per corner: its region's tilt
    nF = md.n_faces
    top1 = np.full(nF, -1.0)
    np.maximum.at(top1, cf, gc)
    is1 = gc >= top1[cf]
    n1 = np.bincount(cf, weights=is1.astype(float), minlength=nF)
    top2 = np.full(nF, -1.0)
    np.maximum.at(top2, cf[~is1], gc[~is1])
    other = np.where(is1 & (n1[cf] < 1.5), top2[cf], top1[cf])                    # max over the face's other corners
    nb = np.zeros(nR)
    np.maximum.at(nb, inv, np.maximum(other, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        miter = abs(float(t)) * (1.0 / np.cos(np.minimum(gam, math.pi / 2 - 1e-9)) - 1.0)
    sing = (miter > tol) & (gam > APEX_RATIO * nb)
    info = dict(apex=0, apex_part=0, apex_vert=-1)
    sing_c = np.zeros(len(cv), dtype=bool)
    if sing.any():
        # convex apex: the region's faces lie below the vertex's tangent cone (their centres on the -normal side)
        side = np.einsum("ij,ij->i", md.face_center[cf] - md.V[cv], rnorm[inv])
        lo = np.full(nR, np.inf)
        hi = np.full(nR, -np.inf)
        np.minimum.at(lo, inv, side)
        np.maximum.at(hi, inv, side)
        convex, concave = hi < 0, lo > 0
        overlap = (convex & (t > 0)) | (concave & (t < 0))
        part = sing & ~overlap
        if part.any():
            info["apex_part"] = int(part.sum())
            info["apex_vert"] = int(cv[np.flatnonzero(part[inv])[0]])
        sing = sing & overlap
        info["apex"] = int(sing.sum())
        sing_c = sing[inv]
    # constraint rows: (vertex, normal, rhs): one per (vertex, region) and per (boundary vertex, removed plane); a
    # singular region: one per facet
    rv = cv[~sing_c]
    rr = inv[~sing_c]
    pairs = np.unique(np.stack([rv, rr], axis=1), axis=0) if len(rv) else np.zeros((0, 2), dtype=np.int64)
    rows_v = [pairs[:, 0], cv[sing_c]]
    rows_n = [rnorm[pairs[:, 1]], fn[sing_c]]
    rows_b = [np.full(len(pairs), -float(t)), np.full(int(sing_c.sum()), -float(t))]
    planes_idx, planes = rim_planes
    be = np.flatnonzero((md.edge_nfaces == 1) & (planes_idx >= 0))
    if len(be):
        for vcol in (0, 1):
            rows_v.append(md.E[be, vcol])
            rows_n.append(planes[planes_idx[be]])
            rows_b.append(np.zeros(len(be)))
    RV = np.concatenate(rows_v)
    RN = np.concatenate(rows_n)
    RB = np.concatenate(rows_b)
    # duplicate constraints (the same plane twice at a vertex) collapse
    q = np.round(np.column_stack([RV, RN * 1e9, RB * 1e9]))
    _, uniq = np.unique(q, axis=0, return_index=True)
    uniq = np.sort(uniq)
    RV, RN, RB = RV[uniq], RN[uniq], RB[uniq]
    o = np.zeros((nV, 3))
    res = np.zeros(nV)
    order = np.argsort(RV, kind="stable")
    RV, RN, RB = RV[order], RN[order], RB[order]
    cnt = np.bincount(RV, minlength=nV)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    for m in np.unique(cnt[cnt > 0]):
        vs = np.flatnonzero(cnt == m)
        idx = start[vs][:, None] + np.arange(m)[None, :]
        A = RN[idx]                                   # (k, m, 3)
        bb = RB[idx]                                  # (k, m)
        P = np.linalg.pinv(A, rcond=1e-9)             # (k, 3, m)
        oo = np.einsum("kij,kj->ki", P, bb)
        o[vs] = oo
        res[vs] = np.abs(np.einsum("kmi,ki->km", A, oo) - bb).max(axis=1)
    return o, res, info


def _facet_allowance(V, V0, vid, inner, md, om, nrm, t):
    """per vertex of the shell (0 on the outer surface): how much closer than |t| an offset copy may lie to the FACETED original surface with no other feature in reach."""
    nV = md.n_verts
    Oa = np.zeros((nV, 3))
    Oa[vid[inner]] = V[inner] - V0[vid[inner]]
    cf, cv = md.corner_face, md.corner_vert
    k = ~om[cf]
    d = np.abs(np.einsum("ij,ij->i", nrm[cf[k]], Oa[cv[k]]))
    dmin = np.full(nV, np.inf)
    np.minimum.at(dmin, cv[k], d)
    a = np.where(np.isfinite(dmin), np.maximum(abs(float(t)) - dmin, 0.0), 0.0)
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    ke = ~(om[f0] & om[f1])                         # the edges of kept faces
    a1 = a.copy()
    np.maximum.at(a1, md.E[ke, 0], a[md.E[ke, 1]])
    np.maximum.at(a1, md.E[ke, 1], a[md.E[ke, 0]])
    out = np.zeros(len(V))
    out[inner] = a1[vid[inner]]
    return out


def _clearance(P, V0, md, om, t, tol, noise, allow=None):
    """(max |t| - distance to the kept original faces - the vertex's facet allowance, max wrong-side depth, vertices
    beyond the line) over the offset copies P (mathutils BVH trees of the original faces: the kept ones, and all of
    them for the side)"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    ls, lt, cv = md.loop_start, md.loop_total, md.corner_vert
    polys = [cv[ls[f]:ls[f] + lt[f]].tolist() for f in range(md.n_faces)]
    verts = [Vector(v) for v in V0.tolist()]
    kept = BVHTree.FromPolygons(verts, [p for f, p in enumerate(polys) if not om[f]], all_triangles=False,
                                epsilon=0.0)
    whole = BVHTree.FromPolygons(verts, polys, all_triangles=False, epsilon=0.0) if om.any() else kept
    want = -1.0 if t > 0 else 1.0                   # the copies' side of the original surface: inside for t > 0
    at = abs(float(t))
    gap = side = 0.0
    n_bad = 0
    al = np.zeros(len(P)) if allow is None else np.asarray(allow, dtype=np.float64)
    for q, aq in zip(P.tolist(), al.tolist()):
        v = Vector(q)
        loc, _n, _i, dist = kept.find_nearest(v)
        if loc is None:
            continue
        g = at - dist - aq
        bad = g > tol + noise
        gap = max(gap, g)
        loc2, n2, _i2, d2 = whole.find_nearest(v)
        if loc2 is not None and d2 > tol + noise:   # off the surface (a rim copy lies in a removed face)
            w = -want * float((v - loc2).dot(n2))   # > 0: on the wrong side
            side = max(side, w)
            bad = bad or w > noise
        n_bad += int(bad)
    return gap, side, n_bad


def _write(me, name, domain, dtype, values):
    from .. import edge_ops
    edge_ops._write_attr(me, name, domain, dtype, values)


def _remove(me, name):
    a = me.attributes.get(name)
    if a is not None:
        me.attributes.remove(a)


def _solidify(ob, t, mode, place=True):
    """apply the pinned SOLIDIFY modifier; returns the per-face class (0 the original faces, 1 the new offset faces,
    2 rims).  place=True (v1): Solidify builds the TOPOLOGY inward (offset -1, the original faces untouched); the new
    vertices are placed afterwards and, for t < 0, every face is reversed (BM_REVERSE: the original surface then
    bounds the cavity, the offset faces face outward).  place=False (the probe's pure-Solidify variants): offset -1 /
    +1 by the sign of t, Solidify's own positions"""
    import bpy
    me = ob.data
    n_mat = len(me.materials)
    added = 0
    while len(me.materials) < 3:
        me.materials.append(None)
        added += 1
    m = ob.modifiers.new("gf_shell", "SOLIDIFY")
    from .. import modpin
    modpin.pin(m)                                        # Blender 5.0.1's defaults first, then SOLIDIFY_V1
    for k, v in SOLIDIFY_V1[mode].items():
        setattr(m, k, v)
    m.thickness = float(abs(t))
    if place:
        m.offset = -1.0
    else:
        m.offset = -1.0 if t > 0 else 1.0
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=m.name)
    me = ob.data
    cls = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", cls)
    for _ in range(added):
        me.materials.pop()
    assert len(me.materials) == n_mat
    return cls


def shell_v1(x, t, *, open=None):  # noqa: A002  (the registry's keyword)
    """gf.shell(x, t, open=None) v1 (module docstring)"""
    return _shell(x, t, open, SHELL_MODE)


def _shell(x, t, open_sel, mode, report=None, place=True):
    """mode: the Solidify mode building the shell's TOPOLOGY (SOLIDIFY_V1); place: the new vertices are then put at
    their exact offset positions (offset_vectors; False = Solidify's own positions: the probe's 'solidify only'
    variants)"""
    import bmesh
    from .. import edge_ops
    W = "shell"
    t = _real(t, W, "t")
    if t == 0.0:
        raise ValueError("gf.shell: t must be non-zero (t > 0: walls inside the surface, t < 0: outside)")
    if open_sel is not None and not isinstance(open_sel, S.Sel):
        raise TypeError(f"gf.shell: open takes a gf.sel selector (FACE), got {type(open_sel).__name__}")
    if mode not in SOLIDIFY_V1:
        raise ValueError(f"gf.shell: mode {mode!r}")
    try:
        ob = edge_ops.realize(x)
    except TypeError as e:
        raise TypeError(f"gf.shell: x must be a mesh value ({e})") from None
    me = ob.data
    md = edge_ops.MeshData(me)
    rep = report if report is not None else {}
    if md.n_faces and bool((md.edge_nfaces == 0).any()):
        # loose edges / vertices bound no face (gf.lathe leaves its on-axis profile segment as a wire edge): not part
        # of the solid, dropped before the shell
        bm = bmesh.new()
        bm.from_mesh(me)
        loose_e = [e for e in bm.edges if not e.link_faces]
        bmesh.ops.delete(bm, geom=loose_e, **BM_DELETE_LOOSE_E)
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, **BM_DELETE_LOOSE_V)
        bm.to_mesh(me)
        bm.free()
        me.update()
        md = edge_ops.MeshData(me)
        rep["loose_dropped"] = len(loose_e)
    if md.n_faces == 0 or not bool((md.edge_nfaces == 2).all()):
        _refuse(W, "not_manifold", f"{int((md.edge_nfaces != 2).sum())} of {md.n_edges} edges without two faces",
                ob)
    vol = _signed_volume(md)
    if not vol > 0.0:
        _refuse(W, "inside_out", f"signed volume {vol:.3g}", ob)
    diag = md.diag()
    scale = float(np.abs(md.V).max()) if md.n_verts else 1.0
    tol = SHELL_TOL * diag
    noise = FLOAT_REL * max(scale, abs(t))
    # --- the open faces: each a plane (an n-gon's own vertices on its plane)
    om = np.zeros(md.n_faces, dtype=bool)
    if open_sel is not None:
        om = S.evaluate(open_sel, md, "FACE", tag_ids=dict(edge_ops._TAGS))
        if not om.any():
            _event(W, "empty_sel", repr(open_sel))
            edge_ops._drop_obj(ob)
            return x
        if om.all():
            _refuse(W, "open_all", "open selects every face", ob)
    nrm, ctr = _face_planes(md)
    for f in np.flatnonzero(om).tolist():
        s0, n0 = int(md.loop_start[f]), int(md.loop_total[f])
        if _plane_fit_err(md.V[md.corner_vert[s0:s0 + n0]], nrm[f], ctr[f]) > max(noise, 1e-7 * diag):
            _refuse(W, "open_nonplanar", f"open face {f} is not planar", ob)
    # --- the labelling ambiguity (edges soft only by inference), then the arc estimate (parting feature edges)
    soft = edge_ops.soft_mask(md)
    amb, ai, n_inf = shell_ambiguity(md, t, om, soft)
    rep.update(ambiguous=amb / diag if diag else 0.0, inferred_edges=n_inf)
    if amb > tol:
        _refuse(W, "ambiguous", f"{n_inf} edges soft only by inference (no construction labels); edge {ai}: the "
                                f"smooth and the sharp reading differ by {amb / diag:.2e} x diag (line {SHELL_TOL:g})",
                ob)
    est, ei, counts = estimate_shell(md, t, om, soft=soft)
    rep.update(estimate=est / diag if diag else 0.0, counts=counts, diag=diag, mode=mode, place=place)
    if est > tol:
        _refuse(W, "arc", f"estimated {est / diag:.2e} x diag at edge {ei} (line {SHELL_TOL:g})", ob)
    # --- bookkeeping attributes (island-internal), then delete the open faces
    _write(me, "_gfw_src", "FACE", "INT", np.arange(md.n_faces, dtype=np.int64))
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    ed = np.full(md.n_edges, -1, dtype=np.int64)        # per edge: the removed face beside it (its rim plane)
    m0, m1 = om[f0] & ~om[f1], om[f1] & ~om[f0]
    ed[m0] = f0[m0]
    ed[m1] = f1[m1]
    _write(me, "_gfw_open", "EDGE", "INT", ed)
    mats = np.zeros(md.n_faces, dtype=np.int64)
    me.polygons.foreach_get("material_index", mats)
    me.polygons.foreach_set("material_index", np.zeros(md.n_faces, dtype=np.int32))
    V0 = md.V.copy()                                     # the original positions, by original vertex index
    _write(me, "_gfw_vid", "POINT", "INT", np.arange(md.n_verts, dtype=np.int64))
    if om.any():
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(om).tolist()], **BM_DELETE)
        # vertices / edges only the removed faces used (a cap's inner vertices): no geometry of the shell
        loose_e = [e for e in bm.edges if not e.link_faces]
        if loose_e:
            bmesh.ops.delete(bm, geom=loose_e, **BM_DELETE_LOOSE_E)
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, **BM_DELETE_LOOSE_V)
        bm.to_mesh(me)
        bm.free()
        me.update()
    # --- the exact offset of every remaining vertex (before Solidify, on the opened mesh)
    O = None
    if place:
        md2 = edge_ops.MeshData(me)
        oe2 = np.empty(md2.n_edges, dtype=np.int64)
        me.attributes["_gfw_open"].data.foreach_get("value", oe2)
        vid2 = np.empty(md2.n_verts, dtype=np.int64)
        me.attributes["_gfw_vid"].data.foreach_get("value", vid2)
        o2, res2, info = offset_vectors(md2, t, (oe2, nrm), tol=tol)
        err = float(res2.max()) if len(res2) else 0.0
        big = float(np.linalg.norm(o2, axis=1).max()) if len(o2) else 0.0
        rep["offset_err"] = err / diag if diag else 0.0
        rep["offset_max"] = big / abs(t)
        rep["apex"] = info["apex"]
        if info["apex_part"]:
            _refuse(W, "apex", f"{info['apex_part']} singular points of smooth regions (a cone's apex, vertex "
                               f"{info['apex_vert']}) where the offset facets part: OCC's arc join is a sphere", ob)
        if err > tol + noise:
            _refuse(W, "offset", f"a vertex's offset planes do not meet: {err / diag:.2e} x diag (line "
                                 f"{SHELL_TOL:g})", ob)
        if big > 20.0 * abs(t):
            _refuse(W, "offset", f"a vertex moves {big / abs(t):.1f} x |t| (nearly parallel planes)", ob)
        O = np.zeros((md.n_verts, 3))
        O[vid2] = o2
    # --- Solidify (the shell's topology: offset copies, rims, flipped normals, attributes)
    cls = _solidify(ob, t, mode, place)
    me = ob.data
    nF = len(me.polygons)
    a = me.attributes
    src = np.empty(nF, dtype=np.int64)
    a["_gfw_src"].data.foreach_get("value", src)
    vid = np.empty(len(me.vertices), dtype=np.int64)
    a["_gfw_vid"].data.foreach_get("value", vid)
    V = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    ls = np.empty(nF, dtype=np.int64)
    lt = np.empty(nF, dtype=np.int64)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    cv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", cv)
    cf = np.repeat(np.arange(nF), lt)
    # the original surface stays the input's (NON_MANIFOLD's offset clamp moves it by 1e-5: restored)
    outer = np.zeros(len(V), dtype=bool)
    outer[cv[cls[cf] == 0]] = True
    moved = float(np.linalg.norm(V[outer] - V0[vid[outer]], axis=1).max()) if outer.any() else 0.0
    rep["outer_moved"] = moved
    if moved > 2e-5 * max(1.0, scale) + noise:
        _refuse(W, "moved", f"original surface moved {moved:.2e}", ob)
    V[outer] = V0[vid[outer]]
    if O is not None:
        inner = ~outer
        V[inner] = V0[vid[inner]] + O[vid[inner]]
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.update()
    if place and t < 0:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces), **BM_REVERSE)
        bm.to_mesh(me)
        bm.free()
        me.update()
    V = V.astype(np.float32).astype(np.float64)
    # --- verification: new faces on their source planes moved by t (smooth regions: within the arc line), rims
    # in the removed faces' planes, no folded face
    new = cls == 1
    if new.any():
        corner_new = new[cf]
        s_of = src[cf[corner_new]]
        r = np.abs(np.einsum("ij,ij->i", V[cv[corner_new]] - ctr[s_of], nrm[s_of]) + t)
        rep["plane_err"] = float(r.max()) / diag if diag else 0.0
        if not place and float(r.max()) > tol + noise:
            _refuse(W, "offset", f"new vertex {float(r.max()) / diag:.2e} x diag off its source plane", ob)
        # a FOLD: a new face turned over -- its area vector against its source face's normal (inward walls face
        # -n, outward walls +n) by more than FOLD_FRAC of the source face's area.  The area vector, not the unit
        # normal: a sliver (OCC / boolean tessellations: one corner near pi) has an ill-conditioned normal that a
        # 1e-7 move turns round while the face stays a sliver of the same (zero) area
        av = _area_vectors(V, cv, ls, lt)
        # cv / ls / lt are Solidify's (before the t < 0 reversal): its offset copies are wound against their sources
        want = -1.0 if (place or t > 0) else 1.0
        proj = np.einsum("ij,ij->i", av[new], nrm[src[new]]) * want
        area_src = np.linalg.norm(_area_vectors(V0, md.corner_vert, md.loop_start, md.loop_total), axis=1)[src[new]]
        bad = proj < -FOLD_FRAC * area_src
        rep["folded"] = int(bad.sum())
        if bad.any():
            # a fold narrower than the line is below the probe's resolution (OCC sphere poles: fans of slivers whose
            # averaged vertex normals cross: the overlap is the sliver's WIDTH, 2 area / longest edge of its source
            # face); a fold of a face wider than SHELL_TOL x diag is a real self-overlap
            fi = np.flatnonzero(new)[bad]
            span = 0.0
            for f, a_src in zip(fi.tolist(), area_src[bad].tolist()):
                P = V0[md.corner_vert[md.loop_start[src[f]]:md.loop_start[src[f]] + md.loop_total[src[f]]]]
                longest = float(np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1).max())
                span = max(span, 2.0 * a_src / max(longest, 1e-300))
            rep["fold_span"] = span / diag if diag else 0.0
            if span > tol:
                _refuse(W, "fold", f"{int(bad.sum())} new faces turned over, up to {span / diag:.2e} x diag wide (the "
                                   f"wall is thicker than the part or a convex smooth region's radius)", ob)
            _event(W, "fold_below_line", f"{int(bad.sum())} faces, {span / diag:.2e} x diag")
    # --- clearance: every offset copy at least |t| from the KEPT original faces (closer = the wall is thicker than a
    # feature there: OCC trims what the plane offsets cannot), and on the wall's side of the CLOSED original surface
    # (inside for t > 0).  A wall thicker than the whole part turns the copies inside out in two directions at once,
    # which keeps every face's winding (the fold test passes) and puts the copies beyond the far side, outside the part
    inner = ~outer
    if inner.any():
        allow = _facet_allowance(V, V0, vid, inner, md, om, nrm, t)
        rep["facet_allowance"] = float(allow.max()) / diag if diag else 0.0
        gap, side, n_bad = _clearance(V[inner], V0, md, om, t, tol, noise, allow[inner])
        rep["clearance_gap"] = gap / diag if diag else 0.0
        rep["wrong_side"] = side / diag if diag else 0.0
        if n_bad:
            _refuse(W, "thick", f"{n_bad} offset vertices closer than |t| to the part or on its wrong side (up to "
                                f"{max(gap, side) / diag:.2e} x diag): the wall is thicker than a feature", ob)
    rim = cls == 2
    if rim.any():
        oe = np.empty(len(me.edges), dtype=np.int64)
        a["_gfw_open"].data.foreach_get("value", oe)
        E = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", E)
        E = E.reshape(-1, 2)
        ce = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("edge_index", ce)
        rerr = 0.0
        for f in np.flatnonzero(rim).tolist():
            es = ce[ls[f]:ls[f] + lt[f]]
            k = [e for e in es.tolist() if oe[e] >= 0 and outer[E[e]].all()]
            if not k:
                _refuse(W, "rim", f"rim face {f} has no original boundary edge", ob)
            df = int(oe[k[0]])
            vs = cv[ls[f]:ls[f] + lt[f]]
            rerr = max(rerr, _plane_fit_err(V[vs], nrm[df], ctr[df]))
        rep["rim_err"] = rerr / diag if diag else 0.0
        if rerr > tol + noise:
            _refuse(W, "rim", f"rim vertex {rerr / diag:.2e} x diag off the removed face's plane", ob)
    # --- attributes (module docstring)
    _shell_attrs(me, cls, src, mats)
    for nm in ("_gfw_src", "_gfw_open", "_gfw_vid"):
        _remove(me, nm)
    me.update()
    _canon(me)
    rep["faces"] = dict(outer=int((cls == 0).sum()), new=int(new.sum()), rim=int(rim.sum()))
    return edge_ops.handback(ob)


def _shell_attrs(me, cls, src, mats):
    from .. import edge_ops
    md = edge_ops.MeshData(me)
    nF = md.n_faces
    me.polygons.foreach_set("material_index", mats[src].astype(np.int32))
    new, rim = cls == 1, cls == 2
    for nm in ("gf_tag", "gf_seg", "gf_role"):
        cur = md.face_int(nm)
        if cur is not None:
            cur = cur.copy()
            cur[new | rim] = 0
            _write(me, nm, "FACE", "INT", cur)
    g = md.face_int("gf_sg")
    if g is not None:
        g = g.copy()
        olds = np.unique(g[new & (g > 0)])
        if len(olds):
            ids = edge_ops.new_groups(len(olds))
            lut = dict(zip(olds.tolist(), ids.tolist()))
            g[new & (g > 0)] = [lut[v] for v in g[new & (g > 0)].tolist()]
        g[rim] = -1
        _write(me, "gf_sg", "FACE", "INT", g)
        for nm in ("gf_sga", "gf_sgt"):
            v = md.face_float(nm)
            if v is not None:
                v = v.copy()
                v[rim] = 0.0
                _write(me, nm, "FACE", "FLOAT", v)
    crv = md.face_int("gf_crv")
    if crv is not None or rim.any():
        crv = np.zeros(nF, dtype=np.int64) if crv is None else crv.copy()
        crv[rim] = -1
        _write(me, "gf_crv", "FACE", "INT", crv)
        for nm in ("gf_cax", "gf_cax2"):
            v = md.face_vec(nm)
            if v is not None:
                v = v.copy()
                v[rim] = 0.0
                _write(me, nm, "FACE", "FLOAT_VECTOR", v)
            elif nm == "gf_cax":
                _write(me, nm, "FACE", "FLOAT_VECTOR", np.zeros((nF, 3)))
    seam = md.edge_bool("gf_seam")
    if seam is not None:
        outer_e = np.zeros(md.n_edges, dtype=bool)
        oc = np.flatnonzero((cls == 0)[md.corner_face])
        outer_e[md.corner_edge[oc]] = True
        a = me.attributes.get("gf_seam")
        vals = (seam & outer_e).tolist()
        if a.data_type == "BOOLEAN":
            a.data.foreach_set("value", vals)
        else:
            a.data.foreach_set("value", [float(v) for v in vals])


# ================================================================================================ shell v2
# shell@v2: OCC's ARC join where v1 refuses for a geometric limit of the miter
# construction.  v2 = v1 bit for bit wherever v1 accepts (v1 runs first, its events buffered); on a V2_FALLBACK refusal
# the shell is rebuilt as an EXACT Boolean of simple closed operands, each inside the r-neighbourhood (r = |t|) of the
# kept surface on the wall's side:
#   slab    per smooth region (faces joined across soft / coplanar edges, the v1 regions): the region's faces and their
#           exact offsets (each corner moved by its region's offset o = -t n, n the corner-angle weighted region normal
#           at the vertex; a singular point whose facets overlap: their planes' intersection, as v1) + side walls.  At
#           a rim (an edge beside an open face) of an INWARD shell the region is extended in its tangent plane until
#           its offset reaches the open face's plane (OCC extends the offset face to the removed face's plane)
#   pipe    per PARTING feature edge (concave for t > 0, convex for t < 0): the circular sector of radius r about the
#           edge from one face's offset to the other's (the arc join; ceil(angle / 2 pi x ARC_SEGS) segments, the gf
#           circle resolution), its ends in the planes of the two offsets at each vertex (consecutive pipes along a
#           smooth feature curve share their end sector: a mitred tube); at an inward rim it is extended past the
#           open face's plane
#   ball    per vertex whose kept feature edges all part and whose pipes do not pair up (a convex corner outward, a
#           concave corner inward; an apex where the facets part): the sector of the radius-r ball over the cyclic
#           polygon of the regions' offset directions (its boundary arcs = the pipes' end arcs)
# U = the union of the operands (one mesh, EXACT self union); t > 0: S = x ^ U (walls inside: rims = the open faces'
# parts); t < 0: S = U - x (outward walls; open faces only where every rim is square: see SEMANTICS_V2).  Then the
# distance law is CHECKED on the result (every vertex off the original surface lies |t| from the kept faces within
# SHELL_TOL x diag, less a smooth region's facet allowance; every face is an original, offset, pipe, ball or rim face;
# a closed 2-manifold): refuse:shell(<reason>) otherwise.
V2_FALLBACK = ("arc", "fold", "thick", "apex", "offset")     # v1 refusals the arc-join lowering takes over
ARC_SEGS = 64
EXT_MAX = 20.0            # x |t|: the longest rim extension of a slab / pipe (inward open shells)
EXT_MARGIN = 0.25         # x |t|: an extension reaches this far past the open face's plane (x clips it)
BOOL_V2 = dict(solver="EXACT", use_self=True, use_hole_tolerant=False)
FIT_TOL = 1e-3            # x diag: a labelled smooth region's normal lines within this of the fitted axis / centre
CLEAN_REL = 2e-7          # x max(diag, |coordinate|): the post-Boolean merge distance (float32 cracks)
SLIVER_AREA = 1.0         # x (SHELL_TOL x diag)^2: an exposed operand face smaller than this is a junction sliver
V2_CLS = {"orig": 0, "new": 1, "rim": 2, "inner": 3, "pipe": 4, "ball": 5}
LAST_V2 = {}              # the last shell_v2 call's report (probes)
DEBUG_DUMP = None         # dev: a path -> the operand mesh of the next v2 build saved there (npz)
_EVBUF = None             # v2: v1's events are buffered while it runs (dropped when v2 takes over)
# test-only hooks (NOT read from the environment, so a stray variable cannot change a production
# result under an unchanged executor stamp).  Set by the identity / probe harnesses in-process only
# (an identity harness prepends the assignment to its v1 copies of the texts):
#   v2_off    shell@v2 -> exactly shell@v1 (identity runs)
#   force_v2  the arc-join lowering even where v1 accepts (dev / probes)
TEST_HOOKS = {"v2_off": False, "force_v2": False}


def _nseg(ang):
    """segments of an arc join of `ang` radians (the gf circle rule: ARC_SEGS per turn, ARC_RES_SNAP slack)"""
    return max(1, int(math.ceil(ang / (2.0 * math.pi) * ARC_SEGS - ARC_RES_SNAP)))


def _slerp_dirs(d0, d1, n):
    """n + 1 unit vectors along the short great arc from d0 to d1 (both unit), endpoints exact"""
    c = float(np.clip(d0 @ d1, -1.0, 1.0))
    w = math.acos(c)
    out = np.empty((n + 1, 3))
    out[0], out[n] = d0, d1
    if n > 1:
        k = np.arange(1, n) / n
        s = math.sin(w)
        out[1:n] = (np.sin((1.0 - k) * w)[:, None] * d0 + np.sin(k * w)[:, None] * d1) / s
        out[1:n] /= np.linalg.norm(out[1:n], axis=1, keepdims=True)
    return out


def _corner_lut(md):
    nV = md.n_verts
    key = md.corner_face * nV + md.corner_vert
    order = np.argsort(key, kind="stable")
    skey = key[order]

    def corner_of(f, v):
        k = np.asarray(f) * nV + np.asarray(v)
        i = np.searchsorted(skey, k)
        return order[np.minimum(i, len(order) - 1)]
    return corner_of


def _v2_regions(md, t, om, soft, tol):
    """per KEPT corner: its region-at-vertex id (corner components joined across join edges at a shared vertex, as
    v1's offset_vectors), per id the unit region normal and the offset vector o; singular points (APEX_RATIO): where
    the facets overlap o = their planes' intersection (exact), where they part the id is returned in `apex_part`
    (a ball there).  Also the face-level region of every kept face."""
    from .. import edge_ops
    cf, cv = md.corner_face, md.corner_vert
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    kept_e = two & ~om[f0] & ~om[f1]
    join = kept_e & (soft | (md.edge_angle <= 1e-6))
    corner_of = _corner_lut(md)
    e_idx = np.flatnonzero(join)
    ja, jb = [], []
    for vcol in (0, 1):
        v = md.E[e_idx, vcol]
        ja.append(corner_of(f0[e_idx], v))
        jb.append(corner_of(f1[e_idx], v))
    comp = edge_ops._components(len(cv), np.concatenate(ja) if ja else np.zeros(0, np.int64),
                                np.concatenate(jb) if jb else np.zeros(0, np.int64))
    alpha = _corner_angles(md)
    kc = ~om[cf]
    rn = np.zeros((len(cv), 3))
    np.add.at(rn, comp[kc], alpha[kc, None] * md.face_normal[cf[kc]])
    nrm = rn / np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-300)
    o = -float(t) * nrm                                      # per root id (rows of non-roots unused)
    # singular points (v1's apex rule, restricted to kept corners)
    fn = md.face_normal[cf]
    g = np.arccos(np.clip(np.einsum("ij,ij->i", fn, nrm[comp]), -1.0, 1.0))
    wsum = np.zeros(len(cv))
    gsum = np.zeros(len(cv))
    np.add.at(wsum, comp[kc], alpha[kc])
    np.add.at(gsum, comp[kc], alpha[kc] * g[kc])
    gam = gsum / np.maximum(wsum, 1e-300)
    gc = np.where(kc, gam[comp], 0.0)
    nF = md.n_faces
    top1 = np.full(nF, -1.0)
    np.maximum.at(top1, cf, gc)
    is1 = gc >= top1[cf]
    n1 = np.bincount(cf, weights=is1.astype(float), minlength=nF)
    top2 = np.full(nF, -1.0)
    np.maximum.at(top2, cf[~is1], gc[~is1])
    other = np.where(is1 & (n1[cf] < 1.5), top2[cf], top1[cf])
    nb = np.zeros(len(cv))
    np.maximum.at(nb, comp[kc], np.maximum(other[kc], 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        miter = abs(float(t)) * (1.0 / np.cos(np.minimum(gam, math.pi / 2 - 1e-9)) - 1.0)
    roots = np.unique(comp[kc])
    sing = np.zeros(len(cv), dtype=bool)
    sing[roots] = (miter[roots] > tol) & (gam[roots] > APEX_RATIO * nb[roots])
    apex_part = []
    for r in np.flatnonzero(sing).tolist():
        cs = np.flatnonzero(kc & (comp == r))
        side = (md.face_center[cf[cs]] - md.V[cv[cs]]) @ nrm[r]
        convex, concave = bool(side.max() < 0), bool(side.min() > 0)
        if (convex and t > 0) or (concave and t < 0):
            A = fn[cs]
            o[r] = np.linalg.pinv(A, rcond=1e-9) @ np.full(len(cs), -float(t))
        else:
            apex_part.append(r)
    # face-level regions
    ef = np.flatnonzero(join)
    freg = edge_ops._components(nF, f0[ef], f1[ef])
    # a smooth region whose faces carry a construction fact (gf_crv 1: swept by a circle about one axis direction,
    # gf_cax; gf_crv 2: on a sphere) gets its TRUE surface normals: the axis line (or centre) fitted by least squares
    # to the faces' normal lines (a surface of revolution's normals meet its axis), each vertex normal projected into
    # its meridian plane (sphere: radial).  The facet average at a vertex where the region ends on a boolean seam sees
    # only the facets on one side; its error times |t| folds the offset along a seam polyline finer than the wall
    nfit = _fit_region_normals(md, om, comp, cf, cv, kc, nrm, freg, sing, tol)
    for r_ in nfit:
        o[r_] = -float(t) * nrm[r_]
    return dict(comp=comp, nrm=nrm, o=o, join=join, kept_e=kept_e, apex_part=apex_part, freg=freg,
                corner_of=corner_of, fitted=len(nfit))


def _fit_region_normals(md, om, comp, cf, cv, kc, nrm, freg, sing, tol):
    """module comment in _v2_regions: nrm (per corner-component root) replaced in place for the corners of labelled
    smooth regions whose fit is clean (the faces' normal lines within FIT_TOL x diag of the fitted axis / centre);
    returns the roots changed"""
    crv = md.face_int("gf_crv")
    if crv is None:
        return []
    cax = md.face_vec("gf_cax")
    diag = md.diag()
    out = []
    kf = np.flatnonzero(~om)
    regs = {}
    for f in kf.tolist():
        regs.setdefault(int(freg[f]), []).append(f)
    for g, faces in regs.items():
        if len(faces) < 3:
            continue
        faces = np.asarray(faces)
        kinds = set(crv[faces].tolist())
        P, N = md.face_center[faces], md.face_normal[faces]
        cs = np.flatnonzero(kc & np.isin(cf, faces))
        roots = np.unique(comp[cs])
        roots = roots[~sing[roots]]
        if not len(roots):
            continue
        V = md.V[cv[roots]]
        if kinds == {1} and cax is not None:
            A = cax[faces]
            An = np.linalg.norm(A, axis=1)
            if float(An.min()) < 1e-9:
                continue
            A = A / An[:, None]
            a = A[0]
            if float(np.abs(A @ a).min()) < 1.0 - 1e-6:
                continue                                     # not one axis direction
            # in the plane normal to a: each face's normal line projected; the axis point c minimises the squared
            # distances to those lines
            u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            w = np.cross(a, u)
            p2 = np.stack([P @ u, P @ w], axis=1)
            n2 = np.stack([N @ u, N @ w], axis=1)
            ln = np.linalg.norm(n2, axis=1)
            k = ln > 1e-6
            if k.sum() < 3:
                continue
            m2 = np.stack([-n2[k, 1], n2[k, 0]], axis=1) / ln[k, None]      # unit normals of the 2-D lines
            Mx = m2.T @ m2
            if np.linalg.cond(Mx) > 1e8:
                continue
            c2 = np.linalg.solve(Mx, m2.T @ np.einsum("ij,ij->i", m2, p2[k]))
            res = np.abs(np.einsum("ij,ij->i", m2, p2[k] - c2))
            # a facet's normal line meets the axis only through its mid-line: allow each face its own half width
            hw = np.array([float(np.linalg.norm(np.stack([md.V[cv[md.loop_start[f]:md.loop_start[f] + md.loop_total[f]]]
                                                            @ u, md.V[cv[md.loop_start[f]:md.loop_start[f] +
                                                                         md.loop_total[f]]] @ w], axis=1)
                                                  - p2[j], axis=1).max()) for j, f in enumerate(faces)])[k]
            if float((res - hw).max()) > FIT_TOL * diag:
                continue
            c3 = c2[0] * u + c2[1] * w
            d = V - c3
            d -= (d @ a)[:, None] * a[None]
            dn = np.linalg.norm(d, axis=1)
            if float(dn.min()) < 1e-9 * diag:
                continue                                     # a vertex on the axis (an apex): leave it
            ur = d / dn[:, None]
            mt = np.cross(a, ur)                              # the tangential direction about the axis
            n0 = nrm[roots]
            n1 = n0 - np.einsum("ij,ij->i", n0, mt)[:, None] * mt
            n1n = np.linalg.norm(n1, axis=1)
            if float(n1n.min()) < 0.5:
                continue
            nrm[roots] = n1 / n1n[:, None]
            out += roots.tolist()
        elif kinds == {2}:
            Mx = np.zeros((3, 3))
            b = np.zeros(3)
            for p_, n_ in zip(P, N):
                Q = np.eye(3) - np.outer(n_, n_)
                Mx += Q
                b += Q @ p_
            if np.linalg.cond(Mx) > 1e8:
                continue
            c3 = np.linalg.solve(Mx, b)
            res = np.linalg.norm(np.cross(P - c3, N), axis=1)
            if float(res.max()) > FIT_TOL * diag:
                continue
            d = V - c3
            dn = np.linalg.norm(d, axis=1)
            if float(dn.min()) < 1e-9 * diag:
                continue
            n1 = d / dn[:, None]
            n1 *= np.sign(np.einsum("ij,ij->i", n1, nrm[roots]))[:, None]
            nrm[roots] = n1
            out += roots.tolist()
    return out


def _fan(md, v, out_edge_corner):
    """the corners at vertex v in fan order (crossing each corner's IN edge to the next face), as far as the fan
    goes; (corners, closed)"""
    cs = out_edge_corner[v]                                   # {edge: corner at v whose OUT edge it is}
    prev = md._prev
    start = next(iter(cs.values()))
    seq, c, closed = [], start, False
    for _ in range(len(cs) + 1):
        seq.append(c)
        e_in = int(md.corner_edge[prev[c]])
        nxt = cs.get(e_in)
        if nxt is None:
            break
        if nxt == start:
            closed = True
            break
        c = nxt
    if not closed:                                            # open fan: walk back from the start
        c = start
        back = {int(md.corner_edge[prev[cc]]): cc for cc in cs.values()}
        while True:
            e_out = int(md.corner_edge[c])
            pc = back.get(e_out)
            if pc is None or pc in seq:
                break
            seq.insert(0, pc)
            c = pc
    return seq, closed


class _Ops:
    """the operand mesh: float64 vertices, polygons, per polygon (class, source face)"""

    def __init__(self):
        self.V, self.F, self.cls, self.src = [], [], [], []
        self.nv = 0

    def verts(self, P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        i0 = self.nv
        self.V.append(P)
        self.nv += len(P)
        return np.arange(i0, i0 + len(P))

    def face(self, idx, cls, src=-1):
        self.F.append([int(i) for i in idx])
        self.cls.append(cls)
        self.src.append(src)

    def begin(self):
        return len(self.F), self.nv

    def orient(self, mark):
        """make the operand built since `mark` (a closed solid) positively oriented (signed volume > 0)"""
        f0, v0 = mark
        if f0 == len(self.F):
            return 0.0
        V = np.concatenate(self.V)
        vol = 0.0
        for f in self.F[f0:]:
            a = V[f[0]]
            for j in range(1, len(f) - 1):
                vol += float(np.dot(a, np.cross(V[f[j]], V[f[j + 1]])))
        if vol < 0:
            for k in range(f0, len(self.F)):
                self.F[k] = self.F[k][::-1]
        return abs(vol) / 6.0


def _ops_cancel(ops):
    """drop every pair of operand faces with the same vertices (exact float32 positions) and opposite orientation: two
    operands glued along a shared face become one solid (the EXACT Boolean keeps coincident opposite faces)"""
    V = np.concatenate(ops.V).astype(np.float32)
    _, weld = np.unique(V, axis=0, return_inverse=True)
    weld = weld.ravel()
    seen = {}
    dead = set()
    for i, f in enumerate(ops.F):
        g = [int(weld[j]) for j in f]
        k = g.index(min(g))
        can = tuple(g[k:] + g[:k])
        r = g[::-1]
        k2 = r.index(min(r))
        rev = tuple(r[k2:] + r[:k2])
        j = seen.get(rev)
        if j is not None and j not in dead:
            dead.update((i, j))
            seen.pop(rev, None)
            continue
        seen.setdefault(can, i)
    if dead:
        keep = [i for i in range(len(ops.F)) if i not in dead]
        ops.F = [ops.F[i] for i in keep]
        ops.cls = [ops.cls[i] for i in keep]
        ops.src = [ops.src[i] for i in keep]
    return len(dead)


def _zip(A, B):
    """triangles between two polylines A (indices) and B with matching ends (A[0] ~ B[0], A[-1] ~ B[-1])"""
    out = []
    i = j = 0
    na, nb = len(A) - 1, len(B) - 1
    while i < na or j < nb:
        if j >= nb or (i < na and (i + 1) / max(na, 1) <= (j + 1) / max(nb, 1)):
            out.append((A[i], A[i + 1], B[j]))
            i += 1
        else:
            out.append((A[i], B[j + 1], B[j]))
            j += 1
    return out


def _shell_v2_build(md, t, om, soft, tol, noise, rep):
    """the operands (module comment 'shell v2') -> _Ops, info; raises Refused for a configuration v2 does not build.
    Operands that touch share their vertices and are GLUED (the shared face dropped from both: _ops_cancel), so the
    EXACT Boolean only meets genuine overlaps: it keeps coincident float32 faces as fins"""
    W = "shell"
    r = abs(float(t))
    diag = md.diag()
    R = _v2_regions(md, t, om, soft, tol)
    comp, o, freg, corner_of, nrm = R["comp"], R["o"], R["freg"], R["corner_of"], R["nrm"]
    cf, cv = md.corner_face, md.corner_vert
    two = md.edge_nfaces == 2
    f0, f1 = np.maximum(md.ef0, 0), np.maximum(md.ef1, 0)
    kept_e = R["kept_e"]
    feat = kept_e & ~R["join"]
    parting = feat & (md.edge_convex if t < 0 else ~md.edge_convex)
    overlap = feat & ~parting
    rim_e = two & (om[f0] != om[f1])
    rim_plane = np.where(om[f0], f0, f1)
    rem_at, edges_at = {}, {}
    for c in np.flatnonzero(om[cf]).tolist():
        rem_at.setdefault(int(cv[c]), set()).add(int(cf[c]))
    for e in range(md.n_edges):
        edges_at.setdefault(int(md.E[e, 0]), []).append(e)
        edges_at.setdefault(int(md.E[e, 1]), []).append(e)
    prev = np.empty_like(md.corner_next)
    prev[md.corner_next] = np.arange(len(md.corner_next))
    md._prev = prev
    ops = _Ops()
    info = dict(pipes=0, balls=0, slabs=0, ext=0, mixed=0)
    VID = {}                                    # shared vertices: ('v', vertex) | ('c', vertex, region) | arcs

    def vid(key, pos):
        i = VID.get(key)
        if i is None:
            i = VID[key] = int(ops.verts(pos)[0])
        return i
    # --- rim extensions (module comment): inward -> to the removed planes + EXT_MARGIN |t|; outward -> square only
    rim_v = {}
    if om.any():
        for e in np.flatnonzero(rim_e).tolist():
            fk = int(f1[e]) if om[f0[e]] else int(f0[e])
            a, b = int(md.E[e, 0]), int(md.E[e, 1])
            ca, cb = int(corner_of(fk, a)), int(corner_of(fk, b))
            p, q = (a, b) if int(cv[md.corner_next[ca]]) == b else (b, a)
            perp = np.cross(md.V[q] - md.V[p], md.face_normal[fk])
            perp /= max(float(np.linalg.norm(perp)), 1e-300)
            for vv, cc in ((a, ca), (b, cb)):
                d = rim_v.setdefault((vv, int(comp[cc])), dict(perp=np.zeros(3), planes=set()))
                d["perp"] += perp
                d["planes"].add(int(rim_plane[e]))
    ext = {}
    for (vv, rid), d in rim_v.items():
        n = nrm[rid]
        g = d["perp"] - (d["perp"] @ n) * n
        gn = float(np.linalg.norm(g))
        if gn < 1e-9:
            _refuse(W, "rim", f"vertex {vv}: no extension direction across its rim")
        g /= gn
        need = 0.0
        q = md.V[vv] + o[rid]
        for fo in d["planes"]:
            no, po = md.face_normal[fo], md.face_center[fo]
            h = float(no @ (q - po))
            if t > 0:
                if h < -noise:
                    s = float(no @ g)
                    if s <= 1e-9:
                        _refuse(W, "rim", f"vertex {vv}: the offset cannot reach the open face's plane")
                    need = max(need, -h / s)
            elif abs(h) > noise + 1e-9 * r:
                _refuse(W, "rim", f"vertex {vv}: an outward shell's rim off the open face's plane by "
                                  f"{abs(h) / max(diag, 1e-300):.2e} x diag (square rims only)")
        if need > EXT_MAX * r:
            _refuse(W, "rim", f"vertex {vv}: a rim extension of {need / r:.1f} |t| (line {EXT_MAX:g})")
        if t > 0:
            ext[(vv, rid)] = g * (need + EXT_MARGIN * r)
    info["ext"] = len(ext)
    # --- slabs: one per face-level region (its faces, their exact copies, side walls; rim strips first)
    kept_f = np.flatnonzero(~om)
    by_reg = {}
    for f in kept_f.tolist():
        by_reg.setdefault(int(freg[f]), []).append(f)
    ls, lt = md.loop_start, md.loop_total

    def kpos(k):
        return md.V[k[1]] if k[0] == "v" else md.V[k[1]] + ext[(k[1], k[2])]

    def kid(k):
        return vid(k if k[0] == "v" else ("e",) + tuple(k[1:]), kpos(k))

    def cid(k, rid):
        return vid(("c", k, rid), kpos(k) + o[rid])
    for rg, faces in by_reg.items():
        polys = []
        for f in faces:
            cs = range(int(ls[f]), int(ls[f] + lt[f]))
            polys.append(([("v", int(cv[c])) for c in cs], [int(comp[c]) for c in cs], f))

        def halves(pl):
            h = {}
            for keys, rs, f in pl:
                for j in range(len(keys)):
                    h[(keys[j], keys[(j + 1) % len(keys)])] = (rs[j], rs[(j + 1) % len(keys)], f)
            return h
        if ext:
            H0 = halves(polys)
            for (kp, kq), (rp, rq, f) in list(H0.items()):
                p, q = kp[1], kq[1]
                ep, eq = (p, rp) in ext, (q, rq) in ext
                if (kq, kp) in H0 or not (ep or eq):
                    continue
                keys, rs = [kq, kp], [rq, rp]
                if ep:
                    keys.append(("e", p, rp))
                    rs.append(rp)
                if eq:
                    keys.append(("e", q, rq))
                    rs.append(rq)
                polys.append((keys, rs, f))
        mark = ops.begin()
        for keys, rs, f in polys:
            top = [kid(k) for k in keys]
            cop = [cid(k, rr) for k, rr in zip(keys, rs)]
            oc_ = V2_CLS["orig"] if all(k[0] == "v" for k in keys) else V2_CLS["inner"]
            if t > 0:
                ops.face(top, oc_, f)
                ops.face(cop[::-1], V2_CLS["new"], f)
            else:
                ops.face(top[::-1], oc_, f)
                ops.face(cop, V2_CLS["new"], f)
            # fold: a copy turned over (the wall is thicker than a convex smooth region's radius)
            P0 = np.array([kpos(k) for k in keys])
            P1 = P0 + o[rs]
            a0 = _area_vectors(P0, np.arange(len(P0)), np.array([0]), np.array([len(P0)]))[0]
            a1 = _area_vectors(P1, np.arange(len(P1)), np.array([0]), np.array([len(P1)]))[0]
            if float(a0 @ a1) < -FOLD_FRAC * float(a0 @ a0) and float(np.linalg.norm(a1)) > tol * tol:
                _refuse(W, "fold", f"region {rg}: the offset of face {f} turned over")
        H = halves(polys)
        for (kp, kq), (rp, rq, f) in H.items():
            if (kq, kp) in H:
                continue
            A, B, Ac, Bc = kid(kp), kid(kq), cid(kp, rp), cid(kq, rq)
            ops.face([B, A, Ac, Bc] if t > 0 else [A, B, Bc, Ac], V2_CLS["inner"], f)
            # a wall turned over: its copy edge runs against its edge (a seam polyline the offset folds)
            if kp[0] == "v" and kq[0] == "v":
                ev = md.V[kq[1]] - md.V[kp[1]]
                ec = (md.V[kq[1]] + o[rq]) - (md.V[kp[1]] + o[rp])
                if float(ev @ ec) <= 0.0 and float(np.linalg.norm(ev)) > 0:
                    _refuse(W, "seam", f"region {rg}: the offset of its boundary edge {kp[1]}-{kq[1]} runs backwards "
                                       "(a seam polyline finer than the wall folds the offset)")
        vol = ops.orient(mark)
        info["slabs"] += 1
        if vol <= 0.0:
            _refuse(W, "fold", f"region {rg}: an empty slab")
    # --- pipes: per parting edge the sector prism between the two regions' offsets at each end (exact ends = the
    # slabs' copy vertices); consecutive pipes of a smooth feature curve share their end arcs (glued below)
    arcs = {}

    def arc_ids(vv, ra, rb):
        k = (vv, min(ra, rb), max(ra, rb))
        if k not in arcs:
            lo, hi = k[1], k[2]
            dl_, dh = o[lo] / max(float(np.linalg.norm(o[lo])), 1e-300), o[hi] / max(float(np.linalg.norm(o[hi])),
                                                                                       1e-300)
            ang = math.acos(float(np.clip(dl_ @ dh, -1.0, 1.0)))
            if ang > math.pi - 1e-6:
                _refuse(W, "arc", f"vertex {vv}: an arc join of {math.degrees(ang):.1f} deg (a knife edge)")
            n = _nseg(ang)
            D = _slerp_dirs(dl_, dh, n)
            ids = [cid(("v", vv), lo)]
            for j in range(1, n):
                ids.append(vid(("a", vv, lo, hi, j), md.V[vv] + r * D[j]))
            ids.append(cid(("v", vv), hi))
            arcs[k] = ids
        ids = arcs[k]
        return ids if ra <= rb else ids[::-1]
    use, caps, dead = {}, {}, set()
    V_ = None
    pe = np.flatnonzero(parting)
    for e in pe.tolist():
        a, b = int(md.E[e, 0]), int(md.E[e, 1])
        fa, fb = int(f0[e]), int(f1[e])
        ra0, ra1 = int(comp[corner_of(fa, a)]), int(comp[corner_of(fb, a)])
        rb0, rb1 = int(comp[corner_of(fa, b)]), int(comp[corner_of(fb, b)])
        if ra0 == ra1 or rb0 == rb1:
            _refuse(W, "arc", f"edge {e}: a parting edge inside one region")
        for vv, k in ((a, (min(ra0, ra1), max(ra0, ra1))), (b, (min(rb0, rb1), max(rb0, rb1)))):
            use.setdefault(vv, {}).setdefault(k, []).append(e)
        ends = []
        for vv, ww, r0, r1 in ((a, b, ra0, ra1), (b, a, rb0, rb1)):
            A = arc_ids(vv, r0, r1)
            ctr = vid(("v", vv), md.V[vv])
            # rim (inward): the end shifted past the removed plane (+ EXT_MARGIN |t|), fresh vertices, no glue
            if t > 0 and rem_at.get(vv):
                P = np.concatenate(ops.V)[A] if V_ is None else None
                P = np.array([np.concatenate(ops.V)[i] for i in A])
                dout = md.V[vv] - md.V[ww]
                dout /= max(float(np.linalg.norm(dout)), 1e-300)
                need = 0.0
                for fo in rem_at[vv]:
                    no, po = md.face_normal[fo], md.face_center[fo]
                    h = (P - po) @ no
                    s = float(no @ dout)
                    if (h < -noise).any():
                        if s <= 1e-9:
                            _refuse(W, "rim", f"edge {e}: its arc join cannot reach the open face's plane")
                        need = max(need, float((-h).max()) / s)
                if need > EXT_MAX * r:
                    _refuse(W, "rim", f"edge {e}: an arc-join extension of {need / r:.1f} |t|")
                sh = dout * (need + EXT_MARGIN * r)
                ii = ops.verts(np.vstack([(md.V[vv] + sh)[None], P + sh]))
                ends.append((int(ii[0]), [int(i) for i in ii[1:]], None, True))
            else:
                if t < 0 and rem_at.get(vv):
                    P = np.array([np.concatenate(ops.V)[i] for i in A])
                    for fo in rem_at[vv]:
                        h = (P - md.face_center[fo]) @ md.face_normal[fo]
                        if (h > noise + 1e-9 * r).any():
                            _refuse(W, "rim", f"edge {e}: an outward arc join crosses the open face's plane")
                ends.append((ctr, A, (vv, min(r0, r1), max(r0, r1)), False))
        (ca_, A, ka, sa), (cb_, B, kb, sb) = ends
        # fold: the prism's arcs must run with the edge (a seam polyline the tube folds over)
        Vn = np.concatenate(ops.V)
        ev = md.V[b] - md.V[a]
        if len(A) == len(B) and float(((Vn[B] - Vn[A]) @ ev).min()) <= 0.0:
            _refuse(W, "seam", f"edge {e}: its arc join folds (end sectors cross within |t|: a seam polyline finer "
                               "than the wall)")
        mark = ops.begin()
        caps.setdefault(ka, []).append(len(ops.F))
        ops.face(([ca_] + A)[::-1], V2_CLS["inner"], -1)
        caps.setdefault(kb, []).append(len(ops.F))
        ops.face([cb_] + B, V2_CLS["inner"], -1)
        ops.face([ca_, A[0], B[0], cb_], V2_CLS["inner"], -1)
        for tri in _zip(A, B):
            ops.face(tri, V2_CLS["pipe"], fa)
        ops.face([A[-1], ca_, cb_, B[-1]], V2_CLS["inner"], -1)
        vol = ops.orient(mark)
        info["pipes"] += 1
        if vol <= 0.0:
            _refuse(W, "arc", f"edge {e}: an empty arc join")
    caps.pop(None, None)
    for k, fl in caps.items():                  # consecutive pipes of one feature curve: one tube
        if len(fl) == 2:
            dead.update(fl)
    # --- balls: vertices whose pipes' end arcs do not pair up and whose kept feature edges all part
    out_edge_corner = {}
    need_v = [vv for vv, ks in use.items() if any(len(es) != 2 for es in ks.values())]
    need_v += [int(cv[np.flatnonzero(comp == rid)[0]]) for rid in R["apex_part"]]
    if need_v:
        for c in np.flatnonzero(~om[cf]).tolist():
            out_edge_corner.setdefault(int(cv[c]), {})[int(md.corner_edge[c])] = c
    for vv in sorted(set(need_v)):
        es = np.asarray(edges_at.get(vv, []), dtype=np.int64)
        if bool(overlap[es].any()):
            info["mixed"] += 1                  # pipes and miters meet: no ball (the check decides)
            continue
        seq, closed = _fan(md, vv, out_edge_corner)
        if not closed:
            continue                            # a rim vertex: no ball (the check decides)
        rids = []
        for c in seq:
            rr = int(comp[c])
            if not rids or rids[-1] != rr:
                rids.append(rr)
        if len(rids) > 1 and rids[0] == rids[-1]:
            rids.pop()
        if any(rr in R["apex_part"] for rr in rids):
            Dd = md.face_normal[cf[seq]] * (-1.0 if t > 0 else 1.0)
            ring = [md.V[vv] + r * Dd[0]]
            for j in range(len(Dd)):
                d0, d1 = Dd[j], Dd[(j + 1) % len(Dd)]
                ring += list(md.V[vv] + r * _slerp_dirs(d0, d1, _nseg(math.acos(float(np.clip(d0 @ d1, -1, 1)))))[1:])
            _ball(ops, md.V[vv], np.array(ring[:-1]), r)
            info["balls"] += 1
            continue
        if len(rids) < 3 or len(set(rids)) != len(rids):
            continue
        ids, keys = [], []
        for j in range(len(rids)):
            ra, rb = rids[j], rids[(j + 1) % len(rids)]
            aj = arc_ids(vv, ra, rb)
            ids += aj[:-1]
            keys += [(vv, min(ra, rb), max(ra, rb))] * (len(aj) - 1)
        Vn = np.concatenate(ops.V)
        fans = _ball(ops, md.V[vv], Vn[ids], r, ring_ids=ids, centre_id=vid(("v", vv), md.V[vv]))
        for k in set(keys):
            if len(caps.get(k, [])) == 1:
                dead.add(caps[k][0])
                dead.update(f for f, kk in zip(fans, keys) if kk == k)
        info["balls"] += 1
    if dead:
        keep = [i for i in range(len(ops.F)) if i not in dead]
        ops.F = [ops.F[i] for i in keep]
        ops.cls = [ops.cls[i] for i in keep]
        ops.src = [ops.src[i] for i in keep]
    info["glued"] = len(dead)
    info["cancelled"] = _ops_cancel(ops)
    return ops, info


def _ball(ops, C, ring, r, ring_ids=None, centre_id=None):
    """the ball sector of radius r about C over the closed ring (points on the sphere, in order): a cap grid at twice
    the arcs' angular density and flat fans from C; ring_ids / centre_id: existing vertices to use.  Returns the fan
    faces' indices (one per ring segment, in ring order)"""
    D = ring - C
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    c = D.sum(axis=0)
    cn = float(np.linalg.norm(c))
    if cn < 1e-9:
        return []
    c /= cn
    worst = float(np.arccos(np.clip(D @ c, -1, 1)).max())
    L = 2 * _nseg(worst)
    m = len(ring)
    Dm = D + np.roll(D, -1, axis=0)
    Dm /= np.maximum(np.linalg.norm(Dm, axis=1, keepdims=True), 1e-300)
    dense = np.empty((2 * m, 3))
    dense[0::2], dense[1::2] = D, Dm
    mark = ops.begin()
    ic = int(ops.verts(C)[0]) if centre_id is None else int(centre_id)
    top = int(ops.verts(C + r * c)[0])
    rings = []
    for l in range(1, L):
        P = np.array([C + r * _slerp_dirs(c, d, L)[l] for d in dense])
        rings.append([int(i) for i in ops.verts(P)])
    B = [int(i) for i in ops.verts(ring)] if ring_ids is None else [int(i) for i in ring_ids]
    m2 = 2 * m
    fans = []
    for j in range(m2):
        k = (j + 1) % m2
        ops.face([top, rings[0][j], rings[0][k]], V2_CLS["ball"], -1)
        for l in range(L - 2):
            ops.face([rings[l][j], rings[l + 1][j], rings[l + 1][k], rings[l][k]], V2_CLS["ball"], -1)
    P_ = rings[-1]
    for j in range(m):
        k = (j + 1) % m
        p0, p1, p2 = P_[2 * j], P_[2 * j + 1], P_[(2 * j + 2) % m2]
        ops.face([p0, B[j], p1], V2_CLS["ball"], -1)
        ops.face([p1, B[j], B[k]], V2_CLS["ball"], -1)
        ops.face([p1, B[k], p2], V2_CLS["ball"], -1)
        fans.append(len(ops.F))
        ops.face([ic, B[k], B[j]], V2_CLS["inner"], -1)
    ops.orient(mark)
    return fans


def _v2_bool(ob_a, ob_b, op):
    import bpy
    m = ob_a.modifiers.new("gf_shell2", "BOOLEAN")
    from .. import modpin
    modpin.pin(m)                                        # Blender 5.0.1's defaults first, then BOOL_V2
    m.operation = op
    m.object = ob_b
    for k, v in BOOL_V2.items():
        setattr(m, k, v)
    with bpy.context.temp_override(object=ob_a, active_object=ob_a, selected_objects=[ob_a]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def _ops_object(ops):
    import bpy
    V = np.concatenate(ops.V) if ops.V else np.zeros((0, 3))
    me = bpy.data.meshes.new("gf_shell2_ops")
    me.from_pydata(V.astype(np.float32).astype(np.float64).tolist(), [], ops.F)
    me.update()
    _write(me, "_gfw_cls", "FACE", "INT", np.asarray(ops.cls, dtype=np.int64))
    _write(me, "_gfw_src", "FACE", "INT", np.asarray(ops.src, dtype=np.int64))
    ob = bpy.data.objects.new("gf_shell2_ops", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def shell_v2(x, t, *, open=None):  # noqa: A002  (the registry's keyword)
    """gf.shell(x, t, open=None) v2: v1 where v1 accepts (identical), the arc-join Boolean lowering where v1 refuses
    for a V2_FALLBACK reason (module comment 'shell v2')"""
    global _EVBUF, LAST_V2
    if TEST_HOOKS["v2_off"]:                             # test hook (identity runs): exactly shell@v1
        return shell_v1(x, t, open=open)
    outer, _EVBUF = _EVBUF, []
    LAST_V2 = rep = {}
    try:
        if TEST_HOOKS["force_v2"]:                       # test hook: the arc-join lowering even where v1 accepts
            raise Refused("shell", "arc", "forced (TEST_HOOKS force_v2)")
        res = _shell(x, t, open, SHELL_MODE, report=rep)
        buf, _EVBUF = _EVBUF, outer
        for ev in buf:
            _event(*ev)
        return res
    except Refused as e:
        buf, _EVBUF = _EVBUF, outer
        if e.reason not in V2_FALLBACK:
            for ev in buf:
                _event(*ev)
            raise
        first = e
    except BaseException:
        buf, _EVBUF = _EVBUF, outer
        for ev in buf:
            _event(*ev)
        raise
    rep2 = {}
    LAST_V2 = dict(v1=rep, v2=rep2)
    return _shell_arc(x, t, open, first, report=rep2)


def _shell_arc(x, t, open_sel, first, report=None):
    """the v2 lowering (module comment 'shell v2'); first = v1's refusal (recorded in the event)"""
    import bmesh
    from .. import edge_ops
    W = "shell"
    t = float(t)
    ob = edge_ops.realize(x)
    me = ob.data
    md = edge_ops.MeshData(me)
    rep = report if report is not None else {}
    if md.n_faces and bool((md.edge_nfaces == 0).any()):
        bm = bmesh.new()
        bm.from_mesh(me)
        loose_e = [e for e in bm.edges if not e.link_faces]
        bmesh.ops.delete(bm, geom=loose_e, **BM_DELETE_LOOSE_E)
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, **BM_DELETE_LOOSE_V)
        bm.to_mesh(me)
        bm.free()
        me.update()
        md = edge_ops.MeshData(me)
    diag = md.diag()
    scale = float(np.abs(md.V).max()) if md.n_verts else 1.0
    tol = SHELL_TOL * diag
    noise = FLOAT_REL * max(scale, abs(t))
    om = np.zeros(md.n_faces, dtype=bool)
    if open_sel is not None:
        om = S.evaluate(open_sel, md, "FACE", tag_ids=dict(edge_ops._TAGS))
    soft = edge_ops.soft_mask(md)
    rep.update(v1=first.reason, diag=diag)
    try:
        ops, info = _shell_v2_build(md, t, om, soft, tol, noise, rep)
    except Refused:
        edge_ops._drop_obj(ob)
        raise
    rep.update(info)
    # attributes of x's faces, by face index (restored on the result's original faces); x's gf_seam edges kept as
    # segments: the EXACT Boolean leaves the edge attribute undefined on its new edges (measured: run-to-run varying
    # values), so the result's gf_seam is rebuilt from these by position
    src_attrs = _face_attr_table(md)
    seam0 = md.edge_bool("gf_seam")
    seam_segs = None
    if seam0 is not None:
        ii = np.flatnonzero(seam0)
        seam_segs = (md.V[md.E[ii, 0]].copy(), md.V[md.E[ii, 1]].copy())
    mats = np.zeros(md.n_faces, dtype=np.int64)
    me.polygons.foreach_get("material_index", mats)
    _write(me, "_gfw_cls", "FACE", "INT", np.where(om, V2_CLS["rim"], V2_CLS["orig"]).astype(np.int64))
    _write(me, "_gfw_src", "FACE", "INT", np.arange(md.n_faces, dtype=np.int64))
    if DEBUG_DUMP:                                       # dev: the operand mesh and x (npz)
        mx = max(max(map(len, ops.F)), int(md.loop_total.max()))
        PF = [md.corner_vert[md.loop_start[f]:md.loop_start[f] + md.loop_total[f]].tolist() for f in range(md.n_faces)]
        np.savez(DEBUG_DUMP, V=np.concatenate(ops.V), F=np.array([f + [-1] * (mx - len(f)) for f in ops.F]),
                 cls=np.array(ops.cls), PV=md.V, PF=np.array([f + [-1] * (mx - len(f)) for f in PF]), t=t)
    ob_u = _ops_object(ops)
    try:
        if t > 0:
            _v2_bool(ob, ob_u, "INTERSECT")
            res = ob
            edge_ops._drop_obj(ob_u)
        else:
            _v2_bool(ob_u, ob, "DIFFERENCE")
            res = ob_u
            edge_ops._drop_obj(ob)
    except Exception as e:  # noqa: BLE001
        for o_ in (ob, ob_u):
            try:
                edge_ops._drop_obj(o_)
            except Exception:  # noqa: BLE001
                pass
        raise Refused(W, "boolean", f"{type(e).__name__}: {e}") from None
    me = res.data
    _v2_clean(me, CLEAN_REL * max(diag, scale), fill_area=SLIVER_AREA * tol * tol, rep=rep)
    _v2_check(res, md, om, t, tol, noise, rep)
    _shell_attrs_v2(me, md, src_attrs, mats, seam_segs=seam_segs, eps=4.0 * noise)
    for nm in ("_gfw_src", "_gfw_cls"):
        _remove(me, nm)
    me.update()
    _canon(me)
    _event(W, "arc_join", f"v1 {first.reason}: pipes {info['pipes']}, balls {info['balls']}, ext {info['ext']}")
    return edge_ops.handback(res)


def _v2_clean(me, dist, fill_area=0.0, rep=None):
    """the EXACT Boolean's output rounded to float32 leaves cracks (two edges a rounding apart, T-junctions) and
    collapsed slivers: vertices closer than `dist` merged, degenerate edges / faces dissolved (bmesh); then every
    remaining boundary loop is filled when the fill's total area is at most `fill_area` (a crack of zero width: no
    geometry changes beyond it); a larger hole stays (the check refuses)"""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    if dist > 0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=dist)
        loose_e = [e for e in bm.edges if not e.link_faces]
        if loose_e:
            bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    if dist > 0:
        _v2_zip_tjunctions(bm, 5.0 * dist)
    if fill_area > 0:
        bnd = [e for e in bm.edges if len(e.link_faces) == 1]
        if bnd and all(len(e.link_faces) in (1, 2) for e in bm.edges):
            bm2 = bm.copy()
            res = bmesh.ops.holes_fill(bm2, edges=[e for e in bm2.edges if len(e.link_faces) == 1], sides=0)
            area = sum(f.calc_area() for f in res["faces"])
            ok = all(len(e.link_faces) == 2 for e in bm2.edges)
            # a hole inside a PLANE (every fill face coplanar with the faces around it: the Boolean dropped a piece
            # of a coplanar overlap) is filled exactly whatever its size
            flat = True
            for f in res["faces"]:
                f.normal_update()
                for e in f.edges:
                    for g in e.link_faces:
                        if g is not f and g not in res["faces"]:
                            g.normal_update()
                            if abs(float(f.normal.dot(g.normal))) < 1.0 - 1e-9 or \
                                    max(abs(float((v.co - g.verts[0].co).dot(g.normal))) for v in f.verts) > dist:
                                flat = False
            if rep is not None:
                rep["crack_fill"] = dict(edges=len(bnd), area=area, flat=flat,
                                         ok=bool(ok and (area <= fill_area or flat)))
            if ok and (area <= fill_area or flat):
                bm.free()
                bm = bm2
            else:
                bm2.free()
    bm.to_mesh(me)
    bm.free()
    me.update()


def _v2_zip_tjunctions(bm, dist, max_edges=400):
    """T-junction slits (a boundary vertex on another boundary edge, a float32 rounding off it): the edge split there
    and the two vertices merged, until no boundary vertex lies within `dist` of a boundary edge it is not on"""
    import bmesh
    from mathutils.geometry import intersect_point_line
    for _ in range(4):
        bnd = [e for e in bm.edges if len(e.link_faces) == 1]
        if not bnd or len(bnd) > max_edges:
            return
        bv = list(dict.fromkeys(v for e in bnd for v in e.verts))   # mesh order: a set of BMVerts iterates by id
        done = False
        for v in bv:
            for e in bnd:
                if not e.is_valid or v in e.verts:
                    continue
                a, b = e.verts[0].co, e.verts[1].co
                q, fac = intersect_point_line(v.co, a, b)
                if 0.0 < fac < 1.0 and (q - v.co).length <= dist:
                    _ne, nv = bmesh.utils.edge_split(e, e.verts[0], fac)
                    bmesh.ops.pointmerge(bm, verts=[v, nv], merge_co=v.co)
                    done = True
                    break
            if done:
                break
        if not done:
            return


def _face_attr_table(md):
    out = {}
    for nm in ("gf_tag", "gf_seg", "gf_role", "gf_sg", "gf_crv"):
        v = md.face_int(nm)
        if v is not None:
            out[nm] = ("INT", v.copy())
    for nm in ("gf_sga", "gf_sgt"):
        v = md.face_float(nm)
        if v is not None:
            out[nm] = ("FLOAT", v.copy())
    for nm in ("gf_cax", "gf_cax2"):
        v = md.face_vec(nm)
        if v is not None:
            out[nm] = ("FLOAT_VECTOR", v.copy())
    return out


def _v2_check(ob, md0, om, t, tol, noise, rep):
    """the distance law on the result (module comment 'shell v2'): closed 2-manifold; every face of an expected
    class; every vertex of an offset / pipe / ball face |t| from the kept original faces (within tol, less the
    facet allowance of smooth regions)"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .. import edge_ops
    W = "shell"
    me = ob.data
    md = edge_ops.MeshData(me)
    if md.n_faces == 0:
        _refuse(W, "boolean", "empty result", ob)
    if not bool((md.edge_nfaces == 2).all()):
        bad = np.flatnonzero(md.edge_nfaces != 2)
        rep["nm_edges"] = dict(n=int(len(bad)), nfaces=np.bincount(md.edge_nfaces[bad]).tolist(),
                               mid=np.round(md.edge_mid[bad[:6]], 4).tolist(),
                               cls=np.unique(md.face_int("_gfw_cls")[md.corner_face[np.isin(md.corner_edge, bad)]]
                                             ).tolist() if md.face_int("_gfw_cls") is not None else None)
        _refuse(W, "boolean", f"{int((md.edge_nfaces != 2).sum())} edges of the result without two faces "
                              f"({rep['nm_edges']})"[:600], ob)
    cls = md.face_int("_gfw_cls")
    if cls is None:
        _refuse(W, "boolean", "face classes lost", ob)
    rep["result_classes"] = {int(k): int(v) for k, v in zip(*np.unique(cls, return_counts=True))}
    # inner operand faces (walls, caps, fans): only where they lie in an open face's plane (an inward rim)
    inner = cls == V2_CLS["inner"]
    if inner.any():
        ok = np.zeros(md.n_faces, dtype=bool)
        for fo in np.flatnonzero(om).tolist():
            no, po = md0.face_normal[fo], md0.face_center[fo]
            for f in np.flatnonzero(inner & ~ok).tolist():
                vs = md.V[md.corner_vert[md.loop_start[f]:md.loop_start[f] + md.loop_total[f]]]
                if float(np.abs((vs - po) @ no).max()) <= tol:
                    ok[f] = True
        area = np.linalg.norm(_area_vectors(md.V, md.corner_vert, md.loop_start, md.loop_total), axis=1)
        sliver = inner & ~ok & (area <= SLIVER_AREA * tol * tol)
        rep["slivers"] = int(sliver.sum())
        ok |= sliver
        # an operand face lying ON x's surface (a slab wall in a neighbour's face plane: the Boolean kept the
        # operand's copy of a coincident face) is x's own face: class orig, source = the face it lies on
        onx = np.zeros(md.n_faces, dtype=bool)
        if (inner & ~ok).any():
            allp = [md0.corner_vert[md0.loop_start[f]:md0.loop_start[f] + md0.loop_total[f]].tolist()
                    for f in range(md0.n_faces)]
            whole = BVHTree.FromPolygons([Vector(v) for v in md0.V.tolist()], allp, all_triangles=False, epsilon=0.0)
            src_w = md.face_int("_gfw_src")
            src_w = src_w.copy() if src_w is not None else np.full(md.n_faces, -1)
            for f in np.flatnonzero(inner & ~ok).tolist():
                vs = md.V[md.corner_vert[md.loop_start[f]:md.loop_start[f] + md.loop_total[f]]]
                ds = [whole.find_nearest(Vector(q))[3] for q in vs.tolist()]
                if max(ds) <= noise + 1e-7 * md0.diag():
                    _l, _n, fi, _d = whole.find_nearest(Vector(md.face_center[f].tolist()))
                    onx[f] = True
                    src_w[f] = int(fi) if fi is not None else -1
            if onx.any():
                _write(me, "_gfw_src", "FACE", "INT", src_w)
        rep["on_x"] = int(onx.sum())
        ok |= onx
        if (inner & ~ok).any():
            bad = np.flatnonzero(inner & ~ok)
            src_ = md.face_int("_gfw_src")
            _refuse(W, "corner", f"{len(bad)} operand faces exposed (a corner the arc-join lowering does not build: "
                                 f"pipes and miters meeting at a vertex; at {np.round(md.face_center[bad[:3]], 4).tolist()}"
                                 f", src {sorted(set(src_[bad].tolist()))[:6] if src_ is not None else None})", ob)
        cls = np.where(inner & ~sliver & ~onx, V2_CLS["rim"], np.where(sliver, V2_CLS["new"],
                                                                        np.where(onx, V2_CLS["orig"], cls)))
        _write(me, "_gfw_cls", "FACE", "INT", cls)
    newish = (cls == V2_CLS["new"]) | (cls == V2_CLS["pipe"]) | (cls == V2_CLS["ball"])
    if not newish.any():
        _refuse(W, "thick", "no offset surface left: the walls fill the part", ob)
    vs = np.unique(md.corner_vert[np.isin(md.corner_face, np.flatnonzero(newish))])
    ls, lt, cv = md0.loop_start, md0.loop_total, md0.corner_vert
    polys = [cv[ls[f]:ls[f] + lt[f]].tolist() for f in range(md0.n_faces) if not om[f]]
    verts = [Vector(v) for v in md0.V.tolist()]
    kept = BVHTree.FromPolygons(verts, polys, all_triangles=False, epsilon=0.0)
    at = abs(float(t))
    # facet allowance: a smooth region's offset is |t| along its normal, |t| (1 - cos gamma) off its facets
    allow = at * (1.0 - math.cos(min(edge_ops.SOFT_INFER_MAX * 2, math.pi / 2)))
    lo = hi = 0.0
    n_bad = 0
    for q in md.V[vs].tolist():
        loc, _n, _i, dist = kept.find_nearest(Vector(q))
        if loc is None:
            continue
        d = dist - at
        lo, hi = min(lo, d), max(hi, d)
        if d > tol + noise or d < -(tol + noise + allow):
            n_bad += 1
    rep.update(dist_lo=lo / md0.diag(), dist_hi=hi / md0.diag(), dist_bad=n_bad)
    if n_bad:
        _refuse(W, "corner" if lo < 0 else "offset", f"{n_bad} result vertices off the |t| law (from {lo / md0.diag():.2e} "
                                                     f"to {hi / md0.diag():.2e} x diag; line {SHELL_TOL:g})", ob)


def _on_segments(P, Q, A, B, eps, chunk=256):
    """per edge P-Q: both ends within eps of ONE segment A-B (on it, between its ends)"""
    out = np.zeros(len(P), dtype=bool)
    if not len(P) or not len(A):
        return out
    D = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", D, D), 1e-300)
    L = np.sqrt(L2)[None, :]
    for k in range(0, len(P), chunk):
        ok = None
        for X in (P[k:k + chunk], Q[k:k + chunk]):
            R = X[:, None, :] - A[None, :, :]
            u = np.einsum("nmj,mj->nm", R, D) / L2[None, :]
            d = np.linalg.norm(R - u[:, :, None] * D[None, :, :], axis=2)
            hit = (d <= eps) & (u * L >= -eps) & ((u - 1.0) * L <= eps)
            ok = hit if ok is None else ok & hit
        out[k:k + chunk] = ok.any(axis=1)
    return out


def _shell_attrs_v2(me, md0, src_attrs, mats, seam_segs=None, eps=0.0):
    """spec 6.1 attributes of the v2 result: original faces keep x's (by source face), offset faces keep their
    source face's construction facts in fresh smooth groups, pipe / ball faces are new smooth surfaces (one fresh
    group per class and source), rims are known flat"""
    from .. import edge_ops
    md = edge_ops.MeshData(me)
    cls = md.face_int("_gfw_cls")
    src = md.face_int("_gfw_src")
    nF = md.n_faces
    orig = cls == V2_CLS["orig"]
    new = cls == V2_CLS["new"]
    arcf = (cls == V2_CLS["pipe"]) | (cls == V2_CLS["ball"])
    rim = cls == V2_CLS["rim"]
    s_ok = (src >= 0) & (src < md0.n_faces)
    m = np.zeros(nF, dtype=np.int64)
    m[s_ok] = mats[src[s_ok]]
    me.polygons.foreach_set("material_index", m.astype(np.int32))
    for nm, (dt, vals) in src_attrs.items():
        shape = (nF,) + vals.shape[1:]
        out = np.zeros(shape, dtype=vals.dtype)
        keep = s_ok & (orig | new)
        out[keep] = vals[src[keep]]
        if nm in ("gf_tag", "gf_seg", "gf_role"):
            out[~orig] = 0
        if nm == "gf_sg":
            olds = np.unique(out[new & (out > 0)])
            if len(olds):
                ids = edge_ops.new_groups(len(olds))
                lut = dict(zip(olds.tolist(), ids.tolist()))
                out[new & (out > 0)] = [lut[v] for v in out[new & (out > 0)].tolist()]
            out[rim] = -1
        if nm == "gf_crv":
            out[rim] = -1
            out[arcf] = 0
        _write(me, nm, "FACE", dt, out)
    if "gf_sg" not in src_attrs and (rim.any() or arcf.any()):
        pass
    a = me.attributes.get("gf_seam")
    if a is not None and a.domain == "EDGE":
        # spec 6.1: gf_seam stays on the outer edges that lie along x's seam edges (rebuilt by position: the Boolean's
        # own values on new edges are undefined)
        outer_e = np.zeros(md.n_edges, dtype=bool)
        oc = np.flatnonzero(orig[md.corner_face])
        outer_e[md.corner_edge[oc]] = True
        seam = np.zeros(md.n_edges, dtype=bool)
        if seam_segs is not None:
            io = np.flatnonzero(outer_e)
            seam[io] = _on_segments(md.V[md.E[io, 0]], md.V[md.E[io, 1]], seam_segs[0], seam_segs[1], eps)
        vals = seam.tolist()
        if a.data_type == "BOOLEAN":
            a.data.foreach_set("value", vals)
        else:
            a.data.foreach_set("value", [float(v) for v in vals])



# ================================================================================================ offset2d
# Elements (2-D, float64): ("L", p0, p1) a line from p0 to p1; ("A", c, R, a0, sw) an arc about c of radius R from
# angle a0 sweeping sw (> 0 counter-clockwise); ("C", c, R, phase, n) a whole circle (its GN curve: n points from
# angle `phase`, counter-clockwise).  Every element also carries its source piece's segment tag id (last item, 0 none).
def _pt(a):
    return np.asarray(a, dtype=np.float64)


def _ang(v):
    return math.atan2(float(v[1]), float(v[0]))


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def e_start(e):
    if e[0] == "L":
        return e[1]
    if e[0] == "A":
        return e[1] + e[2] * np.array([math.cos(e[3]), math.sin(e[3])])
    return e[1] + e[2] * np.array([math.cos(e[3]), math.sin(e[3])])


def e_end(e):
    if e[0] == "L":
        return e[2]
    if e[0] == "A":
        a = e[3] + e[4]
        return e[1] + e[2] * np.array([math.cos(a), math.sin(a)])
    return e_start(e)


def e_tan(e, at_end):
    """unit tangent in the travel direction at the start (at_end False) / end"""
    if e[0] == "L":
        d = e[2] - e[1]
        return d / max(float(np.linalg.norm(d)), 1e-300)
    a = e[3] + (e[4] if (at_end and e[0] == "A") else 0.0)
    sgn = 1.0 if (e[0] == "C" or e[4] > 0) else -1.0
    return sgn * np.array([-math.sin(a), math.cos(a)])


def e_rev(e):
    if e[0] == "L":
        return ("L", e[2], e[1], e[3])
    if e[0] == "A":
        return ("A", e[1], e[2], e[3] + e[4], -e[4], e[5])
    raise ValueError("a circle has no reverse")


def _right(t):
    return np.array([t[1], -t[0]])


def e_offset(e, s):
    """the element moved by s to the RIGHT of its travel direction (lines stay lines, arcs keep centre and angles)"""
    if e[0] == "L":
        n = _right(e_tan(e, False))
        return ("L", e[1] + s * n, e[2] + s * n, e[3])
    if e[0] == "A":
        R = e[2] + s * (1.0 if e[4] > 0 else -1.0)
        return ("A", e[1], R, e[3], e[4], e[5])
    return ("C", e[1], e[2] + s, e[3], e[4], e[5])     # a circle loop is traversed counter-clockwise


def _carrier_hits(e1, e2):
    """intersection points of the carrier curves (infinite lines / whole circles) of two elements"""
    def line(e):
        return e[1], e_tan(e, False)

    if e1[0] == "L" and e2[0] == "L":
        (p, u), (q, v) = line(e1), line(e2)
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-15:
            return []
        w = q - p
        lam = (w[0] * v[1] - w[1] * v[0]) / den
        return [p + lam * u]
    if e1[0] != "L" and e2[0] != "L":
        c1, r1, c2, r2 = e1[1], e1[2], e2[1], e2[2]
        dv = c2 - c1
        dd = float(np.linalg.norm(dv))
        if dd < 1e-15 or dd > r1 + r2 + 1e-12 or dd < abs(r1 - r2) - 1e-12:
            return []
        a = (r1 * r1 - r2 * r2 + dd * dd) / (2 * dd)
        h = math.sqrt(max(0.0, r1 * r1 - a * a))
        m = c1 + a * dv / dd
        perp = np.array([-dv[1], dv[0]]) / dd
        return [m + h * perp, m - h * perp]
    le, ce = (e1, e2) if e1[0] == "L" else (e2, e1)
    p, u = line(le)
    c, r = ce[1], ce[2]
    w = p - c
    b = float(w @ u)
    disc = b * b - (float(w @ w) - r * r)
    if disc < -1e-15 * max(1.0, r * r):
        return []
    sq = math.sqrt(max(0.0, disc))
    return [p + (-b + sq) * u, p + (-b - sq) * u]


def _set_end(e, P, which):
    """element e with its start (which 0) / end (1) moved to P along its carrier; returns (new element, ok)"""
    if e[0] == "L":
        p0, p1 = (P, e[2]) if which == 0 else (e[1], P)
        d0, d1 = e[2] - e[1], p1 - p0
        ok = float(d0 @ d1) > 0 and float(np.linalg.norm(d1)) > OFFSET_EPS * max(1.0, float(np.linalg.norm(d0)))
        return ("L", p0, p1, e[3]), ok
    c, R, a0, sw = e[1], e[2], e[3], e[4]
    aP = _ang(P - c)
    if which == 0:
        delta = (aP - a0 + math.pi) % (2 * math.pi) - math.pi           # signed change of the start angle
        a0n, swn = a0 + delta, sw - delta
    else:
        a1 = a0 + sw
        delta = (aP - a1 + math.pi) % (2 * math.pi) - math.pi
        a0n, swn = a0, sw + delta
    ok = swn * sw > 0 and abs(swn) > OFFSET_EPS and abs(swn) < 2 * math.pi
    return ("A", c, R, a0n, swn, e[5]), ok


class _TopologyRefusal(Exception):
    pass


def _move_ends(out, i, j, P, full=False):
    """corner i -> j: the end of out[i] and the start of out[j] moved to P (in place).  i == j (a ONE-element closed
    loop: a single arc closing on itself, chain_pieces): the element is built once with BOTH ends moved
    (`out[i], out[j] = a, b` would keep only the start's move); full=True lets its sweep reach 2 pi (the two
    moves close the float gap of a whole-turn arc)"""
    if i != j:
        a, ok1 = _set_end(out[i], P, 1)
        b, ok2 = _set_end(out[j], P, 0)
        if not (ok1 and ok2):
            raise _TopologyRefusal(f"corner {i}: an element vanishes")
        out[i], out[j] = a, b
        return
    a, ok1 = _set_end(out[i], P, 1)
    b, ok2 = _set_end(a, P, 0)
    if full and b[0] == "A":
        ok1 = ok1 or (a[4] * out[i][4] > 0 and abs(a[4]) <= 2 * math.pi * (1 + 1e-9))
        ok2 = b[4] * out[i][4] > 0 and OFFSET_EPS < abs(b[4]) <= 2 * math.pi * (1 + 1e-9)
    if not (ok1 and ok2):
        raise _TopologyRefusal(f"corner {i}: an element vanishes")
    out[i] = b


def _turn(t1, t2):
    return math.atan2(float(t1[0] * t2[1] - t1[1] * t2[0]), float(t1 @ t2))


def _offset_chain(elems, s, join, closed, scale):
    """offset a chain (a closed loop when `closed`) by s to the right with corner joins; returns its elements"""
    n = len(elems)
    out = [e_offset(e, s) for e in elems]
    for e in out:
        if e[0] in ("A", "C") and not e[2] > OFFSET_EPS * scale:
            raise _TopologyRefusal("an arc's radius reaches 0")
    if abs(s) <= 0.0:
        return list(out)
    joins = {}
    corners = range(n) if closed else range(n - 1)
    for i in corners:
        j = (i + 1) % n
        e1, e2 = elems[i], elems[j]
        if e1[0] == "C":
            continue
        t1, t2 = e_tan(e1, True), e_tan(e2, False)
        th = _turn(t1, t2)
        v = e_end(e1)
        p1, p2 = e_end(out[i]), e_start(out[j])
        if abs(th) <= TANGENT_TOL or float(np.linalg.norm(p1 - p2)) <= OFFSET_EPS * scale:
            # tangent (G1) corner: the offsets meet (up to the float32 noise of the realised pieces: both ends
            # moved to their midpoint along their carriers)
            P = 0.5 * (p1 + p2)
            _move_ends(out, i, j, P, full=(n == 1))
            continue
        if abs(abs(th) - math.pi) < 1e-9:
            raise _TopologyRefusal("a cusp (the profile turns back on itself)")
        if s * th > 0:                                 # the offsets part: a join
            if join == "round":
                n1 = _right(t1)
                joins[i] = ("A", v.copy(), abs(s), _ang(s * n1), th, 0)
                continue
            hits = _carrier_hits(out[i], out[j])
            guide = v + s * (_right(t1) + _right(t2)) / max(1e-12, 1.0 + float(_right(t1) @ _right(t2)))
        else:                                          # the offsets overlap: trim both at their intersection
            hits = _carrier_hits(out[i], out[j])
            guide = 0.5 * (p1 + p2)
        if not hits:
            raise _TopologyRefusal(f"corner {i}: the offset elements do not meet")
        P = min(hits, key=lambda h: float(np.linalg.norm(h - guide)))
        _move_ends(out, i, j, P, full=(n == 1))
    res = []
    for i in range(n):
        res.append(out[i])
        if i in joins:
            res.append(joins[i])
    return res


def _sample(e, step=OFFSET_ARC_STEP):
    if e[0] == "L":
        return np.array([e[1], e[2]])
    sw = e[4] if e[0] == "A" else 2 * math.pi
    k = max(2, int(math.ceil(abs(sw) / step)))
    a = e[3] + sw * np.arange(k + 1) / k
    return e[1] + e[2] * np.stack([np.cos(a), np.sin(a)], axis=1)


def _loop_poly(elems):
    pts = [_sample(e)[:-1] for e in elems]
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inside(p, P):
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = ((y > p[1]) != (y2 > p[1])) & (p[0] < (x2 - x) * (p[1] - y) / np.where(y2 - y == 0, 1e-300, y2 - y) + x)
    return bool(np.count_nonzero(c) % 2)


def _check_simple(loops, scale):
    """refuse when any two non-adjacent sampled segments of the result cross or touch (one loop or two loops)"""
    segs, owner, idx = [], [], []
    for li, lp in enumerate(loops):
        P = _loop_poly(lp)
        Q = np.roll(P, -1, axis=0)
        segs.append(np.stack([P, Q], axis=1))
        owner.append(np.full(len(P), li))
        idx.append(np.arange(len(P)))
    S_ = np.vstack(segs)
    own = np.concatenate(owner)
    ix = np.concatenate(idx)
    cnt = {li: len(_loop_poly(lp)) for li, lp in enumerate(loops)}
    A, B = S_[:, 0], S_[:, 1]
    eps = 1e-12 * scale * scale
    n = len(S_)
    for c0 in range(0, n, 512):
        a, b = A[c0:c0 + 512, None], B[c0:c0 + 512, None]
        c, d = A[None], B[None]

        def cr(o, p, q):
            return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
        d1, d2 = cr(c, d, a), cr(c, d, b)
        d3, d4 = cr(a, b, c), cr(a, b, d)
        hit = (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps))) & \
              (((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps)))
        oi, oj = own[c0:c0 + 512, None], own[None]
        ii, jj = ix[c0:c0 + 512, None], ix[None]
        m = np.array([cnt[int(o)] for o in own[c0:c0 + 512]])[:, None]
        adj = (oi == oj) & ((np.abs(ii - jj) <= 1) | (np.abs(ii - jj) == m - 1))
        if np.any(hit & ~adj):
            raise _TopologyRefusal("the offset profile intersects itself")


def chain_pieces(elems, weld):
    """pieces (any order / direction) -> (closed loops, open chains), each a list of elements in travel order"""
    loops, rest = [], []
    for e in elems:
        if e[0] == "C" or (e[0] == "A" and float(np.linalg.norm(e_start(e) - e_end(e))) <= weld
                           and abs(e[4]) > math.pi):
            loops.append([e])
        else:
            rest.append(e)
    n = len(rest)
    if not n:
        return loops, []
    ends = np.array([[e_start(e), e_end(e)] for e in rest]).reshape(-1, 2)     # 2i start, 2i + 1 end
    from .. import edge_ops
    D = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    ii, jj = np.nonzero(np.triu(D <= weld, 1))
    keep = (ii // 2) != (jj // 2)
    comp = edge_ops._components(2 * n, ii[keep], jj[keep])
    groups = {}
    for k in range(2 * n):
        groups.setdefault(int(comp[k]), []).append(k)
    if any(len(g) > 2 for g in groups.values()):
        raise _TopologyRefusal("more than two pieces meet at a point")
    mate = {}
    for g in groups.values():
        if len(g) == 2:
            mate[g[0]], mate[g[1]] = g[1], g[0]
    used = np.zeros(n, dtype=bool)
    chains = []

    def walk(start_piece, forward):
        seq = []
        p, fw = start_piece, forward
        while True:
            used[p] = True
            seq.append(rest[p] if fw else e_rev(rest[p]))
            tail = 2 * p + (1 if fw else 0)
            nxt = mate.get(tail)
            if nxt is None:
                return seq, False
            q = nxt // 2
            if q == start_piece:
                return seq, True
            if used[q]:
                return seq, False
            p, fw = q, (nxt % 2 == 0)
    # open chains first: start at a free end
    for k in range(2 * n):
        if k not in mate and not used[k // 2]:
            seq, cl = walk(k // 2, k % 2 == 0)
            chains.append(seq)
    for p in range(n):
        if not used[p]:
            seq, cl = walk(p, True)
            if not cl:
                raise _TopologyRefusal("a chain neither closes nor ends")
            loops.append(seq)
    return loops, chains


def offset_loops(loops, chains, d, join="round", d2=None, scale=1.0):
    """The pure-geometry core of offset2d (module docstring): closed loops (each a list of elements in travel order)
    or open chains -> the offset profile as a list of loops.  Raises _TopologyRefusal / ValueError."""
    if join not in JOINS:
        raise ValueError(f"gf.offset2d: join must be one of {JOINS}, got {join!r}")
    if loops and chains:
        raise _TopologyRefusal("a profile mixing closed loops and open chains")
    out = []
    nest, orient = [], []                              # per output loop: its source's containers, its orientation
    if loops:
        if d == 0:
            raise ValueError("gf.offset2d: d must be non-zero on a closed profile")
        polys = [_loop_poly(lp) for lp in loops]
        for k, lp in enumerate(loops):
            P = polys[k]
            inside = frozenset(m for m, Q in enumerate(polys) if m != k and _inside(P[0], Q))
            depth = len(inside)
            ccw = _signed_area(P) > 0
            want_ccw = depth % 2 == 0                  # region on the left: outer loops CCW, holes CW
            nest.append(inside)
            orient.append(None if lp[0][0] == "C" else want_ccw)
            if lp[0][0] != "C" and ccw != want_ccw:
                lp = [e_rev(e) for e in reversed(lp)]
            if lp[0][0] == "C":
                e = lp[0]
                s = d if want_ccw else -d               # a circle is stored CCW: its right side is outward
                R = e[2] + s
                if not R > OFFSET_EPS * scale:
                    raise _TopologyRefusal("a circle's radius reaches 0")
                out.append([("C", e[1], R, e[3], e[4], e[5])])
                continue
            out.append(_offset_chain(lp, d, join, True, scale))
    else:
        dd2 = 0.0 if d2 is None else float(d2)
        if not d + dd2 > 0:
            raise ValueError(f"gf.offset2d: an open profile needs d + d2 > 0 (the band from {d} on the left to "
                             f"{dd2} on the right), got d={d!r}, d2={d2!r}")
        for ch in chains:
            left = _offset_chain(ch, -d, join, False, scale) if d != 0 else list(ch)
            right = _offset_chain(ch, dd2, join, False, scale) if dd2 != 0 else list(ch)
            t0, t1 = e_tan(ch[0], False), e_tan(ch[-1], True)
            a0, a1 = e_start(left[0]), e_end(left[-1])
            b0, b1 = e_start(right[0]), e_end(right[-1])
            loop = list(left) + [("L", a1, b1, 0)] + [e_rev(e) for e in reversed(right)] + [("L", b0, a0, 0)]
            del t0, t1
            out.append(loop)
            nest.append(frozenset())                   # bands: none inside another (that would be an overlap)
            orient.append(None)
    _check_simple(out, scale)
    _check_nesting(out, nest, orient, scale)
    return out


def _min_gap(polys):
    """the smallest distance between two different closed polylines (each a (m, 2) array of its sampled points): every
    point of one against every segment of the other, both ways"""
    best = math.inf
    segs = [(P, np.roll(P, -1, axis=0)) for P in polys]
    for k, P in enumerate(polys):
        for m, (A, B) in enumerate(segs):
            if m == k:
                continue
            AB = B - A
            L2 = np.maximum((AB * AB).sum(1), 1e-300)
            for c0 in range(0, len(P), 256):
                X = P[c0:c0 + 256]
                u = np.clip(((X[:, None] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
                D = np.linalg.norm(X[:, None] - (A[None] + u[..., None] * AB[None]), axis=2)
                best = min(best, float(D.min()))
    return best


def _check_nesting(loops, nest, orient, scale):
    """loops offset independently can pass THROUGH each other without crossing (an annulus or
    a frame shrunk by more than half its wall: the hole ends up larger than the outer loop; a hole and an island
    inside it that grow into each other) -- the even-odd fill of such a result is a region the exact offset does
    not have.  The result must keep the input's containment tree (each loop inside exactly the loops its source loop
    was inside; bands inside none), each polygonal loop its orientation (signed area sign), and no two loops may
    touch (TOUCH_EPS: a coincidence is a vanishing region).  Runs after _check_simple (no crossings), so one point
    of a loop decides its containment."""
    polys = [_loop_poly(lp) for lp in loops]
    if len(polys) > 1:
        gap = _min_gap(polys)
        if gap <= TOUCH_EPS * scale:
            raise _TopologyRefusal(f"two loops of the result touch (gap {gap:.3g})")
    for k, P in enumerate(polys):
        got = frozenset(m for m, Q in enumerate(polys) if m != k and _inside(P[0], Q))
        if got != nest[k]:
            raise _TopologyRefusal(f"loop {k} changes its nesting (inside loops {sorted(got)}, its source inside "
                                   f"{sorted(nest[k])}): offset loops pass through each other (a 2-D boolean)")
        if orient[k] is not None and (_signed_area(P) > 0) != orient[k]:
            raise _TopologyRefusal(f"loop {k} turns inside out")


def _realise_pieces(segs):
    """GN pieces -> per piece (3-D points in curve order, cyclic, segment tag id); one evaluation for all"""
    from .. import _core as pf
    from .. import edge_ops
    from .. import rt_base
    geo = pf.nodes.geo
    try:
        tagged = [geo.store_named_attribute(s, name="_gfw_pi", value=i + 1, domain="CURVE",
                                            data_type=edge_ops._dt("INT")) for i, s in enumerate(segs)]
        ob = rt_base.item(pf.nodes.execute.execute.to_mesh_object(geo.curve_to_mesh(geo.join_geometry(tagged))))
    except Exception as e:  # noqa: BLE001  (a MeshCoder Spec / non-curve value: no GN curve to realise)
        raise TypeError(f"gf.offset2d: the profile's pieces must be GN curves (gf.line / arc / circle / polygon / "
                        f"rect ...), got {[type(s).__name__ for s in segs][:4]}: {type(e).__name__}: {e}"[:400]) \
            from None
    try:
        md = edge_ops.MeshData(ob.data)
        pi = md.point_int("_gfw_pi")
        sg = md.point_int(edge_ops.ATTR["seg"])
        out = []
        for i in range(len(segs)):
            idx = np.flatnonzero(pi == i + 1)
            if len(idx) < 2:
                raise _TopologyRefusal(f"piece {i} has {len(idx)} points")
            inside = (pi[md.E[:, 0]] == i + 1) & (pi[md.E[:, 1]] == i + 1)
            pe = md.E[inside]
            lo, hi = np.minimum(pe[:, 0], pe[:, 1]), np.maximum(pe[:, 0], pe[:, 1])
            k = len(idx)
            consec = set(zip(idx[:-1].tolist(), idx[1:].tolist()))
            got = set(zip(lo.tolist(), hi.tolist()))
            closing = (int(idx[0]), int(idx[-1]))
            cyclic = len(pe) == k and k > 2 and closing in got
            if got != (consec | {closing} if cyclic else consec) or len(pe) != (k if cyclic else k - 1):
                raise _TopologyRefusal(f"piece {i} is not one curve (several splines or branches)")
            out.append(dict(pts=md.V[idx].copy(), cyclic=cyclic, tag=int(sg[idx[0]]) if sg is not None else 0))
        return out
    finally:
        edge_ops._drop_obj(ob)


def _fit_circle(P):
    c0 = P.mean(0)
    Q = P - c0
    A = np.column_stack([2.0 * Q[:, 0], 2.0 * Q[:, 1], np.ones(len(Q))])
    b = (Q * Q).sum(1)
    (a0, a1, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return c0 + np.array([a0, a1]), math.sqrt(c + a0 * a0 + a1 * a1)


def pieces_to_elements(pieces, scale):
    """realised pieces -> elements (lines / arcs / circles); anything else refused"""
    from .. import edge_ops
    elems = []
    for i, p in enumerate(pieces):
        P3 = p["pts"]
        if float(np.abs(P3[:, 2]).max()) > 1e-6 * scale:
            raise TypeError("gf.offset2d: the profile must lie in its sketch plane z = 0 (a Profile; place a "
                            "3-D curve after offsetting it)")
        P = P3[:, :2]
        kind = edge_ops.segment_kind(P if not p["cyclic"] else np.vstack([P, P[:1]]))
        if kind == -1 and not p["cyclic"]:
            elems.append(("L", P[0].copy(), P[-1].copy(), p["tag"]))
            continue
        if kind != 1 or len(P) < 3:
            raise _TopologyRefusal(f"piece {i} is neither a line nor a circle / arc (spline, Bezier or polyline)")
        c, R = _fit_circle(P)
        if p["cyclic"]:
            ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
            if ang[-1] < ang[0]:
                raise _TopologyRefusal(f"piece {i}: a clockwise circle")
            elems.append(("C", c, R, float(math.atan2(P[0, 1] - c[1], P[0, 0] - c[0])), len(P), p["tag"]))
            continue
        ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
        sw = float(ang[-1] - ang[0])
        if not np.all(np.diff(ang) * sw > 0):
            raise _TopologyRefusal(f"piece {i}: an arc that turns back")
        elems.append(("A", c, R, float(ang[0]), sw, p["tag"]))
    return elems


def arc_resolution(sweep):
    """.arc's default point rule clamp(ceil(sweep / 2 pi x ARC_RES_FULL), MIN_ARC_RES, ARC_RES_FULL), read with ARC_RES_SNAP: the sweep of an arc recovered from its float32 points (pieces_to_elements) is off by ~1e-7 rad, so an untrimmed quarter arc (16 exactly) would otherwise round up to 17"""
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    x = abs(float(sweep)) / (2 * math.pi) * _cad.ARC_RES_FULL
    k = round(x)
    n = k if abs(x - k) <= ARC_RES_SNAP else math.ceil(x)
    return int(max(_cad.MIN_ARC_RES, min(_cad.ARC_RES_FULL, n)))


def _emit_profile(loops):
    """elements -> GN pieces (.line / arc / circle"""
    from .. import _core as pf
    from .. import edge_ops
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    geo = pf.nodes.geo
    names = {v: k for k, v in edge_ops._TAGS.items()}
    out = []
    for lp in loops:
        pieces = []
        for e in lp:
            if e[0] == "L":
                g = _cad.line(tuple(float(v) for v in e[1]), tuple(float(v) for v in e[2]))
            elif e[0] == "A":
                a0, sw = (e[3], e[4]) if e[4] > 0 else (e[3] + e[4], -e[4])
                g = _cad.arc(float(e[2]), float(a0), float(sw), at=(float(e[1][0]), float(e[1][1])),
                               resolution=arc_resolution(sw))
            else:
                g = geo.curve_circle(resolution=int(e[4]), radius=float(e[2]))
                if abs(e[3]) > 1e-12:
                    g = geo.transform(geometry=g, rotation=(0.0, 0.0, float(e[3])))
                g = _cad._at(g, (float(e[1][0]), float(e[1][1])))
            tid = e[-1]
            if tid and tid in names:
                g = edge_ops.tag(g, names[tid])
            pieces.append(g)
        out.append(pieces)
    return out


def offset2d_v1(profile, d, *, join="round", d2=None):
    """gf.offset2d(profile, d, join='round', d2=None) v1 (module docstring)"""
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    W = "offset2d"
    d = _real(d, W, "d")
    if d2 is not None:
        d2 = _real(d2, W, "d2")
    if join not in JOINS:
        raise ValueError(f"gf.offset2d: join must be one of {JOINS}, got {join!r}")
    segs = _cad.loops(profile if isinstance(profile, (list, tuple)) else [profile])
    if not segs:
        raise ValueError("gf.offset2d: an empty profile")
    try:
        pieces = _realise_pieces(segs)
        scale = max(1e-12, max(float(np.abs(p["pts"]).max()) for p in pieces))
        elems = pieces_to_elements(pieces, scale)
        loops, chains = chain_pieces(elems, _cad.WELD)
        if loops and d2 is not None:
            raise ValueError("gf.offset2d: d2 applies to open profiles only (a closed profile grows by d)")
        res = offset_loops(loops, chains, d, join, d2, scale)
    except _TopologyRefusal as e:
        _event(W, "refuse:" + ("curve" if "neither a line" in str(e) else "topology"), str(e))
        raise Refused(W, "curve" if "neither a line" in str(e) else "topology", str(e)) from None
    # one flat piece list (the Profile shape gf.polygon / gf.rect return; consumers weld pieces into loops)
    return [g for lp in _emit_profile(res) for g in lp]


# ================================================================================================ hole
def _euler_to(u):
    """XYZ Euler (rx, ry, 0) with R = Rz Ry Rx taking +Z to the unit vector u; whole quarter turns exact"""
    rx = -math.asin(max(-1.0, min(1.0, float(u[1]))))
    ry = math.atan2(float(u[0]), float(u[2]))
    out = []
    for a in (rx, ry):
        k = round(a / (math.pi / 2))
        out.append(k * (math.pi / 2) if abs(a - k * (math.pi / 2)) < 1e-12 else a)
    return (out[0], out[1], 0.0)


def hole_section(d, depth, cbore=None, csink=None, tip=None, over=0.0):
    """the hole's (r, z) outline, z measured DOWN the hole from its start (z >= 0), a closed polygon from the axis at
    the start round to the axis at the bottom (module docstring); validates the dimensions.  over > 0 (hole@v2:
    ENTRY_MARGIN x d): the outline starts that far ABOVE the start (z = -over) -- the core / counterbore wall goes
    straight up, the countersink cone continues up its slope -- so the tool's top face is never coplanar with a face
    the hole starts on; from z = 0 down the outline is the same"""
    W = "hole"
    r = _real(d, W, "d") / 2.0
    if not r > 0:
        raise ValueError(f"gf.hole: d must be > 0, got {d!r}")
    L = _real(depth, W, "depth")
    if not L > 0:
        raise ValueError(f"gf.hole: depth must be > 0, got {depth!r}")
    if cbore is not None and csink is not None:
        raise ValueError("gf.hole: cbore and csink exclude each other")
    o = float(over)
    if not o >= 0:
        raise ValueError(f"gf.hole: the entry margin must be >= 0, got {over!r}")
    pts = [(0.0, -o)]
    if cbore is not None:
        try:
            Dc, hc = cbore
        except (TypeError, ValueError):
            raise TypeError(f"gf.hole: cbore takes (diameter, depth), got {cbore!r}") from None
        rc, hc = _real(Dc, W, "cbore diameter") / 2.0, _real(hc, W, "cbore depth")
        if not rc > r:
            raise ValueError(f"gf.hole: the cbore diameter must exceed d ({2 * rc} <= {2 * r})")
        if not 0 < hc < L:
            raise ValueError(f"gf.hole: the cbore depth must lie in (0, depth), got {hc} (depth {L})")
        pts += [(rc, -o), (rc, hc), (r, hc)]
    elif csink is not None:
        if _is_num(csink):
            Ds, ang = csink, CSINK_ANGLE
        else:
            try:
                Ds, ang = csink
            except (TypeError, ValueError):
                raise TypeError(f"gf.hole: csink takes a diameter or (diameter, angle), got {csink!r}") from None
        rs, ang = _real(Ds, W, "csink diameter") / 2.0, _real(ang, W, "csink angle")
        if not rs > r:
            raise ValueError(f"gf.hole: the csink diameter must exceed d ({2 * rs} <= {2 * r})")
        if not 0 < ang < math.pi:
            raise ValueError(f"gf.hole: the csink angle must lie in (0, pi), got {ang}")
        zr = (rs - r) / math.tan(ang / 2.0)
        if not zr < L:
            raise ValueError(f"gf.hole: the countersink reaches d / 2 at {zr}, not above depth {L}")
        pts += [(rs + o * math.tan(ang / 2.0), -o), (r, zr)]
    else:
        pts += [(r, -o)]
    pts.append((r, L))
    if tip is not None:
        ta = _real(tip, W, "tip")
        if not 0 < ta < math.pi:
            raise ValueError(f"gf.hole: tip (the drill point's included angle) must lie in (0, pi), got {tip!r}")
        pts.append((0.0, L + r / math.tan(ta / 2.0)))
    else:
        pts.append((0.0, L))
    return pts


def _hole_head_depth(d, cbore=None, csink=None):
    """how deep the head of a hole_section reaches (the counterbore's depth, where the countersink meets d / 2); 0
    without one or with numbers hole_section will refuse (it raises the precise error)"""
    try:
        r = float(d) / 2.0
        if cbore is not None:
            return max(float(cbore[1]), 0.0)
        if csink is not None:
            Ds, ang = (csink, CSINK_ANGLE) if _is_num(csink) else csink
            ang = float(ang)
            if 0 < ang < math.pi:
                return max((float(Ds) / 2.0 - r) / math.tan(ang / 2.0), 0.0)
    except (TypeError, ValueError):
        pass
    return 0.0


def hole_v1(body, d, *, depth=None, at=(0, 0, 0), axis="-Z", cbore=None, csink=None, tip=None):
    """gf.hole(body, d, depth=None, at=(0, 0, 0), axis='-Z', cbore=None, csink=None, tip=None) v1 (module docstring)"""
    from .. import edge_ops
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    W = "hole"
    a = _unit(axis, W, "axis")
    p = _vec(at, 3, W, "at")
    if tip is not None:
        ta = _real(tip, W, "tip")                       # validated even where it is unused (a through hole)
        if not 0 < ta < math.pi:
            raise ValueError(f"gf.hole: tip (the drill point's included angle) must lie in (0, pi), got {tip!r}")
    if depth is None:
        ob = edge_ops.realize(body)
        try:
            md = edge_ops.MeshData(ob.data)
            if md.n_verts == 0:
                raise ValueError("gf.hole: the body is empty")
            reach = float(((md.V - p) @ a).max())
            L = max(reach, 0.0) + THROUGH_MARGIN * max(md.diag(), 1e-9)
        finally:
            edge_ops._drop_obj(ob)
        tip = None                                      # a through hole has no bottom (a valid tip is ignored)
    else:
        L = depth
    sec = hole_section(d, L, cbore=cbore, csink=csink, tip=tip)
    # the fs emitter's frame: (r, z) with z UP the lathe axis = -drilling
    pts = [(float(r_), -float(z_)) for r_, z_ in sec]
    rot = _euler_to(-a)
    tool = _cad.lathe(pts, angle=360.0, resolution=HOLE_SEGMENTS)
    if _labels_on():
        tool = _label_tool(tool, pts, a, p, rot)
    else:
        tool = _cad.transform(tool, translation=tuple(float(v) for v in p), rotation=rot)
    from ..edge_ops import layer as _layer
    _shape = _layer("shape")
    return _shape.cut(body, [tool])


def _flat_axis_faces(me, a):
    """shade the placed tool's faces normal to the drilling axis `a`
    flat -- use_smooth = False (the mesh's sharp_face) where |n . a| > 1 - FLAT_AXIS_TOL: a blind hole's floor, a
    counterbore's step, the tool's top (the corner normals a gf.cut tool's caps have); every other face keeps its
    flag (the bore and cone faces stay smooth, a face already flat stays flat).  The face flag only: positions, faces
    and their order are untouched, and the EXACT boolean carries the flag into the result"""
    n_f = len(me.polygons)
    if not n_f:
        return
    nrm = np.empty(n_f * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", nrm)
    ax = np.asarray(a, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    flat = np.abs(nrm.reshape(-1, 3).astype(np.float64) @ ax) > 1.0 - FLAT_AXIS_TOL
    smooth = np.zeros(n_f, dtype=bool)
    me.polygons.foreach_get("use_smooth", smooth)
    me.polygons.foreach_set("use_smooth", smooth & ~flat)


def _label_tool(tool, pts, a, p, rot):
    """the lathe twin's labels (world +Z), then placed, with the circle axes turned with it, and its faces normal to the
    drilling axis shaded flat (every program)"""
    from .. import edge_ops
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    lab = edge_ops._LABELERS["lathe"]
    try:
        labelled = lab(tool, (pts,), dict(angle=360.0, resolution=HOLE_SEGMENTS))
    except Exception as exc:  # noqa: BLE001  (labels are best effort, as in edge_ops.twin)
        _event("hole", "attr_fail", f"{type(exc).__name__}: {exc}"[:200])
        labelled = tool
    placed = _cad.transform(labelled if labelled is not None else tool, translation=tuple(float(v) for v in p),
                              rotation=rot)
    ob = edge_ops.realize(placed)
    _flat_axis_faces(ob.data, a)                       # the axis-normal faces flat (shading only)
    md = edge_ops.MeshData(ob.data)
    Rm = edge_ops._euler_matrix(rot)
    for nm in ("gf_cax", "gf_cax2"):
        v = md.face_vec(nm)
        if v is not None:
            _write(ob.data, nm, "FACE", "FLOAT_VECTOR", v @ Rm.T)
    return edge_ops.handback(ob)


def _hole_points(at, word="hole"):
    """at= of gf.hole v2: one point (x, y, z) or a non-empty list / tuple of points -> list of 3-vectors"""
    if isinstance(at, (list, tuple)) and at and all(isinstance(p, (list, tuple)) for p in at):
        return [_vec(p, 3, word, "at") for p in at]
    return [_vec(at, 3, word, "at")]


def _hole_top_radius(d, cbore, csink, over):
    """the radius of a hole@v2 tool's top (at the margin above the entry): the core, the counterbore, or the
    countersink cone continued up its slope (0 with numbers hole_section will refuse: it raises the precise error)"""
    try:
        r = float(d) / 2.0
        if cbore is not None:
            return max(float(cbore[0]) / 2.0, r)
        if csink is not None:
            Ds, ang = (csink, CSINK_ANGLE) if _is_num(csink) else csink
            return max(float(Ds) / 2.0 + over * math.tan(float(ang) / 2.0), r)
        return r
    except (TypeError, ValueError):
        return 0.0


def _entry_clear(body, pts, a, over, r_top):
    """per entry point: is the space the tool would take ABOVE the entry (up to `over`, within r_top of the axis) free of the body? Probe points at 0.5 and 1 x over above the entry -- on the axis and at 0.95 r_top in ENTRY_PROBE directions -- each tested against the body's nearest face (inside: the point lies behind that face's outward normal)."""
    if over <= 0 or r_top <= 0:
        return [False] * len(pts)
    from .. import edge_ops
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    ob = edge_ops.realize(body)
    try:
        md = edge_ops.MeshData(ob.data)
        if md.n_verts == 0 or md.n_faces == 0:
            return [True] * len(pts)
        V = [tuple(v) for v in md.V.tolist()]
        F = [md.corner_vert[s:s + n].tolist() for s, n in zip(md.loop_start.tolist(), md.loop_total.tolist())]
        bvh = BVHTree.FromPolygons(V, F, all_triangles=False)
    finally:
        edge_ops._drop_obj(ob)
    u = -np.asarray(a, dtype=float)                     # up: against the drilling direction
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    rim = [0.95 * r_top * (math.cos(t) * e1 + math.sin(t) * e2)
           for t in (2 * math.pi * k / ENTRY_PROBE for k in range(ENTRY_PROBE))]
    out = []
    for p in pts:
        ok = True
        for h in (0.5 * over, over):
            for off in [np.zeros(3)] + rim:
                q = Vector(tuple(float(c) for c in np.asarray(p, dtype=float) + u * h + off))
                loc, nrm, _i, _dist = bvh.find_nearest(q)
                if loc is not None and (q - loc).dot(nrm) < 0:
                    ok = False
                    break
            if not ok:
                break
        out.append(ok)
    return out


def hole_v2(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None):
    """gf.hole(body, d, depth=None, *, at=(0, 0, 0), rotation=(0, 0, 0), cbore=None, csink=None, tip=None) v2 (, gf's own placement): the hole's frame is (at, rotation) -- the entry point `at`, drilling along the frame's local -Z (rotation = XYZ Euler, radians, the placement of every gf word: G6)"""
    from .. import edge_ops
    from ..edge_ops import layer as _layer
    _cad = _layer("cad")
    W = "hole"
    pts = _hole_points(at, W)
    rot = tuple(float(v) for v in _vec(rotation, 3, W, "rotation"))
    if tip is not None:
        ta = _real(tip, W, "tip")
        if not 0 < ta < math.pi:
            raise ValueError(f"gf.hole: tip (the drill point's included angle) must lie in (0, pi), got {tip!r}")
    Rm = edge_ops._euler_matrix(rot)
    a = Rm @ np.array([0.0, 0.0, -1.0])
    if depth is None:
        ob = edge_ops.realize(body)
        try:
            md = edge_ops.MeshData(ob.data)
            if md.n_verts == 0:
                raise ValueError("gf.hole: the body is empty")
            margin = THROUGH_MARGIN * max(md.diag(), 1e-9)
            head = _hole_head_depth(d, cbore, csink)
            lengths = [max(float(((md.V - p) @ a).max()), 0.0, head) + margin for p in pts]
        finally:
            edge_ops._drop_obj(ob)
        tip = None                                      # a through hole has no bottom (a valid tip is ignored)
    else:
        lengths = [depth] * len(pts)
    over = ENTRY_MARGIN * _real(d, W, "d")
    clear = _entry_clear(body, pts, a, over, _hole_top_radius(d, cbore, csink, over))
    tools = []
    for p, L, ok in zip(pts, lengths, clear):
        sec = hole_section(d, L, cbore=cbore, csink=csink, tip=tip, over=over if ok else 0.0)
        prof = [(float(r_), -float(z_)) for r_, z_ in sec]
        tool = _cad.lathe(prof, angle=360.0, resolution=HOLE_SEGMENTS)
        if _labels_on():
            tool = _label_tool(tool, prof, a, p, rot)
        else:
            tool = _cad.transform(tool, translation=tuple(float(v) for v in p), rotation=rot)
        tools.append(tool)
    return _layer("shape").cut(body, tools)


# ================================================================================================ exports
IMPLEMENTATIONS = {"shell": {"v1": shell_v1, "v2": shell_v2}, "offset2d": {"v1": offset2d_v1},
                   "hole": {"v1": hole_v1, "v2": hole_v2}}
for _w, _vs in IMPLEMENTATIONS.items():
    for _v, _f in _vs.items():
        _f._gf_impl = f"cad_shell.{_w}_{_v}"

NODE_INPUTS = {
    "shell": {"v1": {
        "bmesh.ops.delete (open faces)": dict(BM_DELETE, geom="<the faces `open` selects>"),
        "bmesh.ops.delete (loose edges)": dict(BM_DELETE_LOOSE_E, geom="<edges no remaining face uses>"),
        "bmesh.ops.delete (loose vertices)": dict(BM_DELETE_LOOSE_V, geom="<vertices no remaining face uses>"),
        "SOLIDIFY modifier": dict(SOLIDIFY_V1[SHELL_MODE], thickness="<|t|>", offset=-1.0),
        "bmesh.ops.reverse_faces (t < 0)": dict(BM_REVERSE, faces="<every face>"),
        "verification": {"SHELL_TOL": SHELL_TOL, "FLOAT_REL": FLOAT_REL, "ON_REFUSE": ON_REFUSE,
                         "FOLD_FRAC": FOLD_FRAC, "APEX_RATIO": APEX_RATIO,
                         "ambiguity": "edges soft only by inference: |t| (sec(phi / 2) - 1) <= SHELL_TOL x diag"}}},
    "offset2d": {"v1": {
        "realisation": "GN Store Named Attribute (_gfw_pi, CURVE INT) per piece -> Join Geometry -> Curve to Mesh "
                       "(no profile) -> evaluated once",
        "cad.line": {"start": "<offset start>", "end": "<offset end>"},
        "cad.arc": {"radius": "<R +- d>", "start_angle": "<trimmed>", "sweep_angle": "<trimmed, > 0>",
                       "at": "<centre>", "resolution": "the arc rule clamp(ceil(sweep / 2pi * 64), 4, 64), a count "
                                                       "within ARC_RES_SNAP of an integer taken as it "
                                                       "(arc_resolution)"},
        "GeometryNodeCurvePrimitiveCircle": {"resolution": "<the input circle's point count>",
                                             "radius": "<R +- d>", "mode": "RADIUS"},
        "GeometryNodeTransform (circle phase / centre)": {"rotation": "<(0, 0, phase)>", "translation": "<centre>"},
        "constants": {"WELD (chaining)": "WELD = 2e-4", "OFFSET_ARC_STEP": OFFSET_ARC_STEP,
                      "OFFSET_EPS": OFFSET_EPS, "ARC_RES_SNAP": ARC_RES_SNAP, "TOUCH_EPS": TOUCH_EPS}}},
    "hole": {"v1": {
        "cad.lathe": {"points": "<hole_section: (r, -z)>", "angle": 360.0, "resolution": HOLE_SEGMENTS,
                         "radius": None},
        "cad.transform": {"translation": "<at>", "rotation": "<XYZ Euler taking +Z to -axis>",
                             "scale": (1.0, 1.0, 1.0)},
        "pf.shape.cut": {"solver": "EXACT", "tools": "<[the placed tool]>"},
        "constants": {"THROUGH_MARGIN": THROUGH_MARGIN, "CSINK_ANGLE": CSINK_ANGLE}}},
}

SEMANTICS = {
    "shell": {"v1": "CAD shell = OCC BRepOffsetAPI_MakeThickSolid with ARC joins (CadQuery shell, Onshape opShell): "
                    "t > 0 walls inside the surface (CadQuery shell(-t)), t < 0 outside; open = a FACE selector of "
                    "the removed faces (None: a closed hollow body).  Lowering: delete the open faces -> exact "
                    "vertex offsets (one plane per smooth region / feature face, the removed faces' planes at the "
                    "rim; min-norm least squares) -> SOLIDIFY (EXTRUDE, offset -1, every input pinned) for the "
                    "topology -> copies moved to the exact offsets (t < 0: faces reversed) -> verification.  Refused "
                    "(raise Refused, note refuse:shell(<reason>)) when an arc join is needed beyond SHELL_TOL = 1e-4 "
                    "x diag (parting feature edges), the offset planes do not meet, x is not a closed manifold / is "
                    "inside out, an open face is not planar, a rim leaves its plane, a new face folds or an offset "
                    "vertex comes closer than |t| to the part / lies on its wrong side (thick), or an edge soft only "
                    "by inference (unlabelled faces) leaves the smooth and the sharp reading more than the line "
                    "apart (ambiguous: |t| (sec(phi / 2) - 1)).  Empty open selection: x unchanged + empty_sel; open "
                    "not a gf.sel selector / x not a mesh value: TypeError."},
    "offset2d": {"v1": "Exact 2-D offset of a line / arc / circle profile (PY).  Closed: the even-odd region grown by "
                       "d (< 0 shrinks; d2 not allowed); open (Onshape THIN): the closed band from d on the left to d2 "
                       "on the right (None = 0), butt ends.  join='round' (arc of radius |offset| about the corner) | "
                       "'miter' (elements extended to their intersection); overlapping corners trimmed.  Refused "
                       "(refuse:offset2d(curve | topology)) for non line / arc pieces, vanishing elements, radii "
                       "reaching 0, self-intersections, crossing or touching loops, a changed loop nesting (loops "
                       "passing through each other: an annulus shrunk past half its wall) and loops turned inside "
                       "out."},
    "hole": {"v1": "PY expansion: cut(body, [place(lathe(section, segments=64), at=at, rotation=R(-axis))]); section = "
                   "core d / 2 to depth (None: through, past the body's far side), cbore=(D, h), csink=(D, angle) or "
                   "D (angle pi / 2), tip = drill-point included angle (None: flat).  Every program: the tool carries "
                   "the lathe twin's labels with the circle axes turned to `axis` (native v1 labels always); the cut "
                   "is pf.shape.cut at call time (the boolean twin in an edge program)."},
}

# hole@v2: gf's own placement (at= / rotation=, at= a list of entry points); the registry's hole
# record carries the same text as versions['v2'] (registry.HOLE_V2)
HOLE_V2_SEMANTICS = ("PY expansion: cut(body, [place(lathe(section, segments=64), at=p, rotation=rotation) for p "
                     "in at]) in ONE boolean; the frame (at, rotation) drills along its local -Z; at = a point or "
                     "a list of entry points; section = core d / 2 to depth (None: through, per entry point past "
                     "the body's far side along the axis and past the head + THROUGH_MARGIN x diagonal), cbore=(D, "
                     "h), csink=(D, angle) or D (angle pi / 2), tip = drill-point included angle (None: flat; "
                     "ignored when through); the section starts ENTRY_MARGIN x d ABOVE the entry where that space "
                     "is free of the body (the core / counterbore wall straight up, the countersink cone up its "
                     "slope: no tool face coplanar with the face the hole starts on; a probe of 2 x (1 + "
                     "ENTRY_PROBE) points; the hole's region never grows; Every program: each tool carries the "
                     "lathe twin's labels with the circle axes turned by rotation; the cut is pf.shape.cut at call "
                     "time (the boolean twin in an edge program).")

# shell@v2: its tables apart from SEMANTICS / NODE_INPUTS (whose 'v1'-keyed shape the registry's generated
# WORD_MODULES_V1 block and its tests read); geofunc_rt/registry.py's shell record carries the same text as
# versions['v2'] (a static test binds the two)
SEMANTICS_V2 = {"hole": {"v2": HOLE_V2_SEMANTICS}, "shell": {"v2": "CAD shell with OCC's ARC joins built. v1 runs "
                    "first and its result is v2's wherever v1 accepts (identical, events included). Where v1 "
                    "refuses arc / fold / thick / apex / offset (the limits of a miter construction), the shell is "
                    "the EXACT Boolean of closed operands inside the |t|-neighbourhood of the kept surface: a slab "
                    "per smooth region (its faces and their exact offsets; inward rims extended in the tangent "
                    "plane to the open face's plane, as OCC extends the offset face), a circular sector of radius "
                    "|t| per parting edge (the arc join, 64 segments per turn = the gf circle; chains along smooth "
                    "feature curves form one tube) and a ball sector per all-parting vertex (the normal cone of "
                    "the region offsets; apex: the facets'); t > 0: x INTERSECT their union, t < 0: their union "
                    "DIFFERENCE x. The result is checked (closed 2-manifold, every offset / pipe / ball vertex |t| "
                    "from the kept faces within SHELL_TOL x diag plus the arc chord and a smooth region's facet "
                    "allowance, operand faces exposed only in open faces' planes, an offset surface left; float32 "
                    "cracks of the Boolean merged / zipped / filled only where the fill is a crack or lies in its "
                    "plane) and refused otherwise: corner (pipes and miters meeting at a vertex leave an operand "
                    "face exposed or a vertex closer than |t|), seam (a region's offset runs backwards along a "
                    "boundary polyline finer than the wall), rim (an outward shell with an open face its walls do "
                    "not meet square; an extension beyond EXT_MAX |t|), boolean (the Boolean result is not a "
                    "closed 2-manifold), thick (no offset surface left), fold (an empty slab), arc (a knife edge, "
                    "a parting edge inside one region). v1's other refusals stand. Attributes: original faces keep "
                    "x's, offset faces keep their source face's construction facts in fresh smooth groups, pipe / "
                    "ball faces are new (gf_crv 0, no tag / role), rims known flat, gf_seam on the outer edges "
                    "lying along x's seam edges (rebuilt by position after the Boolean)."}}
NODE_INPUTS_V2 = {"hole": {"v2": {
        "cad.lathe": {"points": "<hole_section: (r, -z)>", "angle": 360.0, "resolution": HOLE_SEGMENTS,
                         "radius": None},
        "cad.transform": {"translation": "<each entry point of at>", "rotation": "<rotation (XYZ Euler)>",
                             "scale": (1.0, 1.0, 1.0)},
        "pf.shape.cut": {"solver": "EXACT", "tools": "<one placed tool per entry point>"},
        "constants": {"THROUGH_MARGIN": THROUGH_MARGIN, "CSINK_ANGLE": CSINK_ANGLE, "ENTRY_MARGIN": ENTRY_MARGIN,
                      "ENTRY_PROBE": ENTRY_PROBE}}},
    "shell": {"v2": {
        "v1 first": "shell@v1 exactly (events buffered); its result is v2's wherever it accepts",
        "fallback reasons": list(V2_FALLBACK),
        "operands": {"slab": "region faces + exact offsets o = -t n (region normal; apex overlap: facet planes) + "
                             "side walls; inward rims: tangent-plane strip to the open face's plane (+ EXT_MARGIN)",
                     "pipe": "circular sector radius |t| about each parting edge, _nseg(angle) segments, ends in the "
                             "planes of the two offsets; chains along smooth feature curves glued",
                     "ball": "sector of the radius-|t| ball over the cyclic region-offset polygon (all-parting "
                             "vertices; apex: facet directions), cap grid at 2x the arc density, glued to dangling "
                             "pipe ends"},
        "BOOLEAN modifier (union of the operands = self union; t > 0: x INTERSECT U; t < 0: U DIFFERENCE x)":
            dict(BOOL_V2),
        "constants": {"ARC_SEGS": ARC_SEGS, "ARC_RES_SNAP": ARC_RES_SNAP, "EXT_MAX": EXT_MAX,
                      "EXT_MARGIN": EXT_MARGIN, "SHELL_TOL": SHELL_TOL, "FLOAT_REL": FLOAT_REL, "FIT_TOL": FIT_TOL,
                      "CLEAN_REL": CLEAN_REL, "SLIVER_AREA": SLIVER_AREA},
        "normals": "region normal = corner-angle weighted facet normal at the vertex; a labelled smooth region "
                   "(gf_crv 1 + one gf_cax: its axis line fitted to the faces' normal lines, each normal projected "
                   "into its meridian plane; gf_crv 2: the fitted centre, radial) gets its surface's normal",
        "check": "closed 2-manifold; operand faces exposed only in open faces' planes; every offset / pipe / ball "
                 "vertex |t| from the kept faces within SHELL_TOL x diag + the arc chord + a smooth region's facet "
                 "allowance; some offset surface left"}}}
