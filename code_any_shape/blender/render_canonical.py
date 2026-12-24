"""The canonical render: a mesh -> the image the model reads.  Runs inside Blender 5.0.1, or with a Python that has the
bpy module (bpy, numpy, stdlib).

Every CAS-600K and CAS-Bench image was rendered this way:
- the mesh is centred on its bounding-box midpoint and scaled so that its longest side is 1;
- a perspective camera at distance 2.0 looks from azimuth 315 deg (front right) and elevation 35 deg, zoomed and
  shifted so that the silhouette fills 1/1.2 of the frame;
- gray clay (albedo 0.8) under one soft sun and a uniform sky, Cycles with 32 samples and denoising;
- 518 x 518 RGBA with a transparent background (the model reads it with the alpha dropped: the object on black).
A face hidden by a coplanar twin renders near-black in Cycles; such renders are fixed by a second pass.

    blender -b --factory-startup --python render_canonical.py -- --in mesh.glb --out image.png
            [--ref-glb ref.glb] [--rot r00,r01,...,r22] [--device GPU] [--threads N]
    python render_canonical.py -- --in mesh.glb --out image.png ...          (the bpy module)

--ref-glb also writes the mesh (after --rot) as a plain GLB: the reference for the metrics when the input is not a GLB.
Prints ``CAS_RENDER {json}`` on success, else ``CAS_RENDER_ERROR <why>`` and exits 1.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

AZIMUTH, ELEVATION, DISTANCE = 315.0, 35.0, 2.0
FG_RATIO = 1.0 / 1.2
ZOOM_RANGE = (0.5, 4.0)
SUN_AZ, SUN_EL, SUN_ANGLE = 270.0, 65.0, 20.0
SKY = 0.10
SUN = 2.2619                 # W / m^2 = pi * (0.82 - SKY): a face turned to the sun shows albedo * 0.82
ALBEDO, ROUGHNESS = 0.80, 0.6
BLACK_MIN, BLACK_LEVEL = 200, 20 / 255.0

IMPORTERS = {
    ".glb": lambda p: bpy.ops.import_scene.gltf(filepath=p),
    ".gltf": lambda p: bpy.ops.import_scene.gltf(filepath=p),
    ".obj": lambda p: bpy.ops.wm.obj_import(filepath=p),
    ".stl": lambda p: bpy.ops.wm.stl_import(filepath=p),
    ".ply": lambda p: bpy.ops.wm.ply_import(filepath=p),
    ".fbx": lambda p: bpy.ops.import_scene.fbx(filepath=p),
}


# ------------------------------------------------------------------------------------------------------ scene
def _direction(azimuth_deg, elevation_deg):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))


def _enable_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    kinds = [os.environ["CYCLES_GPU_KIND"]] if os.environ.get("CYCLES_GPU_KIND") else ["OPTIX", "CUDA"]
    for kind in kinds:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            return kind
    raise RuntimeError("no Cycles GPU device (OPTIX / CUDA)")


def _configure(resolution, samples, device):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    if device == "GPU":
        _enable_gpu()
        scene.cycles.device = "GPU"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = os.environ.get("CYCLES_DENOISE_GPU") == "1"
    else:
        scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.sampling_pattern = "TABULATED_SOBOL"      # the default of 5.0.1; 5.2 has another
    scene.cycles.use_denoising = True


def _sky(strength):
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("cas_world")
        bpy.context.scene.world = world
    world.use_nodes = True
    for node in list(world.node_tree.nodes):
        world.node_tree.nodes.remove(node)
    bg = world.node_tree.nodes.new("ShaderNodeBackground")
    out = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs[1].default_value = strength
    world.node_tree.links.new(bg.outputs[0], out.inputs[0])


def _clay(obj):
    if obj.data.materials:
        return
    mat = bpy.data.materials.get("cas_clay")
    if mat is None:
        mat = bpy.data.materials.new("cas_clay")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (ALBEDO, ALBEDO, ALBEDO, 1.0)
            bsdf.inputs["Roughness"].default_value = ROUGHNESS
    obj.data.materials.append(mat)


def _camera(center, radius):
    data = bpy.data.cameras.new("cas_camera")
    data.clip_end = max(radius * 50.0, 100.0)
    cam = bpy.data.objects.new("cas_camera", data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = center + _direction(AZIMUTH, ELEVATION) * DISTANCE
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def _fit(cam, points):
    """Zoom and lens-shift the camera so that the projected bounding box of `points` fills FG_RATIO of the frame,
    centred.  The camera does not move: perspective stays the same for every object."""
    rot_t = cam.rotation_euler.to_matrix().transposed()
    loc = cam.location.copy()
    f = cam.data.lens / cam.data.sensor_width
    us, vs = [], []
    for p in points:
        pc = rot_t @ (p - loc)
        z = -pc.z
        if z > 1e-6:
            us.append(f * pc.x / z)
            vs.append(f * pc.y / z)
    if not us:
        return None
    cu, cv = (min(us) + max(us)) / 2.0, (min(vs) + max(vs)) / 2.0
    span = max(max(us) - min(us), max(vs) - min(vs))
    if span <= 1e-9:
        return None
    k = max(ZOOM_RANGE[0], min(ZOOM_RANGE[1], FG_RATIO / span))
    cam.data.lens = cam.data.lens * k
    cam.data.shift_x = k * cu
    cam.data.shift_y = k * cv
    return {"zoom": k, "shift": [k * cu, k * cv]}


def _sun():
    data = bpy.data.lights.new("cas_sun", "SUN")
    data.energy = SUN
    data.angle = math.radians(SUN_ANGLE)
    sun = bpy.data.objects.new("cas_sun", data)
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler = _direction(SUN_AZ, SUN_EL).to_track_quat("Z", "Y").to_euler()


# ------------------------------------------------------------------------------------------- coincident faces
# Cycles keeps a shadow ray from hitting its own surface by skipping only the same primitive, so a face with a coplanar
# twin (a duplicate, or a flush face of another body) shadows itself and renders near-black.  When a render shows many
# near-black pixels, duplicates are deleted, overlapping coplanar faces stop casting shadows and the frame is rendered
# again; if it is still dark, smooth normals are dropped (flat shading) when that helps.
def _black_pixels(path):
    img = bpy.data.images.load(path, check_existing=False)
    try:
        px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(img)
    px = px.reshape(-1, 4)
    fg = px[:, 3] > 200 / 255.0
    return int((fg & (px[:, :3].max(axis=1) < BLACK_LEVEL)).sum()), int(fg.sum())


def _mesh_arrays(obj):
    me = obj.data
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tp = np.empty(nt, dtype=np.int64)
    me.loop_triangles.foreach_get("polygon_index", tp)
    return co, tri.reshape(-1, 3), tp


def _clip(subject, clip):
    """Sutherland-Hodgman: the convex polygon `subject` clipped by the convex CCW polygon `clip`."""
    out = list(subject)
    n = len(clip)
    for i in range(n):
        if not out:
            break
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        inp, out = out, []
        m = len(inp)
        for j in range(m):
            px, py = inp[j]
            qx, qy = inp[(j + 1) % m]
            sp = ex * (py - ay) - ey * (px - ax)
            sq = ex * (qy - ay) - ey * (qx - ax)
            if sp >= 0:
                out.append((px, py))
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((px + t * (qx - px), py + t * (qy - py)))
    return out


def _area(poly):
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def find_coincident(verts, tris, tri_poly, rel=1e-6, plane_rel=1e-5, area_rel=1e-8, max_pairs=2_000_000):
    """Polygons to delete (duplicates of an earlier polygon) and polygons overlapping a coplanar triangle of another
    polygon: ``{"dup_polys", "overlap_polys", "overlap_pairs", "truncated"}``."""
    V = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    P = np.asarray(tri_poly, dtype=np.int64).reshape(-1)
    out = {"dup_polys": [], "overlap_polys": [], "overlap_pairs": 0, "truncated": False}
    if len(T) == 0 or len(V) == 0:
        return out
    diag = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    q = np.round(V / (rel * diag)).astype(np.int64)
    by_poly = {}
    for t, p in zip(T.tolist(), P.tolist()):
        by_poly.setdefault(p, set()).update(t)
    keys, dup = {}, set()
    for p in sorted(by_poly):
        k = tuple(sorted(tuple(q[v]) for v in by_poly[p]))
        if k in keys:
            dup.add(p)
        else:
            keys[k] = p
    out["dup_polys"] = sorted(dup)
    X = V[T]
    cr = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    ln = np.linalg.norm(cr, axis=1)
    ok = ln > 2.0 * (rel * diag) ** 2
    idx = np.nonzero(ok & ~np.isin(P, list(dup)))[0]
    if len(idx) < 2:
        return out
    n = cr[idx] / ln[idx, None]
    s = np.where(np.abs(n[:, 0]) > 1e-6, np.sign(n[:, 0]),
                 np.where(np.abs(n[:, 1]) > 1e-6, np.sign(n[:, 1]), np.sign(n[:, 2])))
    s[s == 0] = 1.0
    cn = n * s[:, None]
    off = np.einsum("ij,ij->i", cn, X[idx, 0])
    nk = np.round(cn * 1e3).astype(np.int64)
    tol = plane_rel * diag
    area_eps = area_rel * diag * diag
    groups = {}
    for j, k in enumerate(map(tuple, nk)):
        groups.setdefault(k, []).append(j)
    hit = set()
    n_pairs = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        g = np.asarray(g)
        g = g[np.argsort(off[g])]
        cut = np.nonzero(np.diff(off[g]) > tol)[0] + 1
        for c in np.split(g, cut):
            if len(c) < 2:
                continue
            ti = idx[c]
            polys = P[ti]
            if len(np.unique(polys)) < 2:
                continue
            n0 = cn[c[0]]
            u = np.cross(n0, [1.0, 0.0, 0.0] if abs(n0[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            w = np.cross(n0, u)
            xs = X[ti] @ u
            ys = X[ti] @ w
            orient = (xs[:, 1] - xs[:, 0]) * (ys[:, 2] - ys[:, 0]) - (ys[:, 1] - ys[:, 0]) * (xs[:, 2] - xs[:, 0])
            flip = orient < 0
            xs[flip] = xs[flip][:, ::-1]
            ys[flip] = ys[flip][:, ::-1]
            bx0, bx1 = xs.min(1), xs.max(1)
            by0, by1 = ys.min(1), ys.max(1)
            order = np.argsort(bx0)
            bx0o = bx0[order]
            for a_pos, a in enumerate(order):
                hi = np.searchsorted(bx0o, bx1[a], side="left")
                cand = order[a_pos + 1:hi]
                if len(cand) == 0:
                    continue
                cand = cand[(by0[cand] < by1[a]) & (by0[a] < by1[cand]) & (polys[cand] != polys[a])]
                if len(cand) == 0:
                    continue
                ta = list(zip(xs[a], ys[a]))
                for b in cand.tolist():
                    n_pairs += 1
                    if n_pairs > max_pairs:
                        out["truncated"] = True
                        break
                    pa, pb = int(polys[a]), int(polys[b])
                    if pa in hit and pb in hit:
                        continue
                    if _area(_clip(ta, list(zip(xs[b], ys[b])))) > area_eps:
                        hit.add(pa)
                        hit.add(pb)
                        out["overlap_pairs"] += 1
                if out["truncated"]:
                    break
            if out["truncated"]:
                break
        if out["truncated"]:
            break
    out["overlap_polys"] = sorted(hit)
    return out


def _coincident_fix(obj, out_path):
    n_black, n_fg = _black_pixels(out_path)
    if n_black < BLACK_MIN:
        return None
    rec = {"black_before": n_black, "fg": n_fg}
    res = find_coincident(*_mesh_arrays(obj))
    rec["dup_faces"] = len(res["dup_polys"])
    if res["dup_polys"]:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in res["dup_polys"]], context="FACES_ONLY")
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        res = find_coincident(*_mesh_arrays(obj))
    rec["overlap_faces"] = len(res["overlap_polys"])
    rec["truncated"] = res["truncated"]
    if not rec["dup_faces"] and not rec["overlap_faces"]:
        rec["fixed"] = False
        _flat_fix(rec, out_path, n_black)
        return rec
    if res["overlap_polys"]:
        sel = set(res["overlap_polys"])
        for p in obj.data.polygons:
            p.select = p.index in sel
        before = set(bpy.data.objects)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
        for o in set(bpy.data.objects) - before:
            if o.type == "MESH":
                o.visible_shadow = False
    bpy.ops.render.render(write_still=True)
    rec["black_after"] = _black_pixels(out_path)[0]
    rec["fixed"] = True
    _flat_fix(rec, out_path, rec["black_after"])
    return rec


def _flat_fix(rec, out_path, n_black):
    if n_black < BLACK_MIN:
        return
    keep = out_path + ".smooth.png"
    shutil.copyfile(out_path, keep)
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        me = o.data
        if me.has_custom_normals:
            bpy.context.view_layer.objects.active = o
            with bpy.context.temp_override(object=o, active_object=o):
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
        for poly in me.polygons:
            poly.use_smooth = False
        me.update()
    bpy.ops.render.render(write_still=True)
    after = _black_pixels(out_path)[0]
    rec["flat_black_after"] = after
    rec["flat"] = after < n_black
    if rec["flat"]:
        os.remove(keep)
    else:
        shutil.move(keep, out_path)


# ------------------------------------------------------------------------------------------------------ render
def render_glb(glb, out, resolution=518, samples=32, device="CPU", threads=0):
    """One GLB -> its canonical render, from Blender's factory state."""
    bpy.ops.wm.read_factory_settings(use_empty=False)
    if threads > 0:
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = threads
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("no mesh in the file")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active

    deps = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(deps).to_mesh()
    n_verts, n_faces = len(me.vertices), len(me.polygons)
    if n_verts == 0:
        obj.evaluated_get(deps).to_mesh_clear()
        raise RuntimeError("empty mesh")
    mw = obj.matrix_world
    ws = [mw @ v.co for v in me.vertices]
    bmin = [min(p[i] for p in ws) for i in range(3)]
    bmax = [max(p[i] for p in ws) for i in range(3)]
    obj.evaluated_get(deps).to_mesh_clear()

    center = [(float(a) + float(b)) / 2.0 for a, b in zip(bmin, bmax)]
    scale = max(float(b) - float(a) for a, b in zip(bmin, bmax))
    if not scale > 1e-9:
        scale = 1.0
    inv = 1.0 / scale
    obj.matrix_world = Matrix([[inv, 0.0, 0.0, -center[0] * inv],
                               [0.0, inv, 0.0, -center[1] * inv],
                               [0.0, 0.0, inv, -center[2] * inv],
                               [0.0, 0.0, 0.0, 1.0]]) @ obj.matrix_world
    nmin = Vector([(b - c) / scale for b, c in zip(bmin, center)])
    nmax = Vector([(b - c) / scale for b, c in zip(bmax, center)])
    points = [(p - Vector(center)) / scale for p in ws]
    obj.data.materials.clear()

    _configure(resolution, samples, device)
    view = bpy.context.scene.view_settings
    view.view_transform = "Standard"
    view.look = "None"
    _sky(SKY)
    _clay(obj)
    mid = (nmin + nmax) / 2.0
    cam = _camera(mid, max((nmax - mid).length, 1e-3))
    fit = _fit(cam, points)
    _sun()
    bpy.context.scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    fix = _coincident_fix(obj, out)
    rec = {"n_verts": n_verts, "n_faces": n_faces,
           "norm": {"center": [round(c, 9) for c in center], "scale": round(scale, 9)},
           "camera": {"distance": DISTANCE, "azimuth": AZIMUTH, "elevation": ELEVATION, "fg_ratio": round(FG_RATIO, 6),
                      "resolution": resolution}}
    if fit:
        rec["camera"].update(zoom=round(fit["zoom"], 6), shift=[round(v, 6) for v in fit["shift"]])
    if fix:
        rec["coincident_fix"] = fix
    return rec


def export_ref(path, ref_glb, rot):
    """Any mesh file (+ a rotation in Blender's Z-up world) -> a plain GLB of all its meshes (Y-up, no materials)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMPORTERS:
        raise RuntimeError(f"unsupported file type {ext!r} (GLB, glTF, OBJ, STL, PLY or FBX)")
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    IMPORTERS[ext](path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes or not sum(len(o.data.polygons) for o in meshes):
        raise RuntimeError("the file holds no mesh faces")
    if rot is not None:
        r4 = rot.to_4x4()
        for o in bpy.data.objects:
            if o.parent is None:
                o.matrix_world = r4 @ o.matrix_world
        bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.export_scene.gltf(filepath=ref_glb, export_format="GLB", use_selection=True, export_apply=True,
                              export_materials="NONE", export_yup=True, export_animations=False,
                              export_cameras=False, export_lights=False)
    if not os.path.exists(ref_glb):
        raise RuntimeError("the reference GLB could not be written")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-glb", default=None)
    ap.add_argument("--rot", default=None, help="row-major 3x3 rotation, applied in Blender's Z-up world")
    ap.add_argument("--resolution", type=int, default=518)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    ap.add_argument("--threads", type=int, default=0, help="Cycles threads (0: all)")
    a = ap.parse_args(argv)
    rot = None
    if a.rot:
        v = [float(x) for x in a.rot.split(",")]
        if len(v) != 9:
            raise RuntimeError("--rot needs 9 numbers")
        rot = Matrix((v[0:3], v[3:6], v[6:9]))
        if max(abs(rot[i][j] - (i == j)) for i in range(3) for j in range(3)) < 1e-12:
            rot = None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    src, tmp = a.inp, None
    is_gltf = os.path.splitext(a.inp)[1].lower() in (".glb", ".gltf")
    if a.ref_glb or rot is not None or not is_gltf:
        ref = a.ref_glb
        if ref is None:
            tmp = tempfile.mkdtemp(prefix="cas_render_")
            ref = os.path.join(tmp, "ref.glb")
        os.makedirs(os.path.dirname(os.path.abspath(ref)), exist_ok=True)
        export_ref(a.inp, ref, rot)
        if rot is not None or not is_gltf:
            src = ref          # an unrotated GLB / glTF is rendered from the file itself
    rec = render_glb(src, a.out, a.resolution, a.samples, a.device, a.threads)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print("CAS_RENDER " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001  (Blender would swallow it and exit 0)
        print(f"CAS_RENDER_ERROR {type(e).__name__}: {e}".replace("\n", " ")[:600], flush=True)
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
