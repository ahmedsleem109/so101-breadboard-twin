"""P6 step 2: build the Blender scene from results/p6 (p6_export.py) and render one still (Eevee, 720x720).

  blender -b -P scripts/p6_blender.py -- --frame -1 --out results/p6/test_still.png [--save results/p6/scene.blend]

Scene: desk = MuJoCo heightfield mesh textured with the cleaned top-down map (out/splat/clean3d/top_fill.jpg);
parts/robot = MuJoCo visual geoms (meshes from the model, boxes, cylinders) parented to per-body empties posed
from the physics replay; cables = bevelled curves through the cable segment points; laptop = simple base + lid with
an emissive screen (the sim has only a collision box; the real laptop was in the splat).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
P6 = ROOT / "results" / "p6"
BOX, CYL, MESH, HF = 6, 5, 7, 1


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--out", default=str(P6 / "test_still.png"))
    ap.add_argument("--res", type=int, default=720)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--save", default="")
    ap.add_argument("--top", action="store_true", help="orthographic top view (alignment check)")
    ap.add_argument("--az", type=float, default=0.0, help="camera azimuth deg (world), orbit around the task")
    ap.add_argument("--el", type=float, default=35.0)
    ap.add_argument("--dist", type=float, default=0.65)
    ap.add_argument("--anim", default=str(P6 / "anim.npz"))
    ap.add_argument("--plate", default="", help="results/p6/plate dir (p6_plate.py): Cycles, transparent film, "
                    "splat camera, shadow-catcher desk, laptop holdout -> RGBA layer for p6_comp.py")
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def mat(name, rgba, rough=0.5, metal=0.0, img=None, emit=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*rgba[:3], 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if img:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(img), check_existing=True)
        m.node_tree.links.new(t.outputs["Color"], bs.inputs["Base Color"])
    if emit:
        bs.inputs["Emission Color"].default_value = (*rgba[:3], 1)
        bs.inputs["Emission Strength"].default_value = emit
    return m


def geom_mat(g, S):
    r = g["rgba"]
    if g["tex"]:
        return mat(g["tex"], r, 0.6, img=ROOT / "assets" / "parts" / f"{g['tex'].replace('_tex', '')}_top.png")
    if r[0] > 0.7 and r[2] < 0.3:                       # SO-101 yellow PLA
        return mat("pla_yellow", r, 0.45)
    if min(r[:3]) > 0.7:                                # pins / shields
        return mat("metal_%.2f" % r[0], r, 0.3, 0.9)
    return mat("c_%.2f_%.2f_%.2f" % tuple(r[:3]), r, 0.5)


def mesh_obj(name, V, F, uv=None, fuv=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    if uv is not None:
        lay = me.uv_layers.new()
        u = uv[fuv.reshape(-1)]
        lay.data.foreach_set("uv", np.c_[u[:, 0], 1 - u[:, 1]].astype(np.float32).ravel())
    for p in me.polygons:
        p.use_smooth = False
    me.update()
    return bpy.data.objects.new(name, me)


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def build(S, M):
    bodies = {}
    for g in S["geoms"]:
        if g["group"] == 3 or g["type"] == HF or g["name"] == "laptop_col":
            continue
        b = g["body"]
        if b not in bodies:
            e = link(bpy.data.objects.new(f"B_{S['bodies'][b]}", None))
            e.rotation_mode = "QUATERNION"
            bodies[b] = e
        sz = g["size"]
        if g["type"] == MESH:
            k = g["mesh"]
            o = mesh_obj(k, M[f"{k}__v"], M[f"{k}__f"], M.get(f"{k}__uv"), M.get(f"{k}__fuv"))
        elif g["type"] == BOX:
            bpy.ops.mesh.primitive_cube_add(size=2)
            o = bpy.context.object
            [c.objects.unlink(o) for c in list(o.users_collection)]
            o.scale = sz
        elif g["type"] == CYL:
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1, depth=2)
            o = bpy.context.object
            [c.objects.unlink(o) for c in list(o.users_collection)]
            o.scale = (sz[0], sz[0], sz[1])
        else:
            continue
        link(o)
        o.parent = bodies[b]
        o.rotation_mode = "QUATERNION"
        o.location = g["pos"]
        o.rotation_quaternion = Quaternion(g["quat"])
        o.data.materials.append(geom_mat(g, S))
    return bodies


def desk(S, M):
    d, H = S["desk"], M["desk__h"]
    rx, ry, top, _ = d["size"]
    nr, nc = d["nrow"], d["ncol"]
    xs, ys = np.linspace(-rx, rx, nc) + d["pos"][0], np.linspace(-ry, ry, nr) + d["pos"][1]
    X, Y = np.meshgrid(xs, ys)
    Z = H * top + d["pos"][2]
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    i = np.arange(nr * nc).reshape(nr, nc)
    F = np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]
    on = (H > 1e-4).ravel()                             # off-desk cells sit at the hfield floor (0): drop them
    F = F[on[F].all(1)]
    o = mesh_obj("desk", V, F)
    W, Hh = d["tex_wh"]
    U = (V[:, 0] - d["tex_x0"]) / (W * d["tex_mpp"])
    Vv = 1 - (d["tex_y1"] - V[:, 1]) / (Hh * d["tex_mpp"])
    lay = o.data.uv_layers.new()
    lay.data.foreach_set("uv", np.c_[U, Vv][F.ravel()].astype(np.float32).ravel())
    for p in o.data.polygons:
        p.use_smooth = True
    m = mat("desk", (1, 1, 1, 1), 0.7, img=ROOT / d["tex"])
    m.node_tree.nodes["Image Texture"].extension = "EXTEND"
    o.data.materials.append(m)
    link(o)
    bpy.ops.mesh.primitive_plane_add(size=6, location=(d["pos"][0], d["pos"][1], d["pos"][2] - 0.6))  # dark floor
    bpy.context.object.data.materials.append(mat("floor", (0.03, 0.03, 0.035, 1), 0.9))
    return o


def cables(S):
    out = {}
    for c, info in S["cables"].items():
        cu = bpy.data.curves.new(f"cab_{c}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = info["r"]
        cu.bevel_resolution = 3
        cu.resolution_u = 4
        sp = cu.splines.new("NURBS")
        sp.points.add(info["n"] - 1)
        sp.use_endpoint_u = True
        sp.order_u = 4
        o = link(bpy.data.objects.new(f"cab_{c}", cu))
        col = info["rgba"]
        o.data.materials.append(mat(f"cab_{c}", col, 0.35 if c != "usb" else 0.55))
        out[c] = sp
    return out


def laptop(S, bodies_xpos, bodies_xquat):
    """Base slab + open lid (screen faces the task) from the sim's collision box."""
    g = [g for g in S["geoms"] if g["name"] == "laptop_col"][0]
    b = g["body"]
    pos, q = Vector(bodies_xpos[b]), Quaternion(bodies_xquat[b])
    hx, hy, hz = g["size"]
    task = Vector(bodies_xpos[S["bodies"].index("breadboard")])
    to = q.inverted() @ (task - pos)                      # task direction in the laptop frame
    ax = 0 if abs(to.x) * hy > abs(to.y) * hx else 1      # lid hinge on the side AWAY from the task
    sgn = -1 if (to.x if ax == 0 else to.y) > 0 else 1
    e = link(bpy.data.objects.new("B_laptop", None))
    e.rotation_mode = "QUATERNION"
    e.location, e.rotation_quaternion = pos, q
    bpy.ops.mesh.primitive_cube_add(size=2)
    base = bpy.context.object
    base.scale = (hx, hy, hz)
    base.parent = e
    base.data.materials.append(mat("alu", (0.55, 0.56, 0.6, 1), 0.35, 0.8))
    half = (hx, hy)[ax]
    other = (hy, hx)[ax]
    lidlen = 2 * half * 0.95
    lid = bpy.data.objects.new("lid", None)
    link(lid)
    lid.parent = e
    hinge = [0, 0, hz]
    hinge[ax] = sgn * half
    lid.location = hinge
    tilt = math.radians(105)                               # opened ~105 deg from closed
    lid.rotation_euler = ((0, sgn * tilt, 0) if ax == 0 else (-sgn * tilt, 0, 0))   # closed = lid lying on the base
    bpy.ops.mesh.primitive_cube_add(size=2)
    shell = bpy.context.object
    shell.parent = lid
    sc = [0, 0, 0.003]
    sc[ax], sc[1 - ax] = lidlen / 2, other
    shell.scale = sc
    loc = [0, 0, 0.003]
    loc[ax] = -sgn * lidlen / 2
    shell.location = loc
    shell.data.materials.append(mat("alu", (0.55, 0.56, 0.6, 1), 0.35, 0.8))
    bpy.ops.mesh.primitive_plane_add(size=2)
    scr = bpy.context.object
    scr.name = "screen"
    scr.parent = lid
    s2 = [1, 1, 1]
    s2[ax], s2[1 - ax] = lidlen / 2 * 0.9, other * 0.9
    scr.scale = s2
    l2 = list(loc)
    l2[2] = -0.0005                                       # under the shell: faces the base when closed
    scr.location = l2
    scr.data.materials.append(mat("screen", (0.25, 0.4, 0.75, 1), 0.2, emit=1.2))
    return e


def pose(bodies, cab, A, f):
    xp, xq = A["xpos"][f], A["xquat"][f]
    for b, e in bodies.items():
        e.location, e.rotation_quaternion = xp[b].tolist(), Quaternion(xq[b].tolist())
    for c, sp in cab.items():
        P = A[f"cab__{c}"][f]
        for p, v in zip(sp.points, P):
            p.co = (*v.tolist(), 1)


def lights_camera(S, A, f, res, samples, top=False, orbit=None):
    sc = bpy.context.scene
    eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in eng else "BLENDER_EEVEE"
    sc.render.resolution_x = sc.render.resolution_y = res
    try:
        sc.eevee.taa_render_samples = samples
    except AttributeError:
        pass
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.02, 0.022, 0.03, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    xp = A["xpos"][f]
    bi = S["bodies"].index
    tgt = Vector(((xp[bi("breadboard")] + xp[bi("arduino")]) / 2).tolist())
    base = Vector(xp[bi("base")].tolist())
    # camera opposite the robot, 3/4 high, a bit to the side: robot + parts in a square frame
    away = (tgt - base)
    away.z = 0
    away.normalize()
    side = Vector((-away.y, away.x, 0))
    look = (tgt + base) / 2
    cam_pos = look + away * 0.55 + side * 0.25 + Vector((0, 0, 0.42))
    if orbit and orbit[0] is not None:
        az, el, dist = [math.radians(orbit[0]), math.radians(orbit[1]), orbit[2]]
        look = tgt.copy()
        cam_pos = look + dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam")
    cd.lens = 40
    cam = link(bpy.data.objects.new("cam", cd))
    cam.location = cam_pos
    cam.rotation_euler = (look - cam_pos).to_track_quat("-Z", "Y").to_euler()
    if top:
        cd.type, cd.ortho_scale = "ORTHO", 0.9
        cam.location, cam.rotation_euler = look + Vector((0, 0, 1.0)), (0, 0, 0)
    sc.camera = cam

    def light(name, kind, loc, energy, color=(1, 1, 1), size=0.3, at=look):
        ld = bpy.data.lights.new(name, kind)
        ld.energy, ld.color = energy, color
        if kind == "AREA":
            ld.size = size
        o = link(bpy.data.objects.new(name, ld))
        o.location = loc
        o.rotation_euler = (at - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return o
    light("key", "AREA", look + Vector((0.2, 0.1, 1.0)) + away * 0.3, 30, (1.0, 0.95, 0.88), 0.8)
    light("rim", "AREA", look - away * 0.6 + Vector((0, 0, 0.5)), 25, (0.75, 0.85, 1.0), 0.4)
    light("fill", "AREA", cam_pos + Vector((0, 0, 0.3)), 8, (1, 1, 1), 1.0)


def plate_mode(pd, samples):
    """Sim-only layer over the real splat: the scan's own camera, desk = shadow catcher, real laptop = holdout."""
    sc = bpy.context.scene
    cj = json.loads((pd / "cam.json").read_text())
    for o in list(bpy.data.objects):                    # the scan has the floor/room; the desk only catches shadow
        if o.type == "MESH" and o.name.startswith("Plane"):
            bpy.data.objects.remove(o)
    dk = bpy.data.objects["desk"]
    dk.is_shadow_catcher = True
    H = np.load(pd / "holdout.npz")
    ho = link(mesh_obj("laptop_holdout", H["V"], H["F"]))
    hm = bpy.data.materials.new("holdout")
    hm.use_nodes = True
    nt = hm.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    nt.links.new(nt.nodes.new("ShaderNodeHoldout").outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    ho.data.materials.append(hm)
    ho.visible_shadow = False
    # camera: OpenCV rows (x right, y down, z forward) -> Blender columns (x, -y, -z)
    R = np.array(cj["Rcv"])
    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "VERTICAL"
    cd.angle = math.radians(cj["fovy"])
    cd.clip_start = 0.01
    if "K" in cj:                                         # real photo crop: principal point off centre -> shift
        K, r = cj["K"], cj["res"]
        cd.shift_x, cd.shift_y = (r / 2 - K[0][2]) / r, (K[1][2] - r / 2) / r
    cam = link(bpy.data.objects.new("cam", cd))
    cam.matrix_world = Matrix.Translation(cj["C"]) @ Matrix(np.stack([R[0], -R[1], -R[2]], 1).tolist()).to_4x4()
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = cj["res"]
    sc.render.engine = "CYCLES"
    cp = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            cp.compute_device_type = kind
            cp.get_devices()
            for d in cp.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            break
        except TypeError:
            continue
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"         # the plate is display-referred sRGB: match it
    sc.render.image_settings.color_mode = "RGBA"
    # light like the scan: warm ceiling light from above-behind the camera + dim room bounce
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.32, 0.22, 0.15, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    look = Vector((0.0, -0.15, 0.0))
    for name, loc, en, size in (("ceiling", (0.1, 0.0, 1.4), 45, 1.2), ("window", (0.6, 0.4, 0.6), 8, 0.8)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = en, size, (1.0, 0.93, 0.82)
        o = link(bpy.data.objects.new(name, ld))
        o.location = loc
        o.rotation_euler = (look - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def main():
    a = args()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    S = json.loads((P6 / "scene.json").read_text())
    M = dict(np.load(P6 / "meshes.npz"))
    A = dict(np.load(a.anim))
    f = a.frame if a.frame >= 0 else len(A["xpos"]) + a.frame
    bodies = build(S, M)
    desk(S, M)
    cab = cables(S)
    pose(bodies, cab, A, f)
    if a.plate:
        plate_mode(Path(a.plate), a.samples)
    else:
        laptop(S, A["xpos"][f], A["xquat"][f])
        lights_camera(S, A, f, a.res, a.samples, a.top, (a.az, a.el, a.dist))
    bpy.context.scene.render.filepath = a.out
    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=a.save)
    bpy.ops.render.render(write_still=True)
    print(f"P6 still frame {f}/{len(A['xpos'])} -> {a.out}", flush=True)


main()
