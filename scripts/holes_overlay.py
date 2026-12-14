"""Gap check: render the breadboard / Uno top-down in MuJoCo with every hole site drawn, to compare the standard
hole layouts with the photo textures.  -> results/holes_{breadboard,arduino}.jpg"""
import os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import cv2, mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import twin as T

tw = T.Twin(); m, d = tw.m, tw.d
for s in range(m.nsite):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) or ""
    if n.startswith(("bb_", "ar_")):
        m.site_size[s, 0] = 0.0005; m.site_rgba[s] = (1, 0, 0, 1) if n[3] in "aL" or n.startswith("ar_D") else (0, 1, 1, 1)
        if n.startswith("ar_5V") or n.startswith("ar_GND"):
            m.site_rgba[s] = (1, 0, 1, 1)
opt = mujoco.MjvOption(); opt.sitegroup[:] = 1; opt.geomgroup[3] = 0
for s in ("w5v_ar", "wgnd_ar", "wtrig_ar", "wecho_ar"):          # hide pre-plugged wires over the header
    for g in tw.plugs[s]["geoms"]:
        m.geom_rgba[g, 3] = 0
m.tendon_rgba[:, 3] = 0
rd = mujoco.Renderer(m, 720, 1280)
for name, dist in (("breadboard", 0.075), ("arduino", 0.06)):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    m.vis.global_.orthographic = 1; m.vis.global_.fovy = dist * 1.05     # ortho: fovy = view height in metres
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[b]; cam.distance = 0.3; cam.elevation = -90
    cam.azimuth = np.degrees(T.PARTS[name]["yaw"]) + 90
    rd.update_scene(d, camera=cam, scene_option=opt)
    cv2.imwrite(str(T.ROOT / f"results/holes_{name}.jpg"), cv2.cvtColor(rd.render(), cv2.COLOR_RGB2BGR))
# ends of the breadboard (column numbering vs printed labels); our col 1 / 5 / 60 / 63 drawn yellow
b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "breadboard"); R = d.xmat[b].reshape(3, 3)
for c in (1, 5, 10, 55, 60, 63):
    for r in "abcdefghij":
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"bb_{r}{c}"); m.site_rgba[s] = (1, 1, 0, 1)
m.vis.global_.fovy = 0.035
tiles = []
for sx in (-1, 1):
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[b] + R @ [sx * 0.068, 0, 0]; cam.distance = 0.3; cam.elevation = -90
    cam.azimuth = np.degrees(T.PARTS["breadboard"]["yaw"]) + 90
    rd.update_scene(d, camera=cam, scene_option=opt); tiles.append(rd.render())
cv2.imwrite(str(T.ROOT / "results/holes_bb_ends.jpg"), cv2.cvtColor(cv2.resize(np.vstack(tiles), (960, 1080)), cv2.COLOR_RGB2BGR))
