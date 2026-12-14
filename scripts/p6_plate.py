"""P6 step 2c: splat background plate for the Blender composite (same real scene as the P3/P4 MuJoCo compositor).

  scripts/guarded.sh scripts/p6_plate.py [--frame -1] [--res 720] [--rank 0]

Camera = a real capture view (pick_front_view on the task points of the anim frame) -> the splat is at its best.
Out (results/p6/plate/):
  plate.png     splat render (desk + laptop + room), unscanned space filled as in compose.py (blurred room)
  cam.json      desk-frame camera: C, Rcv (OpenCV world->cam rows), fovy, res
  holdout.npz   desk-frame mesh of the RAISED splat surface (laptop/keyboard, P3 rule: >8 mm over the laptop base,
                >4 cm in the +6 cm screen ring, not over the removed-object footprint) -> Blender holdout, so the
                real laptop hides sim parts behind it (depth occlusion done by Cycles, not per pixel)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import twin as T  # noqa: E402
from compose import Compositor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/p6/plate"


def clear_view(comp, pts, robot, want="", fovy=50.0):
    """Camera POSITION from a capture view (the splat is well observed from there), AIMED at the parts (look-at,
    desk up = image up). Score = image distance between the parts and any robot point nearer than them (robot not
    blocking the inserts), all task points in frame (margin > 0.08)."""
    import pycolmap
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
    parts = pts[1:5]
    tgt = parts.mean(0)
    f = comp.h / 2 / np.tan(np.radians(fovy) / 2)
    rows = []
    for im in rec.images.values():
        M = im.cam_from_world().matrix()
        C = comp.Rp @ (-M[:, :3].T @ M[:, 3] - comp.c0) * comp.s
        if not (0.25 < C[2] < 0.6):
            continue
        z = (tgt - C) / np.linalg.norm(tgt - C)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        Rcv = np.stack([x, np.cross(z, x), z])
        proj = lambda P: (P - C) @ Rcv.T
        q = proj(np.vstack([pts, robot]))
        uv = q[:, :2] / q[:, 2:] * f + comp.w / 2
        mg = float(np.min(np.minimum(uv / comp.w, 1 - uv / comp.w)))
        n = len(pts)
        dpart = np.linalg.norm(parts - C, axis=1).min()
        near = np.linalg.norm(robot - C, axis=1) < dpart + 0.03
        gap = min([np.linalg.norm(uv[1:5] - uv[n + i], axis=1).min() for i in np.where(near)[0]], default=comp.w)
        rows.append((gap / comp.w if mg > 0.08 else -1, im.name, C, Rcv, fovy, mg))
    rows.sort(key=lambda r: -r[0])
    for r in rows[:6]:
        print(f"  view {r[1]} score {r[0]:.2f} margin {r[5]:.2f} C {np.round(r[2], 2)}", flush=True)
    r = next((r for r in rows if r[1] == want), rows[0])
    return r[1], r[2], r[3], r[4], r[5]


def photo_view(comp, pts, robot, want=""):
    """Real capture frame with its own pose + intrinsics; square crop (full width) centred on the parts. Score = robot
    not covering the parts (as clear_view), all task points inside the crop (margin > 0.06)."""
    import pycolmap
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
    parts = pts[1:5]
    rows = []
    for im in rec.images.values():
        if not (ROOT / "out/clean/images" / im.name).exists():
            continue
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        M = im.cam_from_world().matrix()
        Rcv = M[:, :3] @ comp.Rp.T
        C = comp.Rp @ (-M[:, :3].T @ M[:, 3] - comp.c0) * comp.s
        side = min(cam.width, cam.height)
        q = (np.vstack([pts, robot]) - C) @ Rcv.T
        if (q[:, 2] <= 0.05).any():
            continue
        uv = np.stack([q[:, 0] / q[:, 2] * fx + cx, q[:, 1] / q[:, 2] * fy + cy], 1)
        mid = uv[1:5].mean(0)
        x0 = int(np.clip(mid[0] - side / 2, 0, cam.width - side))
        y0 = int(np.clip(mid[1] - side / 2, 0, cam.height - side))
        c = (uv - [x0, y0]) / side
        mg = float(np.min(np.minimum(c[:len(pts)], 1 - c[:len(pts)])))
        dpart = np.linalg.norm(parts - C, axis=1).min()
        near = np.linalg.norm(robot - C, axis=1) < dpart + 0.03
        n = len(pts)
        gap = min([np.linalg.norm(c[1:5] - c[n + i], axis=1).min() for i in np.where(near)[0]], default=1.0)
        sc = comp.w / side
        K = np.array([[fx * sc, 0, (cx - x0) * sc], [0, fy * sc, (cy - y0) * sc], [0, 0, 1]])
        rows.append((gap if mg > 0.06 else -1, im.name, C, Rcv, K, (x0, y0, side), mg))
    rows.sort(key=lambda r: -r[0])
    for r in rows[:6]:
        print(f"  photo {r[1]} score {r[0]:.2f} margin {r[6]:.2f} C {np.round(r[2], 2)}", flush=True)
    return next((r for r in rows if r[1] == want), rows[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--res", type=int, default=720)
    ap.add_argument("--photo", action="store_true", help="plate = the REAL cleaned capture frame (out/clean/images, "
                    "parts inpainted out), exact capture camera; splat only for laptop depth (holdout)")
    ap.add_argument("--view", default="", help="capture image name; default = best clear view (robot not in front)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    b = json.loads((ROOT / "assets/twin/arm_base.json").read_text())
    tw = T.Twin(T.build(tuple(b["xy"]), b["yaw"]))
    comp = Compositor(tw, a.res, a.res)
    S = json.loads((ROOT / "results/p6/scene.json").read_text())
    A = np.load(ROOT / "results/p6/anim.npz")
    xp = A["xpos"][a.frame]
    bi = S["bodies"].index
    pts = np.array([xp[bi(n)] for n in ("base", "breadboard", "arduino", "sensor", "usbA", "gripper")])
    robot = np.array([xp[bi(n)] for n in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")])
    if a.photo:
        _, name, C, Rcv, K, (x0, y0, side), mg = photo_view(comp, pts, robot, a.view)
        fovy = float(np.degrees(2 * np.arctan(a.res / 2 / K[1, 1])))
    else:
        name, C, Rcv, fovy, mg = clear_view(comp, pts, robot, a.view)
    print(f"camera = capture view {name}: C {np.round(C, 3)} fovy {fovy:.1f} margin {mg:.2f}", flush=True)
    if not a.photo:
        f = (a.res / 2) / np.tan(np.radians(fovy) / 2)
        K = np.array([[f, 0, a.res / 2], [0, f, a.res / 2], [0, 0, 1]])
    bg, zs, al = comp.splat(C, Rcv, K)
    h = w = a.res
    X = C + (comp.pix @ np.linalg.inv(K).T * zs.reshape(-1, 1)) @ Rcv
    hole = comp.in_hole(X).reshape(h, w)
    r, k = comp._cell(X)
    hX = comp.desk_h(X)
    raised = (((hX > 0.008) & comp.occ0[r, k]) | ((hX > 0.04) & comp.occ[r, k])).reshape(h, w) & ~hole & (al > 0.5)
    # edge noise (desk-coloured splat floaters at the laptop rim) punched holes in the seated USB-A plug: erode
    # 2 px and keep only big connected pieces (the laptop body), drop the specks
    # the laptop is dark: wood-coloured "raised" pixels are smear (R clearly above B, or bright) -> not holdout
    dark = (bg.max(-1) < 0.45) & (bg[..., 0] < bg[..., 2] + 0.12)
    rm = cv2.morphologyEx((raised & dark).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) & raised
    rm = cv2.erode(rm.astype(np.uint8), np.ones((5, 5), np.uint8))
    n, lab, st_, _ = cv2.connectedComponentsWithStats(rm, connectivity=4)
    raised = np.isin(lab, [i for i in range(1, n) if st_[i, cv2.CC_STAT_AREA] > 3000])

    # room fill for unscanned space (compose.py), no sim shadow here (Cycles shadow catcher gives it)
    A_ = np.clip(al, 0, 1)[..., None]
    s8 = max(w // 8, 8)
    small = (cv2.resize(np.clip(bg / np.maximum(A_, 1e-3), 0, 1), (s8, s8)) * 255).astype(np.uint8)
    hole_s = (cv2.resize(A_[..., 0], (s8, s8)) < 0.6).astype(np.uint8)
    room = cv2.inpaint(small, hole_s, 6, cv2.INPAINT_TELEA).astype(np.float32) / 255
    room = cv2.GaussianBlur(cv2.resize(room, (w, h)), (0, 0), w / 40)
    room *= np.linspace(0.45, 0.85, h, dtype=np.float32)[:, None, None]
    plate = bg + room * (1 - A_)
    if a.photo:
        ph = cv2.imread(str(ROOT / "out/clean/images" / name))[y0:y0 + side, x0:x0 + side]
        cv2.imwrite(str(OUT / "plate.png"), cv2.resize(ph, (w, h), interpolation=cv2.INTER_AREA))
    else:
        cv2.imwrite(str(OUT / "plate.png"), (np.clip(plate, 0, 1)[..., ::-1] * 255).astype(np.uint8))

    # holdout mesh: one vertex per raised pixel (step 2), quads where all 4 corners raised and depth jump < 1.5 cm
    st = 2
    Xg = X.reshape(h, w, 3)[::st, ::st]
    R = raised[::st, ::st]
    Z = zs[::st, ::st]
    idx = -np.ones(R.shape, int)
    idx[R] = np.arange(R.sum())
    V = Xg[R]
    a00, a01, a10, a11 = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zz = np.stack([Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]])
    ok = (a00 >= 0) & (a01 >= 0) & (a10 >= 0) & (a11 >= 0) & (zz.max(0) - zz.min(0) < 0.015)
    F = np.stack([a00[ok], a01[ok], a11[ok], a10[ok]], 1)
    np.savez_compressed(OUT / "holdout.npz", V=V.astype(np.float32), F=F.astype(np.int32))
    json.dump(dict(view=name, C=C.tolist(), Rcv=Rcv.tolist(), fovy=fovy, res=a.res, K=K.tolist()),
              open(OUT / "cam.json", "w"), indent=1)
    cv2.imwrite(str(OUT / "raised.png"), raised.astype(np.uint8) * 255)
    print(f"plate ok: splat alpha>0.5 {float((al > 0.5).mean()):.2f}, raised px {int(raised.sum())}, "
          f"holdout {len(V)} v {len(F)} f", flush=True)


if __name__ == "__main__":
    main()
