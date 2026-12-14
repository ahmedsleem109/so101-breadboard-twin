"""P4b: choose the front camera for the build video. Capture views (splat is best there) filtered to:
camera beyond the board as seen from the robot base of the board from the robot base (robot faces the camera, never fills the frame),
>= MIN_D from the base, level horizon (image x axis near horizontal), all task points inside a 16:9 frame.
Renders the top N as a contact sheet of composites (setup state) -> results/p4b_cam_sheet.jpg.
Run : scripts/guarded.sh scripts/pick_cam.py [--n 8] [--save IDX]   (--save writes results/p4_front_cam.json)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compose import Compositor  # noqa: E402
import p4_build as P  # noqa: E402

ROOT, RES = P.ROOT, P.RES
MIN_D = 0.40


def look_at(C, tgt):
    """OpenCV camera rotation (rows x right, y down, z forward) aimed at tgt with a level horizon."""
    z = tgt - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def candidates(comp, pts, base, board):
    """Capture-view POSITIONS (splat sharp there), re-aimed level at the task centre, fov fitted (10 % margin)."""
    import pycolmap
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
    out = []
    ctr = pts[1:].mean(0)  # parts cluster (board, Uno port, laptop port, foam)
    away = (ctr - base)[:2] / np.linalg.norm((ctr - base)[:2])
    tgt = pts.mean(0)
    for im in rec.images.values():
        M = im.cam_from_world().matrix()
        Rc, tc = M[:, :3], M[:, 3]
        R0 = Rc @ comp.Rp.T
        C = comp.Rp @ (-Rc.T @ tc - comp.c0) * comp.s
        if not (0.25 < C[2] < 0.7) or np.linalg.norm((C - base)[:2]) < 0.18:
            continue
        v = (C - ctr)[:2]
        phi = np.degrees(np.arccos(np.clip(v @ away / np.linalg.norm(v), -1, 1)))  # 0 = beyond the parts (robot faces camera), 90 = side
        if not (40 < phi < 120):
            continue
        Rcv = look_at(C, tgt)
        back = 0.0  # dolly back along the view ray until MIN_D from the base (same view direction: splat holds up)
        while np.linalg.norm((C - base)[:2]) < MIN_D and back < 0.2:
            C, back = C - Rcv[2] * 0.01, back + 0.01
        d = np.linalg.norm((C - base)[:2])
        if d < MIN_D - 0.02:
            continue
        turn = np.degrees(np.arccos(np.clip(R0[2] @ Rcv[2], -1, 1)))  # re-aim angle vs the captured view
        q = (pts - C) @ Rcv.T
        t = np.max(np.maximum(np.abs(q[:, 0]) / q[:, 2] * comp.h / comp.w, np.abs(q[:, 1]) / q[:, 2]))
        fovy = float(np.degrees(2 * np.arctan(t / 0.8)))
        if fovy > 60:
            continue
        score = -turn / 30 - fovy / 60 - back / 0.2 - abs(phi - 80) / 60
        out.append((score, im.name, C, Rcv, fovy, turn, back, phi))
    out.sort(key=lambda r: -r[0])
    keep = []  # distinct positions only (>= 8 cm apart)
    for r in out:
        if all(np.linalg.norm(r[2] - k[2]) > 0.08 for k in keep):
            keep.append(r)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--save", type=int, default=-1)
    a = ap.parse_args()
    B = P.Builder(argparse.Namespace(norender=True, w=640, h=360))
    B.setup()
    tw = B.tw
    comp = Compositor(tw, 640, 360)
    site = lambda n: B.hole(n)[0]
    board = site("bb_a31")
    bbk = [k for k in tw.holes if k.startswith("bb_")]
    cols = sorted({int(k[4:]) for k in bbk})
    ends = [site(f"bb_{r}{c}") for r in ("a", "j") for c in (cols[0], cols[-1]) if f"bb_{r}{c}" in tw.holes]
    pts = np.array([B.base, board, site("ar_USB"), site("lap_USB"), np.array([*P.FOAM_XY, 0.02])] + ends)
    cs = candidates(comp, pts, B.base, board)
    print(len(cs), "candidates")
    fid = mujoco.mj_name2id(tw.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    if a.save >= 0:
        s = cs[a.save]
        (RES / "p4_front_cam.json").write_text(json.dumps(dict(name=s[1], C=s[2].tolist(), Rcv=s[3].tolist(), fovy=s[4])))
        print("saved", s[1])
        return
    q_ins = B.ik_solve([(B.tcp, board + [0, 0, 0.04], 1)], [(B.appr, np.array([0, 0, -1.0]), 1)])["q"]
    q_rest = B.rest
    tiles = []
    for i, (score, name, C, Rcv, fovy, turn, d, phi) in enumerate(cs[:a.n]):
        comp.set_camera(fid, C, Rcv, fovy)
        row = []
        for q in (q_rest, q_ins):
            tw.d.qpos[B.ik.qa] = q
            mujoco.mj_forward(tw.m, tw.d)
            comp.set_camera(fid, C, Rcv, fovy)
            c_, _, info = comp.render("front")
            row.append((c_[..., ::-1] * 255).astype(np.uint8))
        img = np.hstack(row).copy()
        txt = f"{i} {name} back={d:.2f} turn={turn:.0f} fovy={fovy:.0f} phi={phi:.0f} splat={info['splat_alpha']:.2f}"
        print(txt)
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(img)
    sheet = np.vstack(tiles)
    cv2.imwrite(str(RES / "p4b_cam_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
