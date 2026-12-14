"""P1e: metric scale + part poses on the desk plane (CAD placement reference).

Per frame, each part mask (out/clean/labels, from clean_masks.py) is cast onto the
desk plane (out/clean/plane.npz): the outline pixels' camera rays hit z=0, and a
min-area rectangle gives that view's footprint. Only views whose aspect ratio
matches the part's spec count (rejects e.g. the laptop stand labelled
"breadboard"); the median over those views is the pose.
Scale: breadboard long side = 165.1 mm (capture/measures.txt); the Arduino and
sensor sizes vs their specs are the cross-check. Parts' tops sit ~1 cm above the
plane, so oblique views widen footprints a little: only views looking down
(< 45 deg from vertical) are used.
Out: out/clean/parts.json (desk frame: plane.npz c0/R, metres), parts_top.jpg
Run : ./run.sh scripts/parts3d.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/clean"
# label id, name, spec (long, short) mm
PARTS = [(1, "arduino", (68.6, 53.4)), (2, "breadboard", (165.1, 54.6)),
         (3, "sensor", (45.0, 20.0))]


def main():
    pl = np.load(OUT / "plane.npz")
    Rp, c0 = pl["R"], pl["c0"]
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
    obs = {n: [] for _, n, _ in PARTS}
    for im in rec.images.values():
        lab = cv2.imread(str(OUT / "labels" / (im.name + ".png")), 0)
        if lab is None:
            continue
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        M = im.cam_from_world().matrix()
        Rc, tc = M[:, :3], M[:, 3]
        C = -Rc.T @ tc
        Cq = Rp @ (C - c0)
        if Cq[2] <= 0:
            continue
        look = Rp @ (Rc.T @ [0, 0, 1.0])
        if -look[2] < np.cos(np.radians(45)):
            continue
        for k, name, spec in PARTS:
            m = (lab == k).astype(np.uint8)
            if m.sum() < 400:
                continue
            nc, cc, st, _ = cv2.connectedComponentsWithStats(m)
            m = (cc == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            uv = cs[0][:, 0, :].astype(float)
            if (uv[:, 0].min() < 3 or uv[:, 1].min() < 3 or uv[:, 0].max() > lab.shape[1] - 4
                    or uv[:, 1].max() > lab.shape[0] - 4):
                continue  # cut by the frame edge
            d = np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))], 1)
            dq = (Rp @ (Rc.T @ d.T)).T
            t = -Cq[2] / dq[:, 2]
            xy = (Cq[:2] + t[:, None] * dq[:, :2]).astype(np.float32)
            (ux, uy), (a, b), ang = cv2.minAreaRect(xy)
            l, w = max(a, b), min(a, b)
            if w <= 0 or abs((l / w) / (spec[0] / spec[1]) - 1) > 0.2:
                continue
            yaw = np.radians(ang if a >= b else ang + 90) % np.pi
            obs[name].append((ux, uy, l, w, yaw))
    bb = np.array(obs["breadboard"])
    if not len(bb):
        raise SystemExit("no breadboard view passed the aspect check")
    s = 0.1651 / np.median(bb[:, 2])  # metres per COLMAP unit
    print(f"scale {s:.5f} m/unit from {len(bb)} breadboard views "
          f"(length spread {np.std(bb[:, 2]) / np.median(bb[:, 2]) * 100:.1f} %)")
    parts = {}
    for _, name, spec in PARTS:
        o = np.array(obs[name])
        if not len(o):
            print(name, "no view passed")
            continue
        yaw = np.angle(np.median(np.exp(2j * o[:, 4]))) / 2  # axis angle, period pi
        med = np.median(o[:, :4], 0) * s
        parts[name] = dict(views=len(o), centre=[*med[:2], 0.0], yaw=float(yaw),
                           size=[*med[2:4]])
        print(f"{name:10s} {len(o):3d} views  {med[2] * 1000:6.1f} x {med[3] * 1000:5.1f} mm "
              f"(spec {spec[0]} x {spec[1]})  centre {med[0] * 1000:7.1f} {med[1] * 1000:7.1f} mm"
              f"  yaw {np.degrees(yaw):6.1f}")
    json.dump(dict(scale_m_per_unit=float(s), frame="desk plane (plane.npz c0/R), z up, metres",
                   parts=parts), open(OUT / "parts.json", "w"), indent=1)
    G, span = 600, 0.5
    img = np.full((G, G, 3), 30, np.uint8)
    cen = np.mean([p["centre"][:2] for p in parts.values()], 0)
    pix = lambda q: tuple(int(t) for t in ((np.array(q) - cen) / span * G + G / 2))
    for name, p in parts.items():
        c, sn = np.cos(p["yaw"]), np.sin(p["yaw"])
        l, w = p["size"]
        cs = [np.array(p["centre"][:2]) + [c * x - sn * y, sn * x + c * y]
              for x, y in ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))]
        cv2.polylines(img, [np.array([pix(q) for q in cs])], True, (0, 220, 255), 2)
        cv2.putText(img, name, pix(p["centre"][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,) * 3, 1)
    cv2.imwrite(str(OUT / "parts_top.jpg"), img)


if __name__ == "__main__":
    main()
