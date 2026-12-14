"""Gap: find the laptop USB port in the scan. Projects a desk-frame point into the SfM views that look at the
laptop's left side and saves labelled crops (results/port_views.jpg); triangulate() turns picked pixels into a
desk-frame point.   ./run.sh scripts/port_views.py [x y z]"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pycolmap
sys.path.insert(0, str(Path(__file__).parent)); import twin as T
ROOT = T.ROOT
pl = np.load(ROOT / "out/clean/plane.npz"); Rp, c0 = pl["R"], pl["c0"]
S = json.loads((ROOT / "out/clean/parts.json").read_text())["scale_m_per_unit"]
rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")

def views():
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]; M = im.cam_from_world().matrix()
        yield im, cam, M[:, :3], M[:, 3]

def project(Xd, Rc, tc, cam):
    X = Rp.T @ (np.asarray(Xd) / S) + c0
    x = Rc @ X + tc; fx, fy, cx, cy = cam.params[:4]
    return np.array([fx * x[0] / x[2] + cx, fy * x[1] / x[2] + cy]), x[2]

def triangulate(picks):
    """picks: {image name: (u, v)} -> least-squares desk-frame point."""
    A, b = [], []
    for im, cam, Rc, tc in views():
        if im.name not in picks: continue
        fx, fy, cx, cy = cam.params[:4]; u, v = picks[im.name]
        dw = Rc.T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0]); dw /= np.linalg.norm(dw)
        C = -Rc.T @ tc; P = np.eye(3) - np.outer(dw, dw); A.append(P); b.append(P @ C)
    X = np.linalg.solve(sum(A), sum(b))
    return S * Rp @ (X - c0)

if __name__ == "__main__":
    lp = T.laptop_geom()
    p = np.array([float(a) for a in sys.argv[1:4]]) if len(sys.argv) > 3 else lp["port"]
    ctr = np.append(np.mean(T.LAPTOP, 0), p[2]); out_n = (p - ctr) * [1, 1, 0]; out_n /= np.linalg.norm(out_n)
    side_mid = (np.array(T.LAPTOP[1]) + np.array(T.LAPTOP[2])) / 2
    cand = []
    for im, cam, Rc, tc in views():
        C = S * Rp @ (-Rc.T @ tc - c0)
        uv, z = project(p, Rc, tc, cam)
        if z <= 0 or not (150 < uv[0] < cam.width - 150 and 150 < uv[1] < cam.height - 150): continue
        if (C - p) @ out_n < 0.05: continue                     # must see the side face
        cand.append((np.linalg.norm(C - p), im.name, uv))
    cand.sort(); log = []
    tiles = []
    for dist, name, uv in cand[:: max(1, len(cand) // 12)][:12]:
        img = cv2.imread(str(ROOT / "out/sfm/undist/images" / name))
        h = int(__import__("os").environ.get("HALF", 300)); u, v = int(uv[0]), int(uv[1])
        crop = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT)[v:v + 2 * h, u:u + 2 * h].copy()
        for k in range(0, 2 * h + 1, max(20, h // 3)):
            cv2.line(crop, (k, 0), (k, 2 * h), (0, 255, 255), 1); cv2.line(crop, (0, k), (2 * h, k), (0, 255, 255), 1)
        cv2.putText(crop, f"{len(tiles)} {name[-14:]} d={dist:.2f}", (5, 25), 0, 0.7, (0, 0, 255), 2)
        tiles.append(crop); log.append(f"{len(tiles) - 1} {name} centre_uv {u} {v}")
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(ROOT / "results/port_views.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(cand)} views see the side; grid 100 px, crop centre = projected point\n" + "\n".join(log))
