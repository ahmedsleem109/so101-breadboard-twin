"""P1b: find the desk plane and the object clusters on it (COLMAP points).

Writes out/clean/plane.npz (plane frame R,t: desk = z=0, +z up; units = COLMAP),
out/clean/clusters.npz (per-point cluster id) and out/clean/topdown.jpg: orthographic
top view, RGB of points + numbered cluster boxes, to choose which ids to remove.
Run: scripts/guarded.sh scripts/objects3d.py
"""
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "clean"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/sparse/0")
    ids = np.array(list(rec.points3D.keys()))
    P = np.array([rec.points3D[i].xyz for i in ids])
    C = np.array([rec.points3D[i].color for i in ids])
    cams = np.array([im.projection_center() for im in rec.images.values()])

    # RANSAC dominant plane; tolerance from point spacing scale
    rng = np.random.default_rng(0)
    scale = np.median(np.linalg.norm(P - np.median(P, 0), axis=1))
    tol = 0.004 * scale
    best = (0, None)
    for _ in range(3000):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        k = np.sum(np.abs((P - a) @ n) < tol)
        if k > best[0]:
            best = (k, (n, a))
    n, a = best[1]
    inl = np.abs((P - a) @ n) < tol
    # refine by SVD on inliers
    c0 = P[inl].mean(0)
    n = np.linalg.svd(P[inl] - c0)[2][2]
    if np.median((cams - c0) @ n) < 0:  # cameras are above the desk
        n = -n
    x = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n])  # world -> desk frame rows
    Q = (P - c0) @ R.T
    print(f"plane inliers {inl.sum()}/{len(P)}  scale~{scale:.3f}")

    # desk extent = inliers' 2-98 percentile box
    lo, hi = np.percentile(Q[inl, :2], 2, 0), np.percentile(Q[inl, :2], 98, 0)
    ext = (hi - lo).max()
    above = (Q[:, 2] > 0.006 * ext) & (Q[:, 2] < 0.6 * ext)
    inside = np.all((Q[:, :2] > lo - 0.05 * ext) & (Q[:, :2] < hi + 0.05 * ext), 1)
    obj = above & inside

    # top-down occupancy grid -> connected components = clusters
    G = 600
    s = G / (ext * 1.1)
    org = lo - 0.05 * ext
    uv = ((Q[:, :2] - org) * s).astype(int)
    ok = np.all((uv >= 0) & (uv < G), 1)
    occ = np.zeros((G, G), np.uint8)
    occ[uv[obj & ok, 1], uv[obj & ok, 0]] = 255
    occ = cv2.dilate(occ, np.ones((7, 7), np.uint8))
    ncomp, lab = cv2.connectedComponents(occ)
    cid = np.full(len(P), -1)
    m = obj & ok
    cid[m] = lab[uv[m, 1], uv[m, 0]]

    img = np.full((G, G, 3), 40, np.uint8)
    order = np.argsort(Q[:, 2])
    for i in order:
        if ok[i]:
            img[uv[i, 1], uv[i, 0]] = C[i][::-1]
    rows = []
    for k in range(1, ncomp):
        sel = cid == k
        if sel.sum() < 30:
            cid[sel] = -1
            continue
        u0, v0 = uv[sel].min(0)
        u1, v1 = uv[sel].max(0)
        cv2.rectangle(img, (int(u0), int(v0)), (int(u1), int(v1)), (0, 255, 255), 1)
        cv2.putText(img, str(k), (int(u0), int(v0) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1)
        rows.append((k, int(sel.sum()), (u1 - u0) / s / ext, (v1 - v0) / s / ext,
                     Q[sel, 2].max() / ext))
    for r in rows:
        print("cluster %d: %d pts, size %.2f x %.2f, height %.3f (desk-extent units)" % r)
    cv2.imwrite(str(OUT / "topdown.jpg"), img)
    np.savez(OUT / "plane.npz", R=R, c0=c0, ext=ext, lo=lo, hi=hi)
    np.savez(OUT / "clusters.npz", ids=ids, cid=cid, Q=Q)


if __name__ == "__main__":
    main()
