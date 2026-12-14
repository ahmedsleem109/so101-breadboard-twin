"""P1f: clean the RAW splat in 3D (per-frame LaMa training made floaters; per-frame
DINO labels are too noisy to vote with: the laptop/stand get part labels in many frames).

1. Top-down map of the raw splat over the desk (floaters above 1.2 cm filtered):
   colour + height. A smooth desk surface (cubic) is fit to wood-coloured pixels;
   object pixels = raised > 3.5 mm, or raised > 1.2 mm and bright non-wood (wires).
   Laptop and keyboard zones are kept (hand-set polygons, desk metres).
2. Delete every Gaussian whose column falls on an object pixel (any height).
3. ONE LaMa inpaint of the top-down colour -> flat desk Gaussians (1 mm grid) on the
   fitted surface in the holes. Sim simplification: the desk under removed items is
   invented by LaMa (same from every view).
4. Optional masked fine-tune (--steps): tried 3000, made the fill noisier -> off.

Run : scripts/guarded.sh scripts/clean3d.py [--steps 3000]
Out : out/splat/clean3d/{splat.pt, top_rgb.jpg, top_mask.jpg, top_fill.jpg}
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_splat import load, render, ssim, dev  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C0 = 0.28209479177387814
# desk-frame polygons (metres), read off a top-down render of the raw splat with a grid
DESK = [(0.207, 0.251), (0.467, -0.213), (-0.60, -0.748), (-0.60, -0.153)]
LAPTOP = [(-0.267, -0.220), (0.047, -0.047), (0.200, -0.333), (-0.120, -0.547)]  # kept
WORK = [(0.207, 0.251), (0.52, -0.21), (0.52, -0.36), (-0.60, -0.748), (-0.60, -0.153)]  # + stand overhang
KEYB = [(-0.60, -0.267), (-0.267, -0.253), (-0.120, -0.547), (-0.16, -0.65), (-0.60, -0.65)]


def rot_to_quat(R):  # wxyz
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def basis(X, Y):
    return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y, X ** 3, X * X * Y, X * Y * Y, Y ** 3], -1)


def raster(P, T, K, w, h, colors, sh, mode="RGB"):
    o, a, _ = rasterization(P["means"], F.normalize(P["quats"], dim=-1), torch.exp(P["scales"]),
                            torch.sigmoid(P["opacities"]), colors,
                            torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
                            torch.as_tensor(K, dtype=torch.float32, device=dev)[None], w, h,
                            sh_degree=sh, render_mode=mode, packed=False)
    return o[0], a[0, :, :, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="raw")
    ap.add_argument("--name", default="clean3d")
    ap.add_argument("--steps", type=int, default=0)  # masked fine-tune made it noisier (12-12)
    ap.add_argument("--down", type=int, default=2)
    ap.add_argument("--mm", type=float, default=0.5)  # top-down map, mm per pixel
    ap.add_argument("--grain", action="store_true")  # re-tone + real wood grain on the fill
    a = ap.parse_args()
    out = ROOT / "out/splat" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pl = np.load(ROOT / "out/clean/plane.npz")
    Rp, c0 = pl["R"], pl["c0"]
    s = json.load(open(ROOT / "out/clean/parts.json"))["scale_m_per_unit"]
    P = {k: v.to(dev) for k, v in torch.load(ROOT / "out/splat" / a.src / "splat.pt",
                                             weights_only=True).items()}
    N = len(P["means"])
    q = ((P["means"] - torch.tensor(c0, dtype=torch.float32, device=dev))
         @ torch.tensor(Rp, dtype=torch.float32, device=dev).T * s)  # desk frame, metres

    # ---- 1. top-down map -------------------------------------------------------------
    mpp = a.mm / 1000.0
    x0, x1 = min(p[0] for p in DESK) - 0.01, max(p[0] for p in DESK) + 0.01
    y0, y1 = min(p[1] for p in DESK) - 0.01, max(p[1] for p in DESK) + 0.01
    W, H = int((x1 - x0) / mpp), int((y1 - y0) / mpp)
    Hc = 200.0  # units above the desk: near-orthographic pinhole
    Rcw = np.stack([Rp[0], -Rp[1], -Rp[2]])  # image x = desk x, image y = -desk y
    eye = c0 + Rp.T @ np.array([(x0 + x1) / 2 / s, (y0 + y1) / 2 / s, Hc])
    Tt = np.eye(4)
    Tt[:3, :3], Tt[:3, 3] = Rcw, -Rcw @ eye
    f = Hc * s / mpp
    Kt = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    big = torch.exp(P["scales"]).max(1).values * s
    op = torch.sigmoid(P["opacities"])
    vis = ~((q[:, 2] > 0.012) & ((big > 0.006) | (op < 0.5))) & (q[:, 2] > -0.03) & (q[:, 2] < 0.45)
    Pv = {k: v[vis] for k, v in P.items()}
    with torch.no_grad():
        o, alpha = raster(Pv, Tt, Kt, W, H, torch.cat([Pv["sh0"], Pv["shN"]], 1), 0, "RGB+ED")
    del Pv
    rgb = (o[:, :, :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    hgt = (Hc - o[:, :, 3].cpu().numpy()) * s
    alpha = alpha.cpu().numpy()
    del o
    cv2.imwrite(str(out / "top_rgb.jpg"), rgb[:, :, ::-1])

    def polymask(poly):
        m = np.zeros((H, W), np.uint8)
        pts = np.array([[(x - x0) / mpp, (y1 - y) / mpp] for x, y in poly], np.int32)
        return cv2.fillPoly(m, [pts], 1)
    work = polymask(WORK) & (1 - polymask(LAPTOP)) & (1 - polymask(KEYB))
    lap = polymask(LAPTOP)
    band = lap & (1 - cv2.erode(lap, np.ones((int(0.02 / mpp),) * 2, np.uint8)))  # laptop rim
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.COLOR_BGR2HSV)
    wood = (hsv[..., 0] >= 4) & (hsv[..., 0] <= 24) & (hsv[..., 1] > 100) & (hsv[..., 2] > 70)
    yy, xx = np.mgrid[0:H, 0:W]
    X, Y = x0 + (xx + 0.5) * mpp, y1 - (yy + 0.5) * mpp
    idx = np.flatnonzero((work > 0) & wood & (alpha > 0.9) & (np.abs(hgt) < 0.03))[::7]
    B, t = basis(X.flat[idx], Y.flat[idx]), hgt.flat[idx]
    for _ in range(3):
        coef = np.linalg.lstsq(B, t, rcond=None)[0]
        r = t - B @ coef
        k = np.abs(r) < 2.5 * r.std()
        B, t = B[k], t[k]
    surf = basis(X, Y) @ coef
    rel = hgt - surf
    # flat fill only on the real desk: convex hull of the wood pixels (the desk is a rectangle)
    wb = cv2.morphologyEx((wood & (alpha > 0.9)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(wb)
    big_i = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 2000]
    # desk = rectangle of the largest wood patch (top/right edges are real), each side pushed
    # out to wood seen inside the work zone (laptop/stand hide the rest; hull cut the stand corner)
    wm = cv2.morphologyEx(wb, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n2, cc2, st2, _ = cv2.connectedComponentsWithStats(wm)
    mpts = np.column_stack(np.nonzero(cc2 == 1 + np.argmax(st2[1:, 4])))[:, ::-1].astype(np.float32)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(cv2.convexHull(mpts))
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    pu, pv = (xx - rcx) * ca + (yy - rcy) * sa, -(xx - rcx) * sa + (yy - rcy) * ca
    wz = np.isin(cc, big_i) & (work > 0)
    lo_u, hi_u = min(-rw / 2, np.percentile(pu[wz], 0.3)), max(rw / 2, np.percentile(pu[wz], 99.7))
    lo_v, hi_v = min(-rh / 2, np.percentile(pv[wz], 0.3)), max(rh / 2, np.percentile(pv[wz], 99.7))
    print(f"desk rect {rw*mpp*100:.0f}x{rh*mpp*100:.0f} cm, pushed out u {(-rw/2-lo_u)*mpp*100:.1f}/"
          f"{(hi_u-rw/2)*mpp*100:.1f} v {(-rh/2-lo_v)*mpp*100:.1f}/{(hi_v-rh/2)*mpp*100:.1f} cm", flush=True)
    deskm = ((pu >= lo_u) & (pu <= hi_u) & (pv >= lo_v) & (pv <= hi_v)).astype(np.uint8) & (work | band)
    colorful = (hsv[..., 1] > 110) & (hsv[..., 2] > 80) & ~wood  # bottle cap, wire ends
    bright = (hsv[..., 2] > 110) & ~wood
    dark = (hsv[..., 2] < 60) & ~wood  # black cables, mouse (desk stains are flat)
    obj = (((rel > 0.0035) | ((bright | dark) & (rel > 0.0015))) & (work > 0) & (alpha > 0.5)).astype(np.uint8)
    obj |= (colorful & (rel > 0.002) & (band > 0) & (alpha > 0.5)).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(obj)
    obj = np.isin(cc, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 40]).astype(np.uint8)
    d = int(0.004 / mpp) | 1  # 4 mm margin: edges, shadows
    near = cv2.dilate(obj, np.ones((int(0.03 / mpp),) * 2, np.uint8))  # shadows of removed items
    obj |= (dark & (near > 0) & (work > 0)).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((d, d), np.uint8))
    hole = cv2.dilate(obj, np.ones((d, d), np.uint8)) & (work | band)
    ov = rgb[:, :, ::-1].copy()
    ov[hole > 0] = (0, 0, 255)
    ov[(deskm > 0) & (cv2.erode(deskm, np.ones((5, 5), np.uint8)) == 0)] = (0, 255, 0)
    cv2.imwrite(str(out / "top_mask.jpg"), ov)
    print(f"surface resid {r[k].std()*1000:.1f} mm, hole {hole.sum()*mpp*mpp*1e4:.0f} cm2 "
          f"{time.time()-t0:.0f}s", flush=True)

    # ---- 2. delete the columns over object pixels ---------------------------------------
    qx = ((q[:, 0].cpu().numpy() - x0) / mpp).astype(int)
    qy = ((y1 - q[:, 1].cpu().numpy()) / mpp).astype(int)
    inb = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
    col = np.zeros(N, bool)
    col[inb] = hole[qy[inb], qx[inb]] > 0
    zq = q[:, 2].cpu().numpy()
    remove = torch.from_numpy(col & (zq > -0.05) & (zq < 0.45)).to(dev)
    print(f"N {N}: removed {int(remove.sum())}", flush=True)

    # ---- 3. one LaMa fill + flat desk Gaussians -------------------------------------
    os.environ["LAMA_MODEL"] = str(ROOT / "models/big-lama.pt")
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    lm = cv2.dilate(hole, np.ones((3 * d, 3 * d), np.uint8))  # wide margin: clean wood context
    fillm = ((lm | ((alpha < 0.3) & (work > 0))) & deskm).astype(np.uint8)
    # off-desk pixels near the desk are masked too, so LaMa can't pull dark background in
    offd = (deskm == 0) & (cv2.dilate(deskm, np.ones((161, 161), np.uint8)) > 0)
    lmask = (fillm | offd).astype(np.uint8)
    # one LaMa call per hole cluster at native res (one 2048 px call smeared), largest first
    grp = cv2.dilate(fillm, np.ones((61, 61), np.uint8))
    n3, _, st3, _ = cv2.connectedComponentsWithStats(grp)
    tex = rgb.copy()
    for i in sorted(range(1, n3), key=lambda i: -st3[i, 4]):
        bx, by, bw, bh = st3[i, :4]
        pad = max(96, int(0.4 * max(bw, bh)))
        cx0, cy0 = max(0, bx - pad), max(0, by - pad)
        cx1, cy1 = min(W, bx + bw + pad), min(H, by + bh + pad)
        crop, mc = tex[cy0:cy1, cx0:cx1], lmask[cy0:cy1, cx0:cx1]
        sc = min(1.0, 1536 / max(crop.shape[:2]))
        sw, sh_ = max(8, int(crop.shape[1] * sc) // 8 * 8), max(8, int(crop.shape[0] * sc) // 8 * 8)
        f = np.array(lama(Image.fromarray(cv2.resize(crop, (sw, sh_), interpolation=cv2.INTER_AREA)),
                          Image.fromarray(cv2.resize(mc * 255, (sw, sh_), interpolation=cv2.INTER_NEAREST))))
        f = cv2.resize(f[:sh_, :sw], (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        put = fillm[cy0:cy1, cx0:cx1] > 0  # keep only desk fill; masked context is thrown away
        tex[cy0:cy1, cx0:cx1][put] = f[put]
    print(f"LaMa: {n3-1} clusters", flush=True)
    if a.grain:  # real tone + real grain over the LaMa fill (LaMa smears big holes)
        clean = ((deskm > 0) & (lm == 0) & wood & (alpha > 0.9)).astype(np.uint8)
        k = 301
        while k > 61 and cv2.erode(clean, np.ones((k, k), np.uint8)).max() == 0:
            k -= 40
        k = min(k, 101)
        cen = np.argwhere(cv2.erode(clean, np.ones((k, k), np.uint8)))
        rf = rgb.astype(np.float32)
        hpall = rf - cv2.GaussianBlur(rf, (0, 0), 6)  # grain only (< ~3 mm)
        # random clean patches, cosine-weighted overlap, variance-preserving sum (no repeats)
        win = np.outer(*[np.sin(np.linspace(0, np.pi, k + 2)[1:-1])] * 2).astype(np.float32)
        acc = np.zeros((H + k, W + k, 3), np.float32)
        w2 = np.zeros((H + k, W + k), np.float32)
        rng = np.random.default_rng(0)
        step = k // 2
        for ty in range(0, H, step):
            for tx in range(0, W, step):
                if not fillm[ty:ty + k, tx:tx + k].any():
                    continue
                py_, px_ = cen[rng.integers(len(cen))]
                p = hpall[py_ - k // 2:py_ - k // 2 + k, px_ - k // 2:px_ - k // 2 + k]
                acc[ty:ty + k, tx:tx + k] += win[..., None] * p
                w2[ty:ty + k, tx:tx + k] += win ** 2
        grain = (acc / np.sqrt(np.maximum(w2, 1e-6))[..., None])[:H, :W]
        cy_, cx_ = len(cen), step
        tf = tex.astype(np.float32)
        cw = cv2.GaussianBlur(clean.astype(np.float32), (0, 0), 60)
        tone = cv2.GaussianBlur(rgb.astype(np.float32) * clean[..., None], (0, 0), 60) / np.maximum(cw, 1e-6)[..., None]
        lo = cv2.GaussianBlur(tf, (0, 0), 6)
        big_ = cv2.GaussianBlur(lo, (0, 0), 60)
        wt = np.clip(cw / 0.2, 0, 1)[..., None]
        new = lo - big_ + (wt * tone + (1 - wt) * big_) + grain
        ramp = np.clip(cv2.distanceTransform(fillm, cv2.DIST_L2, 5) / 10, 0, 1)[..., None]
        tex = np.clip(ramp * new + (1 - ramp) * tf, 0, 255).astype(np.uint8)
        print(f"grain ref {k}px at {cy_},{cx_}", flush=True)
    cv2.imwrite(str(out / "top_fill.jpg"), tex[:, :, ::-1])
    np.savez_compressed(out / "top.npz", surf=surf.astype(np.float32), hgt=hgt.astype(np.float32), hole=hole, deskm=deskm,
                        x0=x0, y1=y1, mpp=mpp)  # desk height map for placing parts/wires
    del lama
    torch.cuda.empty_cache()
    stp = max(1, int(round(0.001 / mpp)))
    gy, gx = np.nonzero(((hole | ((alpha < 0.3) & (work > 0))) & deskm)[::stp, ::stp])
    gy, gx = gy * stp, gx * stp
    qn = np.stack([X[gy, gx], Y[gy, gx], surf[gy, gx] + 0.0003], 1)
    Xw = c0 + (qn / s) @ Rp
    colr = tex[gy, gx].astype(np.float32) / 255.0
    n = len(Xw)
    new = {
        "means": torch.tensor(Xw, dtype=torch.float32),
        "scales": torch.tensor([math.log(0.0008 / s)] * 2 + [math.log(0.0001 / s)]).repeat(n, 1),
        "quats": torch.tensor(rot_to_quat(Rp.T), dtype=torch.float32).repeat(n, 1),
        "opacities": torch.full((n,), math.log(0.97 / 0.03)),
        "sh0": ((torch.tensor(colr) - 0.5) / C0)[:, None], "shN": torch.zeros(n, 15, 3),
    }

    # ---- 4. masked fine-tune ------------------------------------------------------------
    views, _, _ = load(ROOT / "out/sfm/undist", ROOT / "out/sfm/undist/images", a.down)
    masks = []  # full footprint of every removed Gaussian (opacity forced to 1)
    ker = np.ones((11, 11), np.uint8)
    Pr = {k: v[remove] for k, v in P.items()}
    Pr["opacities"] = torch.full_like(Pr["opacities"], 10.0)
    with torch.no_grad():
        feat = torch.ones(len(Pr["means"]), 1, device=dev)
        for v in views:
            h_, w_ = v["img"].shape[:2]
            _, al = raster(Pr, v["T"], v["K"], w_, h_, feat, None)
            m = (al > 0.05).cpu().numpy().astype(np.uint8)
            masks.append(torch.from_numpy(cv2.dilate(m, ker)).to(dev).bool())
    P = {k: torch.cat([v[~remove], new[k].to(dev).to(v.dtype)]) for k, v in P.items()}
    print(f"added {n} flat Gaussians, N {len(P['means'])} {time.time()-t0:.0f}s", flush=True)
    if a.steps == 0:
        torch.save({k: v.cpu() for k, v in P.items()}, out / "splat.pt")
        print(f"done (no fine-tune) {time.time()-t0:.0f}s -> {out/'splat.pt'}", flush=True)
        return
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.contiguous()) for k, v in P.items()})
    del P
    cams = np.array([-v["T"][:3, :3].T @ v["T"][:3, 3] for v in views])
    scene_scale = float(np.linalg.norm(cams - cams.mean(0), axis=1).max()) * 1.1
    lrs = {"means": 1.6e-5 * scene_scale, "scales": 2e-3, "quats": 5e-4,
           "opacities": 2e-2, "sh0": 1.5e-3, "shN": 1.5e-3 / 20}
    opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    gts = [v.pop("img").to(dev) for v in views]
    rng = np.random.default_rng(1)
    for step in range(a.steps):
        i = int(rng.integers(len(views)))
        v, gt = views[i], gts[i].float() / 255.0
        h_, w_ = gt.shape[:2]
        img, _, _ = render(params, v["T"], v["K"], w_, h_, 3)
        keep = (~masks[i]).float()[:, :, None]
        l1 = ((img - gt).abs() * keep).sum() / (keep.sum() * 3 + 1)
        tgt = gt * keep + img.detach() * (1 - keep)
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], tgt.permute(2, 0, 1)[None]))
        loss.backward()
        for o_ in opts.values():
            o_.step()
            o_.zero_grad(set_to_none=True)
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"ft {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save({k: p.detach().cpu() for k, p in params.items()}, out / "splat.pt")
    print(f"done {time.time()-t0:.0f}s -> {out/'splat.pt'}", flush=True)


if __name__ == "__main__":
    main()
