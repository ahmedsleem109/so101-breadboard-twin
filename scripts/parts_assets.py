"""P2a: put the parts back as simulated parts dressed in the user's real photos.

Arduino / breadboard / HC-SR04 = boxes with real (spec) sizes at the scanned poses
(out/clean/parts.json); the top face is textured from the sharpest, most top-down
undistorted photo (homography of the top plane, 0.15 mm/texel). Jumper wires + USB cable
= centrelines traced in the raw top-down render (in the removed-object mask, non-wood
colour) -> tubes. Sim simplifications: parts are flat slabs with the photo on top (headers,
chips are pictures), sensor transducers are plain cylinders, wires are visual only.
Out: assets/parts/*.obj/.mtl/.png + twin_parts.json + wires.npz (MuJoCo-ready),
out/splat/<name>/splat.pt (desk twin + parts as Gaussians, for preview renders).
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent
C0 = 0.28209479177387814
TEX = 0.00015  # m per texel
# spec sizes (m): length, width, slab height; texture plane = slab top
SPEC = {"arduino": (0.0686, 0.0534, 0.0036), "breadboard": (0.1651, 0.0546, 0.0085),
        "sensor": (0.045, 0.020, 0.0030)}
CAP = dict(off=0.013, r=0.008, h=0.012)  # HC-SR04 transducers (lying face up)
WIRE_BOX = (-0.30, 0.22, -0.10, 0.25)  # desk x0,x1,y0,y1 where the project wires lie


def rect_pts(cx, cy, yaw, lx, ly):
    c, s_ = math.cos(yaw), math.sin(yaw)
    return cx + lx * c - ly * s_, cy + lx * s_ + ly * c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="twin")
    ap.add_argument("--name", default="twin_parts")
    a = ap.parse_args()
    pl = np.load(ROOT / "out/clean/plane.npz")
    Rp, c0 = pl["R"], pl["c0"]
    pj = json.load(open(ROOT / "out/clean/parts.json"))
    s = pj["scale_m_per_unit"]
    top = np.load(ROOT / "out/splat" / a.src / "top.npz")
    surf, hole, x0, y1, mpp = top["surf"], top["hole"], float(top["x0"]), float(top["y1"]), float(top["mpp"])
    H, W = surf.shape
    yy, xx = np.mgrid[0:H, 0:W]
    X0, Y0 = x0 + (xx + 0.5) * mpp, y1 - (yy + 0.5) * mpp

    def zdesk(x, y):
        return float(surf[int(np.clip((y1 - y) / mpp, 0, H - 1)), int(np.clip((x - x0) / mpp, 0, W - 1))])

    def to_world(q):
        return c0 + (np.asarray(q, np.float64) / s) @ Rp

    nrm = Rp[2]
    und = ROOT / "out/sfm/undist"
    rec = pycolmap.Reconstruction(und / "sparse")
    cams = []
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        M = im.cam_from_world().matrix()
        cams.append(dict(name=im.name, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
                         R=M[:, :3], t=M[:, 3], w=cam.width, h=cam.height))
    imgs = {}

    def texture(cx, cy, yaw, L, Wd, z):
        tw, th = int(round(L / TEX)), int(round(Wd / TEX))
        loc = [(-L / 2, Wd / 2), (L / 2, Wd / 2), (L / 2, -Wd / 2), (-L / 2, -Wd / 2)]  # tex TL,TR,BR,BL
        Xw = to_world([[*rect_pts(cx, cy, yaw, lx, ly), z] for lx, ly in loc])
        src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        best = (-1, None, None)
        for c in cams:
            Xc = Xw @ c["R"].T + c["t"]
            if (Xc[:, 2] <= 0).any():
                continue
            cosv = -float(c["R"][2] @ nrm)
            uv = (Xc @ c["K"].T)[:, :2] / Xc[:, 2:]
            m = 0.02 * c["w"]
            if cosv < 0.5 or (uv < m).any() or (uv[:, 0] > c["w"] - m).any() or (uv[:, 1] > c["h"] - m).any():
                continue
            if c["name"] not in imgs:
                imgs[c["name"]] = cv2.imread(str(und / "images" / c["name"]))
            Hm = cv2.getPerspectiveTransform(src, np.float32(uv))
            t_ = cv2.warpPerspective(imgs[c["name"]], Hm, (tw, th), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
            px = abs(np.linalg.det(Hm[:2, :2]))  # image px per texel^2: prefer close views
            sc = cv2.Laplacian(cv2.cvtColor(t_, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() * cosv ** 2 * min(px, 1)
            if sc > best[0]:
                best = (sc, t_, c["name"])
        return best[1], best[2]

    outA = ROOT / "assets/parts"
    outA.mkdir(parents=True, exist_ok=True)
    pts, cols, scl = [], [], []
    meta = {"frame": pj["frame"], "parts": {}}
    sheet = []

    def add(q, c, r):
        pts.append(np.asarray(q, np.float64).reshape(-1, 3))
        cols.append(np.broadcast_to(np.asarray(c, np.float32).reshape(-1, 3), pts[-1].shape).copy())
        scl.append(np.broadcast_to(np.float32(r), (len(pts[-1]),)).copy())

    rgb8 = cv2.imread(str(ROOT / "out/splat" / a.src / "top_rgb.jpg"))
    hraw = top["hgt"]
    for name, (L, Wd, hgt) in SPEC.items():
        p = pj["parts"][name]
        cx, cy = p["centre"][:2]
        yaw = p["yaw"]
        zb = zdesk(cx, cy)
        if name == "sensor":  # re-centre on the two transducer circles; it rests partly on the breadboard
            px, py = int((cx - x0) / mpp), int((y1 - cy) / mpp)
            r0 = int(0.03 / mpp)
            win = cv2.medianBlur(cv2.cvtColor(rgb8[py - r0:py + r0, px - r0:px + r0], cv2.COLOR_BGR2GRAY), 5)
            rp = CAP["r"] / mpp
            cir = cv2.HoughCircles(win, cv2.HOUGH_GRADIENT, 1.5, rp * 2.5, param1=80, param2=20,
                                   minRadius=int(rp * 0.75), maxRadius=int(rp * 1.25))
            if cir is not None and len(cir[0]) >= 2:
                c1, c2 = cir[0][:2, :2]
                gap = np.linalg.norm(c1 - c2) * mpp
                if abs(gap - 2 * CAP["off"]) < 0.006:
                    CAP["off"] = float(gap) / 2
                    mx, my = (c1 + c2) / 2 + [px - r0, py - r0]
                    cx, cy = float(x0 + (mx + 0.5) * mpp), float(y1 - (my + 0.5) * mpp)
                    yaw = math.atan2(-float(c2[1] - c1[1]), float(c2[0] - c1[0]))
                    print(f"sensor re-centred on transducers (gap {gap*1000:.1f} mm)", flush=True)
            lu = (X0 - cx) * math.cos(yaw) + (Y0 - cy) * math.sin(yaw)
            lv = -(X0 - cx) * math.sin(yaw) + (Y0 - cy) * math.cos(yaw)
            inr = (np.abs(lu) < L / 2) & (np.abs(lv) < Wd / 2) & (np.hypot(np.abs(lu) - CAP["off"], lv) > CAP["r"])
            zb = max(zb, float(np.percentile(hraw[inr], 30)) - hgt)  # PCB top seen in the scan
        tex, src = texture(cx, cy, yaw, L, Wd, zb + hgt)
        cv2.imwrite(str(outA / f"{name}_top.png"), tex)
        sheet.append(cv2.resize(tex, (int(tex.shape[1] * 300 / tex.shape[0]), 300)))
        th, tw = tex.shape[:2]
        rgb = tex[:, :, ::-1].astype(np.float32) / 255
        # --- Gaussians: top face (texture), 4 sides (edge colour, shaded)
        st = 0.0004
        nu, nv = int(L / st), int(Wd / st)
        small = cv2.resize(rgb, (nu, nv), interpolation=cv2.INTER_AREA)
        uu, vv = np.meshgrid((np.arange(nu) + 0.5) * st - L / 2, Wd / 2 - (np.arange(nv) + 0.5) * st)
        X, Y = rect_pts(cx, cy, yaw, uu, vv)
        add(np.stack([X, Y, np.full_like(X, zb + hgt)], -1), small.reshape(-1, 3), st * 0.6)
        zs = zb + (np.arange(max(1, int(hgt / st))) + 0.5) * st
        sides = [(uu[0], vv[0], small[0]), (uu[-1], vv[-1], small[-1]),
                 (uu[:, 0], vv[:, 0], small[:, 0]), (uu[:, -1], vv[:, -1], small[:, -1])]
        for lu, lv, ec in sides:
            ex, ey = rect_pts(cx, cy, yaw, lu, lv)
            for z in zs:
                add(np.stack([ex, ey, np.full_like(ex, z)], -1), ec * 0.75, st * 0.6)
        extra = []
        if name == "sensor":  # transducer cylinders, caps textured from a photo at cap height
            capz = zb + hgt + CAP["h"]
            ctex, _ = texture(cx, cy, yaw, L, Wd, capz)
            crgb = ctex[:, :, ::-1].astype(np.float32) / 255
            cv2.imwrite(str(outA / "sensor_cap.png"), ctex)
            for sgn in (-1, 1):
                ox, oy = rect_pts(cx, cy, yaw, sgn * CAP["off"], 0.0)
                extra.append(dict(pos=[sgn * CAP["off"], 0.0, hgt + CAP["h"] / 2], radius=CAP["r"],
                                  half_height=CAP["h"] / 2, rgba=[0.75, 0.75, 0.78, 1]))
                ang = np.arange(0, 2 * np.pi, st / CAP["r"])
                for z in np.arange(zb + hgt, capz, st):
                    add(np.stack([ox + CAP["r"] * np.cos(ang), oy + CAP["r"] * np.sin(ang),
                                  np.full_like(ang, z)], -1), [0.72, 0.72, 0.75], st * 0.6)
                g = np.arange(-CAP["r"], CAP["r"], st)
                gx, gy = np.meshgrid(g, g)
                k = gx ** 2 + gy ** 2 <= CAP["r"] ** 2
                lu, lv = sgn * CAP["off"] + gx[k], gy[k]  # local, rotate with the board
                tu = np.clip(((lu + L / 2) / TEX).astype(int), 0, tw - 1)
                tv = np.clip(((Wd / 2 - lv) / TEX).astype(int), 0, th - 1)
                X, Y = rect_pts(cx, cy, yaw, lu, lv)
                add(np.stack([X, Y, np.full_like(X, capz)], -1), crgb[tv, tu], st * 0.6)
        # --- OBJ box (local frame, z up from the desk), top UV = photo, sides = top edge texels
        cs = [(-L / 2, -Wd / 2), (L / 2, -Wd / 2), (L / 2, Wd / 2), (-L / 2, Wd / 2)]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        v = [f"v {x:.5f} {y:.5f} {z:.5f}" for z in (0.0, hgt) for x, y in cs]
        vt = [f"vt {u} {w}" for u, w in uvs]
        f = ["f 5/1 6/2 7/3 8/4", "f 4/4 3/3 2/2 1/1"]
        for i in range(4):
            j = (i + 1) % 4
            f.append(f"f {i+1}/{i+1} {j+1}/{j+1} {j+5}/{j+1} {i+5}/{i+1}")
        (outA / f"{name}.mtl").write_text(f"newmtl {name}\nKd 1 1 1\nmap_Kd {name}_top.png\n")
        (outA / f"{name}.obj").write_text(f"mtllib {name}.mtl\nusemtl {name}\n" + "\n".join(v + vt + f) + "\n")
        meta["parts"][name] = dict(pos=[cx, cy, zb], yaw=yaw, size=[L, Wd, hgt], mesh=f"{name}.obj",
                                   texture=f"{name}_top.png", photo=src, cylinders=extra)
        print(f"{name}: photo {src}, desk z {zb*1000:.1f} mm, tex {tw}x{th}", flush=True)

    # ---- wires + USB cable: centrelines of non-wood thin stuff in the removed mask --------
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_BGR2HSV)
    wood = (hsv[..., 0] >= 4) & (hsv[..., 0] <= 24) & (hsv[..., 1] > 100)
    X, Y = X0, Y0
    bx0, bx1, by0, by1 = WIRE_BOX
    m = (hole > 0) & ~wood & (hsv[..., 2] > 70) & (X > bx0) & (X < bx1) & (Y > by0) & (Y < by1)
    m &= cv2.erode(top["deskm"].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0  # not the desk edge
    for name, (L, Wd, _) in SPEC.items():  # not the parts themselves
        p = dict(centre=meta["parts"][name]["pos"], yaw=meta["parts"][name]["yaw"])
        lu = (X - p["centre"][0]) * math.cos(p["yaw"]) + (Y - p["centre"][1]) * math.sin(p["yaw"])
        lv = -(X - p["centre"][0]) * math.sin(p["yaw"]) + (Y - p["centre"][1]) * math.cos(p["yaw"])
        m &= ~((np.abs(lu) < L / 2 + 0.002) & (np.abs(lv) < Wd / 2 + 0.002))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, cc, st_, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(cc, [i for i in range(1, n) if st_[i, 4] >= 150]).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sk = skeletonize(m > 0)
    ky, kx = np.nonzero(sk)
    rad = np.clip(dist[ky, kx] * mpp, 0.0008, 0.0025)
    w8 = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)
    csm = cv2.GaussianBlur(rgb8.astype(np.float32) * m[..., None], (0, 0), 2) / np.maximum(w8, 1e-6)[..., None]
    wc = csm[ky, kx, ::-1] / 255
    wz = surf[ky, kx] + rad
    wq = np.stack([X[ky, kx], Y[ky, kx], wz], -1)
    add(wq, wc, rad * 0.75)
    np.savez_compressed(outA / "wires.npz", pts=wq.astype(np.float32), radius=rad.astype(np.float32),
                        rgb=wc.astype(np.float32))
    cv2.imwrite(str(ROOT / "results/wire_trace.jpg"),
                np.where(sk[..., None], np.uint8([0, 255, 255]), rgb8)[int((y1 - by1) / mpp):int((y1 - by0) / mpp),
                                                                       int((bx0 - x0) / mpp):int((bx1 - x0) / mpp)])
    meta["wires"] = dict(file="wires.npz", points=int(len(wq)), note="visual only, traced centrelines")
    (outA / "twin_parts.json").write_text(json.dumps(meta, indent=1))
    print(f"wires: {len(wq)} centreline points", flush=True)
    wsheet = sum(x.shape[1] for x in sheet)
    cv2.imwrite(str(ROOT / "results/parts_textures.jpg"), np.hstack(sheet) if wsheet < 6000 else sheet[0])

    # ---- merge into the twin splat ---------------------------------------------------------
    q = np.concatenate(pts)
    c = np.clip(np.concatenate(cols), 0, 1)
    r = np.concatenate(scl)
    P = torch.load(ROOT / "out/splat" / a.src / "splat.pt", weights_only=True)
    nn_ = len(q)
    new = {"means": torch.tensor(to_world(q), dtype=torch.float32),
           "scales": torch.log(torch.tensor(r / s, dtype=torch.float32))[:, None].repeat(1, 3),
           "quats": torch.tensor([1.0, 0, 0, 0]).repeat(nn_, 1),
           "opacities": torch.full((nn_,), math.log(0.99 / 0.01)),
           "sh0": ((torch.tensor(c) - 0.5) / C0)[:, None], "shN": torch.zeros(nn_, 15, 3)}
    out = ROOT / "out/splat" / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.cat([P[k], new[k].to(P[k].dtype)]) for k in P}, out / "splat.pt")
    print(f"added {nn_} part/wire Gaussians -> {out/'splat.pt'}", flush=True)


if __name__ == "__main__":
    main()
