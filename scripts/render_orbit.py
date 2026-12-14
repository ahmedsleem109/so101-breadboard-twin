"""Steady showcase video of a trained splat: one smooth orbit around the work area
(the handheld capture path is shaky and passes through geometry).

Centre = mean of the part poses (out/clean/parts.json), on the desk plane; radius and
height in metres via the breadboard scale.
Run : ./run.sh scripts/render_orbit.py [--name clean] [--radius 0.45] [--height 0.40] [--secs 12]
Out : out/splat/<name>/orbit.mp4
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_splat import render  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="clean")
    ap.add_argument("--radius", type=float, default=0.25)  # capture: median 0.22 m
    ap.add_argument("--height", type=float, default=0.42)  # capture: median 0.40 m
    ap.add_argument("--arc", type=float, nargs=2, default=[-60, 190])  # covered azimuths (deg)
    ap.add_argument("--secs", type=float, default=18)
    ap.add_argument("--nocrop", action="store_true")
    ap.add_argument("--maxsize", type=float, default=0.015)
    ap.add_argument("--path", choices=["capture", "orbit"], default="capture",
                    help="capture = the filmed path, heavily smoothed (the splat is only good near it)")
    ap.add_argument("--smooth", type=int, default=25)
    a = ap.parse_args()
    out = ROOT / "out/splat" / a.name
    params = {k: v.cuda() for k, v in torch.load(out / "splat.pt").items()}
    pl = np.load(ROOT / "out/clean/plane.npz")
    Rp, c0 = pl["R"], pl["c0"]
    pj = json.load(open(ROOT / "out/clean/parts.json"))
    s = pj["scale_m_per_unit"]
    ctr_q = np.mean([p["centre"] for p in pj["parts"].values()], 0) / s
    if not a.nocrop:  # drop room/floater Gaussians: keep the desk box (desk frame, metres)
        m = (params["means"].cpu().numpy() - c0) @ Rp.T * s
        keep = ((m[:, 0] > -0.40) & (m[:, 0] < 0.42) & (m[:, 1] > -0.45) & (m[:, 1] < 0.20)
                & (m[:, 2] > -0.03) & (m[:, 2] < 0.45))
        big = torch.exp(params["scales"]).max(1).values.cpu().numpy() * s  # metres
        keep &= ~((m[:, 2] > 0.015) & (big > a.maxsize))  # big blobs in the air = floaters
        kt = torch.from_numpy(keep).cuda()
        params = {k: v[kt] for k, v in params.items()}
        print("kept", int(keep.sum()), "of", len(keep), "Gaussians")
    up = Rp[2]
    target = c0 + Rp.T @ ctr_q
    w, h, f = 1280, 720, 800.0
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    n = int(a.secs * 30)
    fr = out / "orbit_frames"
    fr.mkdir(exist_ok=True)
    if a.path == "capture":
        import pycolmap
        rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
        vs = sorted((im for im in rec.images.values() if im.name.startswith("v/")), key=lambda i: i.name)
        Cs = np.array([im.projection_center() for im in vs])
        Zs = np.array([im.cam_from_world().rotation.matrix()[2] for im in vs])  # view dirs
        k = a.smooth
        sm = lambda A: np.array([A[max(0, i - k):i + k + 1].mean(0) for i in range(len(A))])
        Cs, Zs = sm(Cs), sm(Zs)
        t = np.linspace(0, len(vs) - 1, n)
        Cs = np.array([np.interp(t, np.arange(len(vs)), Cs[:, j]) for j in range(3)]).T
        Zs = np.array([np.interp(t, np.arange(len(vs)), Zs[:, j]) for j in range(3)]).T
    for i in range(n):
        if a.path == "capture":
            C, z = Cs[i], Zs[i] / np.linalg.norm(Zs[i])
            x = np.cross(-up, z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            T = np.eye(4)
            T[:3, :3] = np.stack([x, y, z])
            T[:3, 3] = -T[:3, :3] @ C
            with torch.no_grad():
                img, _, _ = render(params, T, K, w, h, 3)
            cv2.imwrite(str(fr / f"{i:04d}.jpg"),
                        (img.clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
            continue
        u = 0.5 - 0.5 * np.cos(2 * np.pi * i / n)  # there and back, eased
        th = np.radians(a.arc[0] + u * (a.arc[1] - a.arc[0]))
        q = ctr_q + np.array([np.cos(th), np.sin(th), 0]) * a.radius / s + [0, 0, a.height / s]
        C = c0 + Rp.T @ q
        z = (target - C) / np.linalg.norm(target - C)
        x = np.cross(-up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T = np.eye(4)
        T[:3, :3] = np.stack([x, y, z])
        T[:3, 3] = -T[:3, :3] @ C
        with torch.no_grad():
            img, _, _ = render(params, T, K, w, h, 3)
        cv2.imwrite(str(fr / f"{i:04d}.jpg"),
                    (img.clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i",
                    str(fr / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    str(out / "orbit.mp4")], check=True)
    print("done", out / "orbit.mp4", n, "frames")


if __name__ == "__main__":
    main()
