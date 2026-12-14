"""P1c: train a Gaussian splat (gsplat) on the undistorted COLMAP set, then render a
fly-through along the phone's own (smoothed) video path.

Run : scripts/guarded.sh scripts/train_splat.py [--steps 7000] [--down 2] [--images DIR]
Out : out/splat/<name>/splat.pt, flythrough.mp4, preview_<step>.jpg
"""
import argparse
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

ROOT = Path(__file__).resolve().parent.parent
dev = "cuda"


def load(undist, images_dir, down):
    rec = pycolmap.Reconstruction(undist / "sparse")
    views = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        cam = rec.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        img = cv2.imread(str(images_dir / im.name))[:, :, ::-1]
        h, w = img.shape[0] // down, img.shape[1] // down
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        K = np.array([[fx / down, 0, cx / down], [0, fy / down, cy / down], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :4] = im.cam_from_world().matrix()
        views.append(dict(name=im.name, img=torch.from_numpy(img.copy()), K=K, T=T))
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()]) / 255.0
    return views, pts, cols


def init_params(pts, cols, scene_scale):
    N = len(pts)
    means = torch.tensor(pts, dtype=torch.float32)
    # mean distance to 3 nearest neighbours, on the GPU in chunks (a full CPU cdist
    # of 111k x 20k floats is ~9 GB and got the run killed for low RAM)
    mg = means.to(dev)
    dist = torch.empty(N, device=dev)
    for s in range(0, N, 2048):
        dd = torch.cdist(mg[s:s + 2048], mg)
        dist[s:s + 2048] = dd.topk(4, largest=False).values[:, 1:].mean(1)
        del dd
    dist = dist.cpu()
    C0 = 0.28209479177387814
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(torch.log(dist.clamp(min=1e-7))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(N, 4)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1))),
        "sh0": torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32) - 0.5) / C0)[:, None]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3,
           "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
            for k, lr in lrs.items()}
    return params, opts


def render(params, T, K, w, h, sh_deg):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    out, alpha, info = rasterization(
        params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
        torch.sigmoid(params["opacities"]), colors,
        torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
        torch.as_tensor(K, dtype=torch.float32, device=dev)[None], w, h,
        sh_degree=sh_deg, packed=False)
    return out[0], alpha[0], info


def ssim(a, b):  # a,b: 1x3xHxW
    k = torch.ones(3, 1, 11, 11, device=dev) / 121
    mu_a, mu_b = F.conv2d(a, k, groups=3), F.conv2d(b, k, groups=3)
    va = F.conv2d(a * a, k, groups=3) - mu_a ** 2
    vb = F.conv2d(b * b, k, groups=3) - mu_b ** 2
    cov = F.conv2d(a * b, k, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
            ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean()


def slerp_path(views, mult=2, win=4):
    """Smoothed camera path through the video frames (folder v/), in capture order."""
    vs = [v for v in views if v["name"].startswith("v/")]
    C = np.array([-v["T"][:3, :3].T @ v["T"][:3, 3] for v in vs])
    Rs = np.array([v["T"][:3, :3] for v in vs])
    def smooth(a):
        out = np.copy(a)
        for i in range(len(a)):
            out[i] = a[max(0, i - win):i + win + 1].mean(0)
        return out
    C, Rs = smooth(C), smooth(Rs)
    path = []
    for i in range(len(vs) - 1):
        for t in np.linspace(0, 1, mult, endpoint=False):
            c = (1 - t) * C[i] + t * C[i + 1]
            R = (1 - t) * Rs[i] + t * Rs[i + 1]
            u, _, vt = np.linalg.svd(R)
            R = u @ vt
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = -R @ c
            path.append(T)
    return path, vs[0]["K"], vs[0]["wh"][0], vs[0]["wh"][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--down", type=int, default=2)
    ap.add_argument("--images", default=str(ROOT / "out/sfm/undist/images"))
    ap.add_argument("--name", default="raw")
    a = ap.parse_args()
    out = ROOT / "out/splat" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    views, pts, cols = load(ROOT / "out/sfm/undist", Path(a.images), a.down)
    cams = np.array([-v["T"][:3, :3].T @ v["T"][:3, 3] for v in views])
    scene_scale = float(np.linalg.norm(cams - cams.mean(0), axis=1).max()) * 1.1
    print(f"{len(views)} views, {len(pts)} pts, scene_scale {scene_scale:.2f}", flush=True)
    params, opts = init_params(pts, cols, scene_scale)
    strat = DefaultStrategy(refine_stop_iter=int(a.steps * 0.75), reset_every=3000,
                            refine_every=100, verbose=False)
    strat.check_sanity(params, opts)
    state = strat.initialize_state(scene_scale=scene_scale)
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.steps))
    gt_all = []
    for v in views:  # images live on the GPU only (keeps host RAM low)
        v["wh"] = (v["img"].shape[1], v["img"].shape[0])
        gt_all.append(v.pop("img").to(dev))
    del pts, cols
    rng = np.random.default_rng(0)
    for step in range(a.steps):
        v = views[i := int(rng.integers(len(views)))]
        gt = gt_all[i].float() / 255.0
        h, w = gt.shape[:2]
        sh_deg = min(3, step // 1000)
        img, _, info = render(params, v["T"], v["K"], w, h, sh_deg)
        strat.step_pre_backward(params, opts, state, step, info)
        l1 = (img - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strat.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 500 == 0 or step == a.steps - 1:
            psnr = -10 * math.log10(float(((img - gt) ** 2).mean()) + 1e-10)
            print(f"step {step} loss {loss.item():.4f} psnr {psnr:.2f} N {len(params['means'])} "
                  f"{time.time()-t0:.0f}s", flush=True)
    torch.save({k: p.detach().cpu() for k, p in params.items()}, out / "splat.pt")
    with torch.no_grad():
        prev = torch.cat([img, gt], 1).clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255
        cv2.imwrite(str(out / f"preview_{a.steps}.jpg"), prev.astype(np.uint8))
        path, K, w, h = slerp_path(views)
        fr = out / "frames"
        fr.mkdir(exist_ok=True)
        for j, T in enumerate(path):
            im, _, _ = render(params, T, K, w, h, 3)
            cv2.imwrite(str(fr / f"{j:05d}.jpg"),
                        (im.clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i",
                    str(fr / "%05d.jpg"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    str(out / "flythrough.mp4")], check=True)
    print(f"done {time.time()-t0:.0f}s -> {out/'flythrough.mp4'} ({len(path)} frames)", flush=True)


if __name__ == "__main__":
    main()
