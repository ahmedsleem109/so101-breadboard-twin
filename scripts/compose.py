"""P3 compositor: the robot (MuJoCo) drawn into the real desk (Gaussian splat), front + wrist camera.

Same camera in both renderers: MuJoCo world = desk frame (plane.npz c0/R, metres); the splat lives in COLMAP
units -> world-to-camera T = [Rcv Rp | -Rcv Rp c0 - Rcv p / s], depth x s = metres.
Layers
  splat  : out/splat/twin (cleaned desk + laptop, NO parts) -> RGB + expected depth.
  MuJoCo : everything simulated (robot, Uno, breadboard, sensor, plugs, cables). The desk heightfield and the
           grey laptop box are hidden (they are in the splat). Mask = MuJoCo depth < far plane.
  merge  : per pixel the nearer one wins (2 mm bias), 1 px soft edge.
  shadow : shadow map from the "top" camera (light straight down, like the room's ceiling light): splat pixel ->
           3D point (splat depth) -> top view; if sim geometry is above it, darken, softer + weaker with height.
Why not the twin_parts splat for the parts: the sensor and wire ends MOVE in the task; baked parts would ghost.
Sim simplifications: one overhead light for the shadow; MuJoCo shading on the parts (no relighting of the splat).
Occlusion: the splat hides sim pixels only where it is a real raised thing (> 8 mm above the scanned desk, over
  the laptop/keyboard footprint + 6 cm, outside the removed-object footprint) AND nearer; raised splat elsewhere =
  floaters (off the filmed path); desk-level splat never hides the sim (its depth noise > 2 mm
  would eat cables lying on the desk).
Front camera = a real capture view (all task points centred) -> the splat is at its best there.
Run : scripts/guarded.sh scripts/compose.py [--secs 6] [--w 640 --h 480]
Out : results/p3_compose.mp4 (top: composite, bottom: plain sim), results/p3_compose.jpg, results/p3_compose.txt
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

sys.path.insert(0, str(Path(__file__).parent))
import twin as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
dev = "cuda"


def load_splat(name="twin", maxsize=0.015):
    pl = np.load(ROOT / "out/clean/plane.npz")
    Rp, c0 = pl["R"], pl["c0"]
    s = json.load(open(ROOT / "out/clean/parts.json"))["scale_m_per_unit"]
    P = torch.load(ROOT / "out/splat" / name / "splat.pt", weights_only=True)
    m = (P["means"].numpy() - c0) @ Rp.T * s  # desk frame, metres (same crop as render_orbit.py)
    keep = ((m[:, 0] > -0.40) & (m[:, 0] < 0.42) & (m[:, 1] > -0.45) & (m[:, 1] < 0.20)
            & (m[:, 2] > -0.03) & (m[:, 2] < 0.45))
    big = torch.exp(P["scales"]).max(1).values.numpy() * s
    keep &= ~((m[:, 2] > 0.015) & (big > maxsize))  # floaters
    k = torch.from_numpy(keep)
    return {kk: v[k].to(dev) for kk, v in P.items()}, Rp, c0, s


class Compositor:
    def __init__(self, tw, w=640, h=480, splat="twin"):
        self.tw, self.w, self.h = tw, w, h
        m = tw.m
        self.P, self.Rp, self.c0, self.s = load_splat(splat)
        hide = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "desk")]
        lap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "laptop")
        hide += [g for g in range(m.ngeom) if m.geom_bodyid[g] == lap]
        m.geom_group[hide] = 5
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[5] = 0
        self.opt.sitegroup[:] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0  # alpha-0 rope limits still write depth
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w, 2048)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h, 2048)
        # MuJoCo's own light shadows OFF: on the photo-textured parts they drew a big stair-stepped dark patch in the
        # close insert camera (not fixed by an 8192 map / tighter frustum); the splat gets the soft shadow() instead
        m.light_castshadow[:] = 0
        self.rd = mujoco.Renderer(m, h, w)
        self.rs = mujoco.Renderer(m, SM, SM)  # shadow map (2048: 1024 gave a jagged arm-shadow edge)
        self.far = m.stat.extent * m.vis.map.zfar
        self.top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        top = np.load(ROOT / "out/splat/twin/top.npz")  # removed-object mask (real parts, wires, clutter)
        self.hole = cv2.dilate(top["hole"], np.ones((9, 9), np.uint8)) > 0  # +2 mm
        occ = np.zeros_like(top["hole"])  # the only real raised things kept in the scan: laptop (+ keyboard)
        x0, y1, mpp = float(top["x0"]), float(top["y1"]), float(top["mpp"])
        for poly in (T.LAPTOP, T.KEYB):
            px = np.array([[(x - x0) / mpp, (y1 - y) / mpp] for x, y in poly], np.int32)
            cv2.fillPoly(occ, [px], 1)
        self.occ0 = occ > 0  # laptop base footprint; the dilated ring is for the screen only (tall)
        self.occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241, 241))) > 0  # +6 cm (screen)
        v, u = np.mgrid[0:h, 0:w]
        self.pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, float)], -1).reshape(-1, 3)

    # -- cameras -------------------------------------------------------------------------------------------
    def cam_pose(self, cid):
        """MuJoCo camera -> (position, OpenCV world-to-cam rotation, K) in the desk frame."""
        m, d = self.tw.m, self.tw.d
        p = d.cam_xpos[cid].copy()
        Rm = d.cam_xmat[cid].reshape(3, 3)  # columns = cam x, y, z (looks along -z, y up)
        Rcv = np.stack([Rm[:, 0], -Rm[:, 1], -Rm[:, 2]])
        f = (self.h / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        K = np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1]])
        return p, Rcv, K

    def set_camera(self, cid, C, Rcv, fovy):
        """Place a fixed (worldbody) MuJoCo camera at desk-frame centre C with OpenCV rotation Rcv."""
        m = self.tw.m
        Rm = np.stack([Rcv[0], -Rcv[1], -Rcv[2]], 1)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rm.reshape(-1))
        m.cam_pos[cid], m.cam_quat[cid], m.cam_fovy[cid] = C, q, fovy
        m.cam_mode[cid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        d = self.tw.d  # live pose too: renders read d.cam_x*, which mj_forward would only fill on the next step
        d.cam_xpos[cid], d.cam_xmat[cid] = C, Rm.reshape(-1)

    # -- layers --------------------------------------------------------------------------------------------
    def splat(self, p, Rcv, K):
        Tw = np.eye(4)
        Tw[:3, :3] = Rcv @ self.Rp
        Tw[:3, 3] = -Rcv @ self.Rp @ self.c0 - Rcv @ p / self.s
        P = self.P
        with torch.no_grad():
            out, alpha, _ = rasterization(
                P["means"], F.normalize(P["quats"], dim=-1), torch.exp(P["scales"]),
                torch.sigmoid(P["opacities"]), torch.cat([P["sh0"], P["shN"]], 1),
                torch.as_tensor(Tw, dtype=torch.float32, device=dev)[None],
                torch.as_tensor(K, dtype=torch.float32, device=dev)[None], self.w, self.h,
                sh_degree=3, packed=False, render_mode="RGB+ED")
        o = out[0].cpu().numpy()
        return np.clip(o[..., :3], 0, 1), o[..., 3] * self.s, alpha[0, ..., 0].cpu().numpy()

    def sim(self, rd, cam):
        rd.update_scene(self.tw.d, camera=cam, scene_option=self.opt)
        rgb = rd.render().astype(np.float32) / 255
        rd.enable_depth_rendering()
        rd.update_scene(self.tw.d, camera=cam, scene_option=self.opt)
        dep = rd.render().copy()
        rd.disable_depth_rendering()
        return rgb, dep

    def shadow(self, X):
        """Shadow strength (0..1) per pixel of the splat layer, from the top-camera shadow map."""
        _, D = self.sim(self.rs, self.top)
        pt, Rt, Kt = self.cam_pose(self.top)
        Kt = Kt * [[SM / self.w, 1, SM / self.w], [1, SM / self.h, SM / self.h], [1, 1, 1]]
        c = (X - pt) @ Rt.T
        uv = c @ Kt.T
        # filtered lookup (bilinear over a 3x3 texel kernel): nearest-texel lookups gave stair-step shadow edges in
        # the close insert camera, where one shadow-map texel covers many screen pixels
        uf, vf = uv[:, 0] / uv[:, 2] - 0.5, uv[:, 1] / uv[:, 2] - 0.5
        u0, v0 = np.floor(uf).astype(int), np.floor(vf).astype(int)
        fu, fv = uf - u0, vf - v0
        sh = np.zeros(len(X)); wsum = np.zeros(len(X))
        for du in range(-1, 3):
            wu = np.select([du == -1, du == 0, du == 1, du == 2], [1 - fu, np.ones_like(fu), np.ones_like(fu), fu])
            for dv in range(-1, 3):
                wv = np.select([dv == -1, dv == 0, dv == 1, dv == 2], [1 - fv, np.ones_like(fv), np.ones_like(fv), fv])
                u, v = u0 + du, v0 + dv
                ok = (u >= 0) & (u < SM) & (v >= 0) & (v < SM) & (c[:, 2] > 0)
                gap = np.zeros(len(X))
                gap[ok] = c[ok, 2] - D[v[ok], u[ok]]  # how far the occluder is above the point (m)
                w = wu * wv
                sh += w * np.where(gap > 0.002, np.exp(-gap / 0.12), 0); wsum += w
        sh = (sh / wsum).reshape(self.h, self.w).astype(np.float32)
        return cv2.GaussianBlur(sh, (0, 0), 2.5 * self.w / 960)  # soft edge, scaled to frame size

    def _cell(self, X):
        c = self.tw.cables
        r = np.clip(((c.y1 - X[..., 1]) / c.mpp).astype(int), 0, c.surf.shape[0] - 1)
        k = np.clip(((X[..., 0] - c.x0) / c.mpp).astype(int), 0, c.surf.shape[1] - 1)
        return r, k

    def desk_h(self, X):
        """Height of desk-frame points above the scanned desk surface (m)."""
        r, k = self._cell(X)
        return X[..., 2] - self.tw.cables.surf0[r, k]  # NOT surf: it has the laptop top raised in (cables rest
        # there), which made the laptop deck 0 mm "high" and the seated USB-A shell drew over it

    def in_hole(self, X):
        """Point lies over the removed-object footprint (and below 6 cm): what is there is the sim's now."""
        r, k = self._cell(X)
        return self.hole[r, k] & (self.desk_h(X) < 0.06)

    def render(self, cam):
        cid = cam if isinstance(cam, int) else mujoco.mj_name2id(self.tw.m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        p, Rcv, K = self.cam_pose(cid)
        bg, zs, a = self.splat(p, Rcv, K)
        fg, zm = self.sim(self.rd, cid)
        X = p + (self.pix @ np.linalg.inv(K).T * zs.reshape(-1, 1)) @ Rcv  # splat surface, desk frame
        hole = self.in_hole(X).reshape(self.h, self.w)
        zs = np.where(a > 0.5, zs, 10.0)
        mask = zm < self.far * 0.999
        r, k = self._cell(X)
        hX = self.desk_h(X)
        # laptop only: base footprint from 8 mm up; the +6 cm screen ring only from 4 cm up (low scan smudges in the
        # ring cut a notch out of the foam block next to the laptop)
        raised = (((hX > 0.008) & self.occ0[r, k]) | ((hX > 0.04) & self.occ[r, k])).reshape(self.h, self.w) & ~hole
        occl = mask & raised & (zs + 0.002 < zm)
        front = (mask & ~occl).astype(np.float32)
        self.dbg = dict(occl=occl, X=X.reshape(self.h, self.w, 3), zs=zs, zm=zm, a=a, hX=hX.reshape(self.h, self.w),
                        occ0=self.occ0[r, k].reshape(self.h, self.w), hole=hole)
        front = cv2.GaussianBlur(front, (3, 3), 0.6)[..., None]
        sh = self.shadow(X)[..., None]
        self.dbg['sh'] = sh[..., 0]
        bgs = bg * (1 - 0.55 * sh)
        # unscanned space (splat alpha ~0, was pure black): the scan's edge colours carried outward (inpaint at 1/8
        # size, blurred, darkened toward the top) so it reads as an out-of-focus room, not a hole
        A = np.clip(a, 0, 1)[..., None]
        sw, sh_ = max(self.w // 8, 8), max(self.h // 8, 8)
        small = (cv2.resize(np.clip(bgs / np.maximum(A, 1e-3), 0, 1), (sw, sh_)) * 255).astype(np.uint8)
        hole_s = (cv2.resize(A[..., 0], (sw, sh_)) < 0.6).astype(np.uint8)
        room = cv2.inpaint(small, hole_s, 6, cv2.INPAINT_TELEA).astype(np.float32) / 255
        room = cv2.GaussianBlur(cv2.resize(room, (self.w, self.h)), (0, 0), self.w / 40)
        room *= np.linspace(0.45, 0.85, self.h, dtype=np.float32)[:, None, None]
        bgs = bgs + room * (1 - A)
        comp = fg * front + bgs * (1 - front)
        return comp, fg, dict(mask=mask, cover=float(front.mean()), splat_alpha=float((a > 0.5).mean()))


SM = 2048


def pick_front_view(comp, points):
    """The capture view in which all task points sit most centred. Portrait phone frames are turned 90 deg about
    the optical axis (long side horizontal), field of view of the long side kept."""
    import pycolmap
    rec = pycolmap.Reconstruction(ROOT / "out/sfm/undist/sparse")
    best = None
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        M = im.cam_from_world().matrix()
        Rc, tc = M[:, :3], M[:, 3]
        Rcv = Rc @ comp.Rp.T  # desk -> cam rotation
        C = comp.Rp @ (-Rc.T @ tc - comp.c0) * comp.s
        if not (0.25 < C[2] < 0.6):
            continue
        fx = cam.params[0]
        lfov = 2 * np.arctan(max(cam.width, cam.height) / 2 / fx)
        if cam.height > cam.width:
            Rcv = np.stack([Rcv[1], -Rcv[0], Rcv[2]])
            if Rcv[1] @ [0, 0, 1] > 0:  # keep the desk's up toward the image top
                Rcv = np.stack([-Rcv[0], -Rcv[1], Rcv[2]])
        f = comp.w / 2 / np.tan(lfov / 2)
        q = (points - C) @ Rcv.T
        if (q[:, 2] <= 0.05).any():
            continue
        uv = np.stack([q[:, 0] / q[:, 2] * f + comp.w / 2, q[:, 1] / q[:, 2] * f + comp.h / 2], 1)
        mg = np.min(np.minimum(uv / [comp.w, comp.h], 1 - uv / [comp.w, comp.h]))
        if best is None or mg > best[0]:
            best = (mg, im.name, C, Rcv, float(np.degrees(2 * np.arctan(comp.h / 2 / f))))
    mg, name, C, Rcv, fovy = best
    return name, C, Rcv, fovy, float(mg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=6)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=480)
    a = ap.parse_args()
    b = json.loads((ROOT / "assets/twin/arm_base.json").read_text())
    tw = T.Twin(T.build(tuple(b["xy"]), b["yaw"]))
    m, d = tw.m, tw.d
    log = []
    say = lambda *x: (print(*x, flush=True), log.append(" ".join(str(y) for y in x)))
    comp = Compositor(tw, a.w, a.h)

    # wired state (stage A done), as in p2_check E
    tw.reset()
    tw.force_seat("sensor", ["bb_a33", "bb_a32", "bb_a31", "bb_a30"])
    for w_, h_ in {"w5v": "bb_c33", "wtrig": "bb_c32", "wecho": "bb_c31", "wgnd": "bb_c30"}.items():
        tw.force_seat(f"{w_}_bb", [h_])
    tw.force_seat("usbB", ["ar_USB"]); tw.force_seat("usbA", ["lap_USB"])
    site = lambda n: tw._site_frame(tw.holes[n][0])[0]
    eye_p, eye_R = tw._site_frame(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye"))
    base = np.array([*b["xy"], 0.02])
    pts = np.array([base, site("bb_a31"), site("ar_USB"), site("lap_USB"), eye_p + eye_R[:, 2] * 0.12])
    name, C, Rcv, fovy, mg = pick_front_view(comp, pts)
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    comp.set_camera(fid, C, Rcv, fovy)
    say(f"front camera = capture view {name}: pos {np.round(C, 3)} fovy {fovy:.1f} (task points margin {mg:.2f})")

    # keyframes: rest -> over the breadboard -> hand on the sonar beam 15 cm, 5 cm, 15 cm -> rest
    ik = T.ArmIK(m)
    up = np.array([0, 0, 1.0])
    keys = [ik.solve((base + site("bb_c31")) / 2 + [0, 0, 0.15], None),
            ik.solve(site("bb_c31") + [0, 0, 0.06], -up),
            ik.solve(eye_p + eye_R[:, 2] * 0.15, None),
            ik.solve(eye_p + eye_R[:, 2] * 0.05, None),
            ik.solve(eye_p + eye_R[:, 2] * 0.15, None)]
    say("keyframe IK ok:", [k["ok"] for k in keys], "pos err mm", [round(k["pos_err"] * 1000, 1) for k in keys])
    Q = np.array([k["q"] for k in keys] + [keys[0]["q"]])
    n = int(a.secs * 30)
    fr = RES / "p3_frames"
    fr.mkdir(parents=True, exist_ok=True)
    covers = []
    for i in range(n):
        t = i / (n - 1) * (len(Q) - 1)
        j = min(int(t), len(Q) - 2); u = t - j
        u = 0.5 - 0.5 * np.cos(np.pi * u)
        d.qpos[ik.qa] = Q[j] * (1 - u) + Q[j + 1] * u
        d.ctrl[:5] = d.qpos[ik.qa]
        mujoco.mj_forward(m, d)
        st = tw.status()
        row = []
        for cam in ("front", "wrist"):
            cimg, fimg, info = comp.render(cam)
            row.append((cimg, fimg))
            covers.append(info["splat_alpha"])
        top = np.hstack([r[0] for r in row]); bot = np.hstack([r[1] for r in row])
        img = (np.vstack([top, bot])[..., ::-1] * 255).astype(np.uint8)
        for txt, x, y in ((st["serial"], 12, 30), ("composite: real desk scan + sim", 12, a.h - 12),
                          ("plain sim", 12, 2 * a.h - 12), ("front", a.w - 70, 30), ("wrist", 2 * a.w - 70, 30)):
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(fr / f"{i:04d}.jpg"), img)
        if i == int(n * 0.55):
            cv2.imwrite(str(RES / "p3_compose.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(fr / "%04d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(RES / "p3_compose.mp4")], check=True)
    cv = np.array(covers).reshape(-1, 2)
    say(f"splat coverage (alpha>0.5): front {cv[:, 0].mean():.3f}  wrist min {cv[:, 1].min():.3f} mean {cv[:, 1].mean():.3f}")
    say("done results/p3_compose.mp4", n, "frames")
    (RES / "p3_compose.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
