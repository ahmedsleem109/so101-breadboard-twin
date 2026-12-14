"""P4 scripted build: the SO-101 plugs 4 jumper ends (c33..c30), the HC-SR04 (a33..a30) and the USB cable
(Arduino + laptop), then waves its hand in front of the sensor. Physics-stepped (position actuators), insertion by
Twin's press rule (not force_seat), recorded through the Compositor (front + wrist).

Sim simplifications (label them):
- GRASP RULE: when the jaws close with the gripper frame within GRASP_TOL of the part's grasp point, the part is
  welded to the gripper (no friction grasp). The gripper does not collide with loose parts (robot geoms contype 4).
- The sensor and the 4 jumper free ends start standing in a black anti-static foam block (pins held by a weld
  until grasped). Why: the 5-joint arm can only insert straight down at the board (15 cm from its base), so parts
  must start pin-down; it cannot turn a flat-lying part over in the hand.
- Held parts weigh >= 50 g in the physics (weld stiffness scales with inertia; a 1 g plug pivoted in the hand).
- Loose parts do not collide with each other; the jaws sink into the (soft) foam without contact.

  ./scripts/guarded.sh scripts/p4_build.py                     # full video -> results/p4_build.mp4 (transit 2x)
  ./run.sh scripts/p4_build.py --norender                      # physics + log only (fast)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FPS, DT = 30, 0.001
SPF = int(round(1 / FPS / DT))          # physics steps per video frame
GRASP_TOL = 0.008
TOP_H, TOP_TILT, TOP_FOVY = 0.40, 35.0, 46.0  # top camera: m above the task centre, deg tilt, deg
CLOSE_DIST, CLOSE_FOVY = (0.085, 0.075), 36.0  # close insert camera: m sideways, m up from the hole; deg
FOAM_XY, FOAM_SIZE = (-0.035, -0.035), (0.040, 0.014, 0.005)  # half sizes, metres; reachable free desk spot
SENSOR_SLOT, PLUG_SLOTS = (0.012, 0.0), [(-0.026, y) for y in (-0.009, -0.003, 0.003, 0.009)]  # foam local xy
OPEN = 0.9
CLOSE = {"sensor": 0.03, "usbB": 0.30, "usbA": 0.30}         # gripper angle that visually touches the part
CLOSE_DUPONT = 0.04
PARTS = ["sensor", "usbA", "usbB"] + [f"{w}_bb" for w, _ in T.WIRES] + [f"{w}_ar" for w, _ in T.WIRES]
FAST_MOVES = {"above", "far-up", "far", "lift", "retreat"}  # go() labels sped up 2x in the edit
WIRE_HOLES = {"w5v": "bb_c33", "wtrig": "bb_c32", "wecho": "bb_c31", "wgnd": "bb_c30"}
SENSOR_HOLES = ["bb_a33", "bb_a32", "bb_a31", "bb_a30"]


def build_scene(b, cab=None):
    xml = T.build(tuple(b["xy"]), b["yaw"], poses=cab and cab[0], cables=cab and cab[1])
    s = xml.read_text()
    fz = T.desk_z(*FOAM_XY) + FOAM_SIZE[2]
    fq = T.yaw_quat(T.PARTS["breadboard"]["yaw"])
    foam = (f'<body name="foam" pos="{FOAM_XY[0]:.5f} {FOAM_XY[1]:.5f} {fz:.5f}" quat="{T.fmt(fq)}">'
            f'<geom name="foam" type="box" size="{T.fmt(FOAM_SIZE)}" rgba="0.06 0.06 0.07 1" contype="2" conaffinity="2"/></body>')  # soft: jaws may sink in
    s = s.replace("</worldbody>", foam + "\n  </worldbody>", 1)
    welds = "".join(f'<weld name="grasp_{p}" body1="{p}" body2="gripper" active="false" solref="0.004 1"/>' for p in PARTS)
    s = s.replace("</equality>", welds + "</equality>", 1)
    out = xml.parent / "scene_p4.xml"
    out.write_text(s)
    (xml.parent / "scene_p4_meta.json").write_text((xml.parent / "scene_meta.json").read_text())
    return out


class PlainComp:
    """Plain MuJoCo renderer with the Compositor's interface: no desk scan / Gaussian splat needed."""
    def __init__(self, tw, w, h):
        self.tw, self.dbg = tw, {}
        self.r = mujoco.Renderer(tw.m, h, w)

    def set_camera(self, cid, C, Rcv, fovy):
        m, d = self.tw.m, self.tw.d
        Rm = np.stack([Rcv[0], -Rcv[1], -Rcv[2]], 1)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rm.reshape(-1))
        m.cam_pos[cid], m.cam_quat[cid], m.cam_fovy[cid] = C, q, fovy
        m.cam_mode[cid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        d.cam_xpos[cid], d.cam_xmat[cid] = C, Rm.reshape(-1)

    def render(self, cam):
        self.r.update_scene(self.tw.d, camera=cam)
        return self.r.render().astype(np.float32) / 255.0, None, None


class Builder:
    def __init__(self, a, cab=None):
        """cab = (plug poses, cable vertices) from pass 1 (cable_pass); None = model without cables."""
        self.a = a
        b = json.loads((ROOT / "assets/twin/arm_base.json").read_text())
        xml = build_scene(b, cab)
        meta = xml.parent / "scene_meta.json"
        meta.write_text((xml.parent / "scene_p4_meta.json").read_text())
        self.tw = tw = T.Twin(xml)
        self.m, self.d = m, d = tw.m, tw.d
        self.base = np.array([*b["xy"], tw.meta["base"]["z"]])
        self.ik = T.ArmIK(m)
        self.dk = mujoco.MjData(m)
        self.gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.gj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]
        self.eq = {p: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{p}") for p in PARTS}
        # collision classes: robot 4/1 (hits desk + boards, not loose parts), loose parts 2/1 (hit desk + boards)
        robot_bodies = {i for i in range(m.nbody) if self._is_robot(i)}
        for g in range(m.ngeom):
            if (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0) or m.geom(g).name == "base_cable":
                continue                                  # base_cable: cables-only box (0/8)
            if m.geom_bodyid[g] in robot_bodies:
                m.geom_contype[g], m.geom_conaffinity[g] = 4, 1
        self.part_geoms = {}
        for p in PARTS:
            bid = tw.plugs[p]["bid"]
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and not (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)]
            self.part_geoms[p] = gs
        self._loose_collision()
        # pins: stiff direct contact (light parts make the default solref very soft: a dupont pin sank 5 mm at 1.2 N)
        for P_ in tw.plugs.values():
            m.geom_solref[P_["pins"]] = (-50000, -60); m.geom_solimp[P_["pins"]] = (0.95, 0.99, 0.0005, 0.5, 2); m.geom_solmix[P_["pins"]] = 1000
        # gripper-frame quantities (gripper body frame)
        mujoco.mj_forward(m, d)
        Rg, pg = d.xmat[self.gid].reshape(3, 3), d.xpos[self.gid]
        Rs, ps = d.site_xmat[self.ik.site].reshape(3, 3), d.site_xpos[self.ik.site]
        self.tcp = Rg.T @ (ps - pg)                       # gripperframe in gripper body
        self.appr = Rg.T @ (Rs @ self.ik.ax_local)        # approach axis in gripper body
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        jb = m.jnt_bodyid[jid]
        jax = d.xmat[jb].reshape(3, 3) @ m.jnt_axis[jid]
        jaw = np.cross(Rg @ self.appr, jax)
        self.jaw = Rg.T @ (jaw / np.linalg.norm(jaw))     # jaw opening axis in gripper body
        self.held = None
        self.frames, self.caption, self.fi = [], "", 0
        self.fast, self.fast_frames = False, []   # transit frames: shown at 2x in the edit
        self.log = []
        self.comp = None
        self.meta, self.look = [], None          # --short: per-frame status + smoothed camera target
        self.close, self.close_part = None, None  # (hole pos, hole axis) while inserting: 2nd close side camera
        self.t0 = time.time()

    def _is_robot(self, bid):
        while bid > 0:
            if self.m.body(bid).name == "base":
                return True
            bid = self.m.body_parentid[bid]
        return False

    def _loose_collision(self):
        for p, gs in self.part_geoms.items():
            if p in self.tw.seated:
                continue
            for g in gs:
                self.m.geom_contype[g], self.m.geom_conaffinity[g] = 2, 1

    def say(self, *x):
        s = " ".join(str(y) for y in x)
        print(f"[{self.d.time:6.2f}s] {s}", flush=True)
        self.log.append(f"[{self.d.time:6.2f}s] {s}")

    # ------------------------------------------------------------ setup
    def place(self):
        """Parts to their start spots (pass 1 and 2: the cables are built from these poses)."""
        tw, m, d = self.tw, self.m, self.d
        # sensor + 4 jumper ends upright in the foam, pins 6 mm deep
        fb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "foam")
        fR, fp = d.xmat[fb].reshape(3, 3), d.xpos[fb]
        slot = lambda xy: fp + fR @ np.array([xy[0], xy[1], FOAM_SIZE[2] - 0.006])
        self.park("sensor", self.sensor_target_R(), slot(SENSOR_SLOT))
        P_ = tw.plugs["usbA"]                      # USB-A start spot off the laptop footprint (P2 spot touched the case)
        tw._set_pose("usbA", np.array([0.060, -0.015, T.desk_z(0.060, -0.015) + 0.0041]), d.xmat[P_["bid"]].reshape(3, 3).copy())
        for (w, _), xy in zip(T.WIRES, PLUG_SLOTS):
            self.park(f"{w}_bb", fR.copy(), slot(xy))
        # USB-A plug: flip it so its keyed side matches the laptop port when picked top-down (checked in _keyed)
        mujoco.mj_forward(m, d)
        bad = {(m.geom(d.contact[i].geom1).name, m.geom(d.contact[i].geom2).name) for i in range(d.ncon)}
        bad = {c for c in bad if not any(k in c[0] + c[1] for k in ("_ar_", "desk"))}
        self.say("setup contacts (should be none):", sorted(bad))

    def cable_pass(self):
        """Pass 1 (no cables): plug start poses + each cable's start shape."""
        self.place()
        d = self.d
        poses = {p: (d.xpos[self.tw.plugs[p]["bid"]].copy(), d.xquat[self.tw.plugs[p]["bid"]].copy()) for p in T.CABLE_PLUGS}
        return poses, self.tw.cable_arcs()

    def setup(self):
        tw, m, d = self.tw, self.m, self.d
        self.place()
        t0 = time.time()
        tw.settle(1.0)                                   # cables fall onto the desk/parts (robot holds home)
        self.say(f"cables settled ({time.time() - t0:.1f} s wall)")
        q = None
        for az in np.radians([-60, -45, -75]):        # rest: gripper down, above the desk; first reachable target wins
            for r, z in ((0.15, 0.12), (0.18, 0.10), (0.20, 0.08), (0.22, 0.10), (0.18, 0.14)):
                qq = self.ik_solve([(self.tcp, self.base + np.array([np.cos(az), np.sin(az), 0]) * r + [0, 0, z], 1)],
                                   [(self.appr, np.array([0, 0, -1.0]), 1)], iters=120, seeds=3)
                if q is None or qq["pos_err"] + 0.002 * qq["ang_err"] < q["pos_err"] + 0.002 * q["ang_err"]:
                    q = qq
                if q["pos_err"] < 0.003 and q["ang_err"] < 3:
                    break
            if q["pos_err"] < 0.003 and q["ang_err"] < 3:
                break
        self.rest = q["q"]
        d.qpos[self.ik.qa] = self.rest; d.ctrl[:5] = self.rest
        d.qpos[self.gj] = 0.2; d.ctrl[5] = 0.2
        mujoco.mj_forward(m, d)
        self.say("rest IK", f"{q['pos_err'] * 1000:.1f} mm", f"{q['ang_err']:.1f} deg")

    def park(self, plug, R, tip_mean):
        tw, m, d = self.tw, self.m, self.d
        P_ = tw.plugs[plug]
        mujoco.mj_forward(m, d)
        bp, bR = d.xpos[P_["bid"]].copy(), d.xmat[P_["bid"]].reshape(3, 3).copy()
        tl = bR.T @ (np.mean([tw._site_frame(t)[0] for t in P_["tips"]], 0) - bp)
        pos = tip_mean - R @ tl
        tw._set_pose(plug, pos, R)
        self.weld_world(plug, pos, R, True)
        for g in P_["pins"]:
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
        mujoco.mj_forward(m, d)

    def weld_world(self, plug, pos, R, on):
        e = self.tw.plugs[plug]["eq"]
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
        self.m.eq_data[e, 0:3] = pos; self.m.eq_data[e, 3:6] = 0; self.m.eq_data[e, 6:10] = q * [1, -1, -1, -1]
        self.d.eq_active[e] = int(on)

    def radial(self, xy):
        v = np.array([xy[0] - self.base[0], xy[1] - self.base[1], 0.0])
        return v / np.linalg.norm(v)

    def hole(self, n):
        return self.tw._site_frame(self.tw.holes[n][0])

    def sensor_target_R(self):
        a33, a30 = self.hole("bb_a33")[0], self.hole("bb_a30")[0]
        bbx = (a33 - a30); bbx[2] = 0; bbx /= np.linalg.norm(bbx)
        z = np.array([0, 0, 1.0])
        return np.column_stack([-bbx, z, np.cross(-bbx, z)])     # tip0 (VCC) -> a33, pins down, faces +bb y

    # ------------------------------------------------------------ IK on a point / axes of the gripper body
    def ik_solve(self, pts, axes, q0=None, iters=250, seeds=6, rng=np.random.default_rng(1)):
        m, dk, ik = self.m, self.dk, self.ik
        best = None
        q0 = self.d.qpos[ik.qa].copy() if q0 is None else q0
        for s in range(seeds):
            q = q0.copy() if s == 0 else rng.uniform(ik.lo * 0.8, ik.hi * 0.8)
            for _ in range(iters):
                dk.qpos[ik.qa] = q
                mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
                Rg, pg = dk.xmat[self.gid].reshape(3, 3), dk.xpos[self.gid]
                E, J = [], []
                for lp, tgt, w in pts:
                    p = pg + Rg @ lp
                    jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dk, jp, None, p, self.gid)
                    E.append(w * (tgt - p)); J.append(w * jp[:, ik.va])
                jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, dk, None, jr, self.gid)
                for lv, dirn, w in axes:
                    a = Rg @ lv
                    E.append(0.05 * w * np.cross(a, dirn)); J.append(0.05 * w * jr[:, ik.va])
                E = np.concatenate(E); J = np.vstack(J)
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(E)), E)
                q = np.clip(q + np.clip(dq, -0.2, 0.2), ik.lo, ik.hi)
            dk.qpos[ik.qa] = q; mujoco.mj_kinematics(m, dk)
            Rg, pg = dk.xmat[self.gid].reshape(3, 3), dk.xpos[self.gid]
            pe = max(np.linalg.norm(t - (pg + Rg @ lp)) for lp, t, _ in pts)
            ae = max([np.degrees(np.arccos(np.clip((Rg @ lv) @ dn, -1, 1))) for lv, dn, _ in axes] or [0])
            jump = np.abs(q - q0).max()
            score = (pe < 0.0015 and ae < 4, -jump if s else 0.5 - jump, -pe)
            if best is None or score > best[0]:
                best = (score, q.copy(), pe, ae)
        return dict(ok=best[0][0], q=best[1], pos_err=best[2], ang_err=best[3])

    # ------------------------------------------------------------ stepping + recording
    def frame(self):
        tw = self.tw
        st = tw.status()
        self.fi += 1
        self.fast_frames.append(self.fast)
        if self.a.norender:
            return st
        if self.comp is None:
            if self.a.plain:
                self.comp = PlainComp(tw, self.a.w, self.a.h)
            else:
                from compose import Compositor, pick_front_view
                self.comp = Compositor(tw, self.a.w, self.a.h)
            camf = RES / "p4_front_cam.json"
            camf = camf if camf.exists() else ROOT / "assets/twin/front_cam.json"
            cam = json.loads(camf.read_text()) if camf.exists() else None
            if cam is None:
                site = lambda n: self.hole(n)[0]
                eye_p, eye_R = tw._site_frame(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye"))
                pts = np.array([self.base, site("bb_a31"), site("ar_USB"), site("lap_USB"), np.array([*FOAM_XY, 0.02])])
                name, C, Rcv, fovy, mg = pick_front_view(self.comp, pts)
                cam = dict(name=name, C=C.tolist(), Rcv=Rcv.tolist(), fovy=fovy)
                (RES / "p4_front_cam.json").write_text(json.dumps(cam))
            fid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
            self.comp.set_camera(fid, np.array(cam["C"]), np.array(cam["Rcv"]), cam["fovy"])
        if self.a.short:
            return self.short_frame(st)
        f, _, _ = self.comp.render("front")
        w_, _, _ = self.comp.render("wrist")
        W, H = self.a.w, self.a.h
        img = (f[..., ::-1] * 255).astype(np.uint8).copy()
        ins = cv2.resize((w_[..., ::-1] * 255).astype(np.uint8), (W // 3, H // 3))
        y0 = 44  # top right: the bottom right is the laptop USB port (last insert)
        img[y0:y0 + H // 3, W - W // 3 - 8:W - 8] = ins
        cv2.rectangle(img, (W - W // 3 - 9, y0 - 1), (W - 8, y0 + H // 3), (255, 255, 255), 1)
        ok = st["dist_cm"] not in (None, 0.0)
        for txt, x, y, col, sc in ((self.caption, 12, 30, (255, 255, 255), 0.7),
                                   ("Serial: " + st["serial"], 12, 60, (80, 255, 80) if ok else (200, 200, 200), 0.6),
                                   ("MuJoCo sim" if self.a.plain else "sim robot + real desk scan", 12, H - 14, (220, 220, 220), 0.5)):
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
        if self.fast:
            cv2.putText(img, "2x", (W - 52, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, "2x", (W - 52, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(self.fdir / f"{self.fi:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return st

    def top_cam(self):
        """Near-top-down view of the whole task (foam, breadboard, Uno, laptop port), pulled back away from the robot
        base by TOP_TILT so the arm (which reaches in from the base side) doesn't cover the parts."""
        site = lambda n: self.d.site_xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, n)]
        c = np.mean([site("bb_a31"), site("bb_a31"), site("ar_USB"), np.array([*FOAM_XY, site("bb_a31")[2]])], 0)
        away = c - self.base; away[2] = 0; away /= np.linalg.norm(away)
        zw = np.array([0, 0, 1.0])
        C = c + zw * TOP_H + away * TOP_H * np.tan(np.radians(TOP_TILT))
        z = c - C; z /= np.linalg.norm(z)
        x = np.cross(z, -away); x /= np.linalg.norm(x)   # image up = toward the robot base
        return C, np.stack([x, np.cross(z, x), z])

    def close_cam(self):
        """Close low side camera at the target hole (inserts): looks ACROSS the jaw axis (vertical holes) or across
        the plug axis (side sockets), from the front camera's side, so the jaws don't hide the pin entering the hole."""
        hp, hax = self.close
        zw = np.array([0, 0, 1.0])
        if self.close_part == "sensor":  # behind the PCB (header side, no cans): the 4 pins + their jumper columns
            side = self.tw._site_frame(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye"))[1][:, 2]
        elif abs(hax[2]) > 0.5:
            jw = self.d.xmat[self.gid].reshape(3, 3) @ self.jaw
            side = np.cross(jw, zw)
        else:
            side = np.cross(hax, zw)
        side[2] = 0; side /= np.linalg.norm(side)
        C = np.array(json.loads((RES / "p4_front_cam.json").read_text())["C"])
        if self.close_part != "sensor" and side @ (C - hp) < 0:
            side = -side
        if self.close_part == "usbA":    # along the laptop wall the view was black (inside arm/laptop, 12-13): 45 deg out of the port
            out = -hax * [1, 1, 0]; out /= np.linalg.norm(out)
            side = side + out; side /= np.linalg.norm(side)
        dist = (0.08, 0.022) if self.close_part == "sensor" else CLOSE_DIST  # sensor: low, under the jaw tips
        Cc = hp + side * dist[0] + zw * dist[1]
        z = hp + zw * 0.006 - Cc; z /= np.linalg.norm(z)
        x = np.cross(z, zw); x /= np.linalg.norm(x)
        return Cc, np.stack([x, np.cross(z, x), z])

    def short_frame(self, st):
        """9:16 clean frame (no text): camera at the front-cam position, aimed at a smoothed mix of the gripper and
        the sensor, so the action stays in the narrow portrait frame. Overlays are added by scripts/p4c_short.py."""
        cam = json.loads((RES / "p4_front_cam.json").read_text())
        C = np.array(cam["C"])
        eye = self.d.site_xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye")]
        tcp = self.d.xpos[self.gid] + self.d.xmat[self.gid].reshape(3, 3) @ self.tcp
        tgt = 0.45 * tcp + 0.55 * eye - [0, 0, 0.03]  # low aim: above the desk scan is empty (black)
        self.look = tgt if self.look is None else self.look + 0.06 * (tgt - self.look)
        if self.a.only:  # test: render only these frames (sim still runs every frame)
            only = {int(x) for x in self.a.only.split(",")}
            if self.fi > max(only):
                raise SystemExit(f"--only done: {time.time() - self.t0:.0f} s wall")
            if self.fi not in only:
                return st
        z = self.look - C; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        fid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        self.comp.set_camera(fid, C, np.stack([x, np.cross(z, x), z]), self.a.fovy)
        f, fg, _ = self.comp.render("front")
        if os.environ.get("P4C_DBG"):  # sim layer + occlusion mask, to debug compositing defects
            cv2.imwrite(str(self.fdir / f"dbg_fg_{self.fi:05d}.jpg"), (fg[..., ::-1] * 255).astype(np.uint8))
            cv2.imwrite(str(self.fdir / f"dbg_occl_{self.fi:05d}.png"), self.comp.dbg["occl"].astype(np.uint8) * 255)
            np.savez_compressed(self.fdir / f"dbg_{self.fi:05d}.npz", **self.comp.dbg)
        cv2.imwrite(str(self.fdir / f"{self.fi:05d}.jpg"), (f[..., ::-1] * 255).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 93])
        if self.a.top:  # overview from above, tilted from the side opposite the robot base
            Ct, Rt = self.top_cam()
            self.comp.set_camera(fid, Ct, Rt, TOP_FOVY)
            f, _, _ = self.comp.render("front")
            cv2.imwrite(str(self.fdir / f"t{self.fi:05d}.jpg"), (f[..., ::-1] * 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
        if self.close is not None:
            Cc, Rc = self.close_cam()
            self.comp.set_camera(fid, Cc, Rc, CLOSE_FOVY)
            f, _, _ = self.comp.render("front")
            if os.environ.get("P4C_DBG"):
                np.savez_compressed(self.fdir / f"cdbg_{self.fi:05d}.npz", **self.comp.dbg)
            cv2.imwrite(str(self.fdir / f"c{self.fi:05d}.jpg"), (f[..., ::-1] * 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
        self.meta.append(dict(serial=st["serial"], dist=st["dist_cm"], cap=self.caption, fast=self.fast,
                              close=self.close is not None))
        if self.a.maxframes and self.fi >= self.a.maxframes:
            raise SystemExit(f"--maxframes {self.fi}: {time.time() - self.t0:.0f} s wall")
        return st

    def step_frame(self, check=None):
        for k in range(SPF):
            mujoco.mj_step(self.m, self.d)
            if check is not None and self.try_seat(check):
                check = None
        return self.frame()

    def move(self, q, secs, grip=None, check=None):
        q0, g0 = self.d.ctrl[:5].copy(), self.d.ctrl[5]
        n = max(1, int(secs * FPS))
        for i in range(1, n + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * i / n)
            self.d.ctrl[:5] = q0 * (1 - u) + q * u
            if grip is not None:
                self.d.ctrl[5] = g0 * (1 - u) + grip * u
            self.step_frame(check)
            if check is not None and check in self.tw.seated:
                return True
        return check in self.tw.seated if check else True

    def cable_speed(self):
        """Max linear speed (mm/s) of any cable segment, per cable."""
        out, v6 = {}, np.zeros(6)
        for name, *_ in T.CABLES:
            vmax = 0.0
            for b in range(self.m.nbody):
                if (self.m.body(b).name or "").startswith(f"{name}_cB_"):
                    mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                    vmax = max(vmax, float(np.linalg.norm(v6[3:])))
            out[name] = round(vmax * 1000, 2)
        return out

    def hold(self, secs, check=None):
        for _ in range(max(1, int(secs * FPS))):
            self.step_frame(check)

    def go(self, pts, axes, secs, grip=None, check=None, label=""):
        r = self.ik_solve(pts, axes, q0=self.d.ctrl[:5].copy())
        if not r["ok"]:
            self.say(f"IK WARN {label}: {r['pos_err'] * 1000:.1f} mm {r['ang_err']:.1f} deg")
        self.fast = label.split(" ")[0] in FAST_MOVES
        self.move(r["q"], secs, grip, check)
        self.fast = False
        return r

    # ------------------------------------------------------------ grasp rule
    def grasp_point(self, p):
        tw, d = self.tw, self.d
        bid = tw.plugs[p]["bid"]; bp, bR = d.xpos[bid], d.xmat[bid].reshape(3, 3)
        if p == "sensor":
            Ws = T.PARTS["sensor"]["size"][1]; Hs = T.PARTS["sensor"]["size"][2]
            return bp + bR @ np.array([0, Ws / 2 - 0.001, Hs / 2]), bR[:, 2]      # top edge, pinch across the PCB
        if p.startswith("usb"):
            # rear end / cable boot: the SO-101 fixed jaw is ~5 cm wide along the plug and must stay off the laptop wall
            # +3 mm up: the jaw tips reach 7 mm below the gripper frame and must clear the desk
            return bp + bR @ np.array([0, 0, 0.018 if p == "usbA" else 0.009]) + [0, 0, 0.003], bR[:, 0]
        ax = bR[:, 2]; jaw = np.cross([0, 0, 1.0], ax)
        jaw = bR[:, 0] if np.linalg.norm(jaw) < 0.3 else jaw / np.linalg.norm(jaw)   # upright plug: across the housing
        # housing, 8 mm from the pin end: at 3 mm the jaw tips were 1.9 mm over the foam and read as "in" it on camera
        return bp + bR @ np.array([0, 0, 0.008]), jaw

    def jaw_low(self, xy, r=0.03):
        """Lowest world z of the gripper + moving-jaw mesh vertices within r of xy (foam clearance check)."""
        m, d = self.m, self.d
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        low = np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in (self.gid, jb) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mi = m.geom_dataid[g]; a = m.mesh_vertadr[mi]
            v = m.mesh_vert[a:a + m.mesh_vertnum[mi]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            v = v[np.linalg.norm(v[:, :2] - xy, axis=1) < r]
            if len(v):
                low = min(low, v[:, 2].min())
        return low

    def foam_check(self, p):
        """Build fails if a jaw goes into the foam (robot geoms skip the foam in physics, the video would show it)."""
        if not (p == "sensor" or p.endswith("_bb")):
            return True
        mujoco.mj_forward(self.m, self.d)
        fb = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "foam")
        top = self.d.xpos[fb][2] + FOAM_SIZE[2]
        low = self.jaw_low(self.d.xpos[fb][:2], 0.06)
        clr = (low - top) * 1000
        self.say(f"foam clearance {p}: {clr:+.1f} mm")
        if clr < 5.0:  # visible margin from the oblique cameras
            self.say(f"JAW IN FOAM {p}: lowest jaw point {clr:.1f} mm vs foam top")
            return False
        return True

    def grasp(self, p):
        tw, m, d = self.tw, self.m, self.d
        mujoco.mj_forward(m, d)
        Rg, pg = d.xmat[self.gid].reshape(3, 3), d.xpos[self.gid]
        gp, _ = self.grasp_point(p)
        err = np.linalg.norm(pg + Rg @ self.tcp - gp)
        if err > GRASP_TOL:
            self.say(f"GRASP FAIL {p}: gripper frame {err * 1000:.1f} mm from the grasp point")
            return False
        bid = tw.plugs[p]["bid"]; bp, bR = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()
        e = self.eq[p]
        q1 = np.zeros(4); mujoco.mju_mat2Quat(q1, bR.ravel())
        q2 = np.zeros(4); mujoco.mju_mat2Quat(q2, Rg.ravel())
        rel = np.zeros(4); mujoco.mju_mulQuat(rel, q1 * [1, -1, -1, -1], q2)
        m.eq_data[e, 0:3] = Rg.T @ (bp - pg); m.eq_data[e, 3:6] = 0; m.eq_data[e, 6:10] = rel
        d.eq_active[e] = 1
        d.eq_active[tw.plugs[p]["eq"]] = 0                       # out of the foam
        for g in self.part_geoms[p]:
            if g not in tw.plugs[p]["pins"]:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0    # body rides in the hand
        # weld stiffness scales with the body's inertia: a 1 g plug pivots in the hand -> held parts weigh >= 50 g
        self.mass0 = (m.body_mass[bid], m.body_inertia[bid].copy(), m.body_invweight0[bid].copy())
        k = max(1.0, 0.05 / m.body_mass[bid])
        m.body_mass[bid] *= k; m.body_inertia[bid] *= k
        m.body_invweight0[bid] /= k                      # weld softness is scaled by invweight0 (set at compile)
        self.held = p
        self.hold_T = (Rg.T @ (bp - pg), Rg.T @ bR)
        self.say(f"grasp {p} ({err * 1000:.1f} mm)")
        return True

    def release(self):
        p = self.held
        self.d.eq_active[self.eq[p]] = 0
        self.unboost(p)
        self.held = None

    def held_pt(self, local):
        """A point of the held part (part frame) -> gripper body frame."""
        tp, tR = self.hold_T
        return tp + tR @ local

    def unboost(self, p):
        bid = self.tw.plugs[p]["bid"]
        self.m.body_mass[bid], self.m.body_inertia[bid], self.m.body_invweight0[bid] = self.mass0

    def try_seat(self, p):
        tw = self.tw
        holes = tw._match(p)
        if holes is None or tw._plug_force(p) < tw.plugs[p]["force"]:
            return False
        pose = tw._seated_pose(p, holes)
        if pose is None:
            return False
        self.d.eq_active[self.eq[p]] = 0
        self.unboost(p)
        tw._seat(p, holes, *pose)
        self.held = None
        self.say(f"SEATED {p} in {holes}  (force {tw._plug_force(p):.2f} N)")
        return True

    # ------------------------------------------------------------ skills
    def pick(self, p, label):
        self.caption = label
        down = np.array([0, 0, -1.0])
        gp, jaw = self.grasp_point(p)
        ax = [(self.appr, down, 1), (self.jaw, jaw, 0.7)]
        self.go([(self.tcp, gp + [0, 0, 0.06], 1)], ax, 1.2, grip=OPEN, label=f"above {p}")
        gp, jaw = self.grasp_point(p)
        self.go([(self.tcp, gp, 1)], ax, 0.8, label=f"at {p}")
        self.hold(0.2)
        if not self.foam_check(p):  # open jaws
            return False
        self.move(self.d.ctrl[:5].copy(), 0.4, grip=CLOSE.get(p, CLOSE_DUPONT))
        if not (self.foam_check(p) and self.grasp(p)):
            return False
        self.go([(self.tcp, gp + [0, 0, 0.08 if p.startswith("usb") else 0.05], 1)], ax, 0.8, label=f"lift {p}")
        if p == "sensor" or p.endswith("_bb"):
            for g in self.tw.plugs[p]["pins"]:
                self.m.geom_contype[g], self.m.geom_conaffinity[g] = 2, 1
        return True

    def insert(self, p, holes, label, extra_axes=()):
        """Held part: tip0 -> holes[0] along the hole axis; press until the rule seats it."""
        self.caption = label
        tw, d = self.tw, self.d
        P_ = tw.plugs[p]
        bid = P_["bid"]
        bp, bR = d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()
        t0p, t0R = tw._site_frame(P_["tips"][0])
        tip_l = self.held_pt(bR.T @ (t0p - bp))
        pin_l = self.hold_T[1] @ (bR.T @ t0R[:, 2])
        hp, hR = self.hole(holes[0]); hax = hR[:, 2]
        axes = [(pin_l, hax, 1)]
        if len(holes) > 1:
            t3p = tw._site_frame(P_["tips"][-1])[0]
            row_l = self.hold_T[1] @ (bR.T @ (t3p - t0p)); row_l /= np.linalg.norm(row_l)
            hw = self.hole(holes[-1])[0] - hp; hw /= np.linalg.norm(hw)
            axes.append((row_l, hw, 1))
        axes += list(extra_axes)
        far = hp - hax * 0.05
        if abs(hax[2]) < 0.5:                                 # side socket: come in level with it, not over the case
            self.go([(tip_l, far + [0, 0, 0.06], 1)], axes, 1.2, label=f"far-up {p}")   # high: the path swings past the laptop
            self.go([(tip_l, far, 1)], axes, 0.6, label=f"far {p}")
        else:
            self.go([(tip_l, far, 1)], axes, 1.3, label=f"far {p}")
        tgt = hp - hax * 0.006
        self.close = (hp.copy(), hax.copy()); self.close_part = p                 # close camera on from here to the retreat
        self.go([(tip_l, tgt, 1)], axes, 0.8, label=f"above {p}")
        for k in range(2):                                    # visual-servo style correction on the tip
            self.hold(0.15)
            act = tw._site_frame(P_["tips"][0])[0]
            err = hp - hax * 0.006 - act
            self.say(f"  tip err {np.round(err * 1000, 2)} mm")
            tgt = tgt + err
            self.go([(tip_l, tgt, 1)], axes, 0.4, label=f"correct {p}")
        for depth in (0.002, 0.004, 0.006):                   # press past the surface; the rule seats it
            r = self.ik_solve([(tip_l, tgt + hax * (0.006 + depth), 1)], axes, q0=self.d.ctrl[:5].copy())
            if self.move(r["q"], 0.5, check=p):
                break
        ok = p in tw.seated
        if not ok:
            self.say(f"INSERT FAIL {p}: force {tw._plug_force(p):.2f} N, match {tw._match(p)}")
            tp, tR = tw._site_frame(P_["tips"][0]); hp2, hR2 = self.hole(holes[0])
            v = tp - hp2; ax2 = hR2[:, 2]
            self.say(f"   lateral {np.linalg.norm(v - ax2 * (v @ ax2)) * 1000:.2f} mm  axial {-(v @ ax2) * 1000:.2f} mm  "
                     f"angle {np.degrees(np.arccos(np.clip(tR[:, 2] @ ax2, -1, 1))):.1f} deg")
            self.say("   tendons len/limit", [(self.m.tendon(i).name, round(float(d.ten_length[i]), 3), round(float(self.m.tendon_range[i, 1]), 3)) for i in range(self.m.ntendon)])
            self.say("   contacts", sorted({(self.m.geom(d.contact[i].geom1).name or str(d.contact[i].geom1),
                                            self.m.geom(d.contact[i].geom2).name or str(d.contact[i].geom2)) for i in range(d.ncon)}
                                           - {(n, f"{w}_ar_house") for n in ("hd_top1", "hd_top2", "hd_pwr") for w, _ in T.WIRES}))
        self.hold(0.2)
        return ok

    def retreat(self, up=0.05, secs=0.7):
        self.close = None
        mujoco.mj_forward(self.m, self.d)
        Rg, pg = self.d.xmat[self.gid].reshape(3, 3), self.d.xpos[self.gid]
        p = pg + Rg @ self.tcp
        if self.held:                              # failed insert: let go of the part
            self.release()
        self.move(self.d.ctrl[:5].copy(), 0.3, grip=OPEN)
        self.go([(self.tcp, p + [0, 0, up], 1)], [], secs, label="retreat")

    # ------------------------------------------------------------ the build
    def run(self):
        a = self.a
        self.fdir = RES / (a.fdir or ("p4c_frames" if a.short else "p4_frames"))
        if not a.norender:
            self.fdir.mkdir(parents=True, exist_ok=True)
            for f in self.fdir.glob("*.jpg"):
                f.unlink()
        self.setup()
        self.caption = "Task: wire the HC-SR04 to the Arduino"
        self.hold(1.0)
        res = {}
        for w, h in WIRE_HOLES.items():
            pin = dict(T.WIRES)[w]
            ok = self.pick(f"{w}_bb", f"Jumper {pin}: pick from the foam") and self.insert(f"{w}_bb", [h], f"Jumper {pin} -> {h[3:]}")
            res[w] = ok
            self.retreat()
        ok = self.pick("sensor", "Sensor: pull it out of the foam") and self.insert("sensor", SENSOR_HOLES, "Sensor -> a33..a30")
        res["sensor"] = ok
        if ok:  # same breadboard column as its jumper, pin by pin (the real circuit: a-e of one column are one net)
            col = {h[4:]: w for w, h in WIRE_HOLES.items() if f"{w}_bb" in self.tw.seated}
            pairs = [(n, h, col.get(h[4:])) for n, h in zip(T.SENSOR_PINS, self.tw.seated["sensor"])]
            self.say("sensor pins -> holes (column jumper):", pairs)
            want = {"VCC": "w5v", "TRIG": "wtrig", "ECHO": "wecho", "GND": "wgnd"}
            if any(want[n] != w for n, _, w in pairs):
                self.say("SENSOR COLUMN MISMATCH"); res["sensor"] = False
        self.retreat()
        down = (self.appr, np.array([0, 0, -1.0]), 1)
        for p, h, lab in (("usbB", "ar_USB", "USB-B -> Arduino"), ("usbA", "lap_USB", "USB-A -> laptop")):
            ok = self.pick(p, f"{lab}: pick") and self.insert(p, [h], lab, extra_axes=[down])
            res[p] = ok
            self.retreat()
        st = self.tw.status()
        self.say("status after build:", st["serial"], "wired", st["wired"], "powered", st["powered"])
        # wave: hand on the sonar beam 15 -> 5 -> 15 -> 5 cm
        self.caption = "It works: hand distance on the serial port"
        eye_p, eye_R = self.tw._site_frame(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye"))
        dists = []
        for dd in (0.15, 0.05, 0.15, 0.06, 0.20):
            self.go([(self.tcp, eye_p + eye_R[:, 2] * dd, 1)], [], 1.0, label=f"wave {dd}")
            self.hold(0.4)
            dists.append(self.tw.status()["dist_cm"])
        self.say("wave readings (cm) at 15/5/15/6/20:", dists)
        self.fast = True
        self.move(self.rest, 1.2)
        self.fast = False
        self.hold(1.0)
        res["wave_cm"] = dists
        res["cable_still_mm_s"] = self.cable_speed()   # P4f: max cable segment speed at the end (user: USB kept moving)
        self.say("cable max speed at the end (mm/s):", res["cable_still_mm_s"])
        self.say("RESULT", res, f"frames {self.fi} ({self.fi / FPS:.1f} s video), wall {time.time() - self.t0:.0f} s")
        name = "p4_build" + ("_norender" if a.norender else "")
        (RES / f"{name}.txt").write_text("\n".join(self.log) + "\n")
        if a.short:
            (RES / "p4c_meta.json").write_text(json.dumps(self.meta))
            self.say(f"wrote {self.fi} portrait frames to results/p4c_frames + p4c_meta.json; edit: scripts/p4c_short.py")
        elif not a.norender:
            ed = RES / "p4_frames_edit"  # transit at 2x (every 2nd frame), inserts + wave at real time
            ed.mkdir(exist_ok=True)
            for f in ed.glob("*.jpg"):
                f.unlink()
            k, run = 0, 0
            for i, fast in enumerate(self.fast_frames, 1):
                run = run + 1 if fast else 0
                if fast and run % 2 == 0:
                    continue
                k += 1
                cf = self.fdir / f"c{i:05d}.jpg"
                if cf.exists():   # P4f: inserts from the close camera, main view as an inset (user: inserts not visible)
                    big, main = cv2.imread(str(cf)), cv2.imread(str(self.fdir / f"{i:05d}.jpg"))
                    H, W = big.shape[:2]; w, h = W // 3, H // 3
                    big[H - h - 14:H - 14, W - w - 14:W - 14] = cv2.resize(main, (w, h), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(big, (W - w - 16, H - h - 16), (W - 13, H - 13), (255, 255, 255), 2)
                    cv2.imwrite(str(ed / f"{k:05d}.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 93])
                else:
                    (ed / f"{k:05d}.jpg").hardlink_to(self.fdir / f"{i:05d}.jpg")
            for src, out in ((self.fdir, "p4_build_raw.mp4"), (ed, "p4_build.mp4")):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(src / "%05d.jpg"),
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(RES / out)], check=True)
            self.say(f"wrote results/p4_build.mp4 ({k / FPS:.1f} s, transit 2x) + p4_build_raw.mp4 ({self.fi / FPS:.1f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norender", action="store_true")
    ap.add_argument("--plain", action="store_true", help="plain MuJoCo render (no desk scan / splat needed)")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--short", action="store_true", help="9:16 clean frames for the Short (use --w 1080 --h 1920)")
    ap.add_argument("--fovy", type=float, default=32.0)
    ap.add_argument("--only", default="", help="comma list of frame numbers to render (framing/fix tests)")
    ap.add_argument("--fdir", default="", help="frame folder under results/ (tests: keep the real frames)")
    ap.add_argument("--top", action="store_true", help="also render the top overview camera (t*.jpg)")
    ap.add_argument("--maxframes", type=int, default=0, help="stop after N frames (timing/framing test)")
    a = ap.parse_args()
    Builder(a, Builder(a).cable_pass()).run()


if __name__ == "__main__":
    main()
