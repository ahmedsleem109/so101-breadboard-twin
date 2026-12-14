"""P2 checks: arm base placement by IK reach search, scene build, physics/insertion/netlist tests, renders.

    ./run.sh scripts/p2_check.py [--search]     -> assets/twin/{scene.xml,arm_base.json}, results/p2_*.{png,txt}
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import twin as T

RES = T.ROOT / "results"
BASE_JSON = T.OUT / "arm_base.json"
log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)


def task_targets(tw):
    """(name, world point for gripperframe, approach dir or None) for every reach the task needs."""
    d, m = tw.d, tw.m
    sp = lambda n: d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)].copy()
    sx = lambda n: d.site_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)].reshape(3, 3).copy()
    bp = lambda n: d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)].copy()
    down = np.array([0, 0, -1.0]); up = np.array([0, 0, 1.0])
    yaw = T.PARTS["breadboard"]["yaw"]; ly = np.array([-np.sin(yaw), np.cos(yaw), 0])
    sens_holes = (sp("bb_a30") + sp("bb_a33")) / 2
    t = [("sensor pick", bp("sensor") + 0.03 * up, down),
         ("sensor insert", sens_holes + 0.032 * up, down),
         ("wire 1 pick", bp("w5v_bb") + 0.012 * up, down),
         ("wire 4 pick", bp("wecho_bb") + 0.012 * up, down),
         ("wire insert c30", sp("bb_c30") + 0.016 * up, down),
         ("wire insert c33", sp("bb_c33") + 0.016 * up, down),
         ("USB-B pick", bp("usbB") + 0.015 * up, down),
         ("USB-A pick", bp("usbA") + 0.012 * up, down)]
    for n, back in (("ar_USB", 0.021), ("lap_USB", 0.024)):   # top-down grasp of the plug body, wrist roll turns it, push sideways (5-DOF arm)
        a = sx(n)[:, 2]
        t.append((f"{n} plug in", sp(n) - a * back, down))
    t.append(("wave 10 cm", sens_holes + 0.10 * ly + 0.03 * up, None))
    return t


def search_base(targets):
    arm = mujoco.MjModel.from_xml_path(str(T.SO101 / "so101_new_calib.xml"))
    ik = T.ArmIK(arm)
    dm = np.load(T.ROOT / "out/splat/twin/top.npz")
    deskm, x0, y1, mpp = dm["deskm"] > 0, float(dm["x0"]), float(dm["y1"]), float(dm["mpp"])
    import cv2
    lap = np.array(T.LAPTOP, np.float32); keyb = np.array([(-0.60, -0.267), (-0.267, -0.253), (-0.120, -0.547), (-0.16, -0.65), (-0.60, -0.65)], np.float32)
    parts = [(np.array(p["pos"][:2]), p["yaw"], np.array(p["size"][:2]) / 2) for p in T.PARTS.values()]
    loose = [np.array(tt[1][:2]) for tt in targets if "pick" in tt[0]]
    tp = np.array([tt[1] for tt in targets])
    R = 0.05                                                      # base half-width + clearance (parts, laptop)
    def ok_xy(x, y):
        circ = [(x + 0.02 * np.cos(a), y + 0.02 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)] + [(x, y)]  # centre 2 cm inside the desk (clamped at the edge, may overhang)
        for cx, cy in circ:
            r, c = int((y1 - cy) / mpp), int((cx - x0) / mpp)
            if not (0 <= r < deskm.shape[0] and 0 <= c < deskm.shape[1] and deskm[r, c]):
                return False
            if cv2.pointPolygonTest(lap, (float(cx), float(cy)), True) > -0.02 or cv2.pointPolygonTest(keyb, (float(cx), float(cy)), False) >= 0:
                return False
        for c, yw, h in parts:
            v = np.array([x, y]) - c; Rm = np.array([[np.cos(yw), np.sin(yw)], [-np.sin(yw), np.cos(yw)]])
            if np.all(np.abs(Rm @ v) < h + R):
                return False
        return all(np.linalg.norm(np.array([x, y]) - l) > 0.04 for l in loose)
    # forward azimuth of the arm at pan = 0
    r0 = ik.solve(np.array([0.22, 0, 0.05]), None)
    pan_ax = r0["q"][0]
    ik.d.qpos[ik.qa] = 0; ik.d.qpos[ik.qa[1:3]] = r0["q"][1:3]; mujoco.mj_kinematics(arm, ik.d)
    s = ik.d.site_xpos[ik.site]; fwd0 = np.arctan2(s[1], s[0])
    log(f"arm: pan for +x target {np.degrees(pan_ax):.0f} deg, forward azimuth at pan 0 = {np.degrees(fwd0):.0f} deg")
    cands = []
    for x in np.arange(-0.35, 0.45, 0.02):
        for y in np.arange(-0.35, 0.30, 0.02):
            dist = np.linalg.norm(tp[:, :2] - [x, y], axis=1)
            if dist.max() > 0.34 or dist.min() < 0.07 or not ok_xy(x, y):
                continue
            cands.append((dist.max(), x, y))
    cands.sort()
    log(f"base candidates on the desk: {len(cands)}")
    order = np.argsort(-np.linalg.norm(tp[:, :2] - tp[:, :2].mean(0), axis=1))
    best = None; t0 = time.time()
    for _, x, y in cands[:200]:
        z = T.desk_z(x, y)
        c = tp[:, :2].mean(0)
        yaw = np.arctan2(c[1] - y, c[0] - x) - fwd0
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        res = []; ok = True
        for i in order:
            name, p, a = targets[i]
            loc = Rz.T @ (p - [x, y, z]); al = None if a is None else Rz.T @ a
            r = ik.solve(loc, al, iters=150, seeds=3)
            res.append((name, r)); ok &= bool(r["ok"])
            if not ok:
                break
        if ok:
            score = min(r["margin"] for _, r in res)
            if best is None or score > best[0]:
                best = (score, x, y, yaw, res)
    log(f"search {time.time() - t0:.0f} s")
    if best is None:
        raise SystemExit("no base position reaches every target")
    _, x, y, yaw, res = best
    log(f"chosen base ({x:.3f}, {y:.3f}) yaw {np.degrees(yaw):.0f} deg, min joint-limit margin {np.degrees(best[0]):.1f} deg")
    BASE_JSON.write_text(json.dumps(dict(xy=[x, y], yaw=yaw)))
    return (x, y), yaw


def main():
    RES.mkdir(exist_ok=True)
    if "--search" in sys.argv or not BASE_JSON.exists():
        T.build(base_xy=(0.30, 0.20))                              # provisional, only for target positions
        tw = T.Twin()
        search_base(task_targets(tw))
    b = json.loads(BASE_JSON.read_text())
    xml = T.build(tuple(b["xy"]), b["yaw"])
    tw = T.Twin(xml)
    m, d = tw.m, tw.d
    log(f"model: nbody {m.nbody} ngeom {m.ngeom} nsite {m.nsite} neq {m.neq} ntendon {m.ntendon}")

    # A. heightfield orientation: ray down vs the scan surface
    errs = []
    for x, y in ((-0.3, -0.05), (0.25, 0.0), (-0.1, 0.05), (0.3, -0.25)):
        g = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 0.3]), np.array([0, 0, -1.0]), None, 1, -1, g)
        errs.append(abs((0.3 - dist) - T.desk_z(x, y)) * 1000)
    log(f"A hfield vs scan surface: err mm {np.round(errs, 2)}  ({'OK' if max(errs) < 3 else 'FAIL'})")

    # B. reach of every task target from the chosen base (full scene model)
    ik = T.ArmIK(m)
    reach = {}
    for name, p, a in task_targets(tw):
        r = ik.solve(p, a); reach[name] = r
        log(f"B reach {name:16s} ok={r['ok']!s:5s} pos {r['pos_err'] * 1000:5.1f} mm  axis {r['ang_err']:4.1f} deg  margin {np.degrees(r['margin']):5.1f} deg")

    # C. settle 1 s holding the rest pose: nothing explodes, loose parts lie still
    tw.reset()
    p0 = {k: d.xpos[v["bid"]].copy() for k, v in tw.plugs.items()}
    for _ in range(1000):
        mujoco.mj_step(m, d)
    mv = {k: np.linalg.norm(d.xpos[v["bid"]] - p0[k]) * 1000 for k, v in tw.plugs.items() if k not in tw.seated}
    log(f"C settle 1 s: max loose-part drift {max(mv.values()):.1f} mm ({max(mv, key=mv.get)}), "
        f"seated drift {max(np.linalg.norm(d.xpos[tw.plugs[k]['bid']] - p0[k]) * 1000 for k in tw.seated):.2f} mm, "
        f"warnings {[int(w.number) for w in d.warning if w.number]}")

    # D. insertion rule: plug pressed onto g30 with 0.5 mm offset (expect seat), onto g40 with 2 mm (expect none)
    tw.reset()
    for plug, hole, off, want in (("w5v_bb", "bb_c30", 0.0005, True), ("wgnd_bb", "bb_g40", 0.002, False)):
        hp, hR = tw._site_frame(tw.holes[hole][0])
        tl = 0.013
        tw._set_pose(plug, hp + np.array([off, 0, tl + 0.0005]), np.eye(3))
        mujoco.mj_forward(m, d)
        bid = tw.plugs[plug]["bid"]
        for _ in range(300):
            d.xfrc_applied[bid, 2] = -2.0
            mujoco.mj_step(m, d); tw.check_insertions()
        d.xfrc_applied[bid] = 0
        got = tw.seated.get(plug)
        log(f"D press {plug} at {hole} offset {off * 1000:.1f} mm, 2 N -> seated {got}  ({'OK' if bool(got) == want else 'FAIL'})")
    for _ in range(500):
        mujoco.mj_step(m, d)
    pz = d.xpos[tw.plugs["w5v_bb"]["bid"]][2]
    log(f"D seated plug holds after 0.5 s: housing bottom {((pz - 0.007) - tw._site_frame(tw.holes['bb_c30'][0])[0][2]) * 1000:.2f} mm above the board")

    # E. netlist + sketch: right wiring, swapped Trig/Echo, no USB
    def wire(swap=False, usb=True):
        tw.reset()
        tw.force_seat("sensor", ["bb_a33", "bb_a32", "bb_a31", "bb_a30"])     # VCC..GND, row A (far side), faces away from the Uno
        holes = {"w5v": "bb_c33", "wtrig": "bb_c32", "wecho": "bb_c31", "wgnd": "bb_c30"}
        if swap:
            holes["wtrig"], holes["wecho"] = holes["wecho"], holes["wtrig"]
        for w, h in holes.items():
            tw.force_seat(f"{w}_bb", [h])
        if usb:
            tw.force_seat("usbB", ["ar_USB"]); tw.force_seat("usbA", ["lap_USB"])

    wire()
    eye = tw._site_frame(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sensor_eye"))
    hand = eye[0] + eye[1][:, 2] * 0.10
    r = ik.solve(hand, None)
    d.qpos[ik.qa] = r["q"]; d.ctrl[:5] = r["q"]
    mujoco.mj_forward(m, d)
    log(f"E sensor eye faces {np.round(eye[1][:, 2], 2)}; hand IK at 10 cm ok={r['ok']}")
    for _ in range(200):
        st = tw.step()
    d.qpos[ik.qa] = r["q"]; mujoco.mj_forward(m, d); st = tw.status()
    log(f"E right wiring: {st['serial']}  powered={st['powered']} wired={st['wired']}")
    state_q = d.qpos.copy()
    img_state = (d.qpos.copy(), d.ctrl.copy())
    wire(swap=True); st2 = tw.status(); log(f"E Trig/Echo swapped: {st2['serial']}")
    wire(usb=False); st3 = tw.status(); log(f"E no USB: {st3['serial']}")

    # F. renders of the wired state
    wire(); d.qpos[:] = img_state[0]; d.ctrl[:] = img_state[1]; mujoco.mj_forward(m, d); tw.status()
    rd = mujoco.Renderer(m, 720, 1280)
    opt = mujoco.MjvOption(); opt.sitegroup[4] = 0; opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    imgs = []
    def shot(cam):
        rd.update_scene(d, camera=cam, scene_option=opt); imgs.append(rd.render())
    shot("front"); shot("wrist")
    cam = mujoco.MjvCamera(); cam.lookat[:] = tw._site_frame(tw.holes["bb_a31"][0])[0]; cam.distance = 0.30; cam.azimuth = 200; cam.elevation = -35
    shot(cam)
    cam.lookat[:] = (tw._site_frame(tw.holes["ar_USB"][0])[0] + tw._site_frame(tw.holes["lap_USB"][0])[0]) / 2; cam.distance = 0.35; cam.azimuth = 120; cam.elevation = -40
    shot(cam)
    import cv2
    sheet = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:4])])
    cv2.putText(sheet, st["serial"], (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    cv2.imwrite(str(RES / "p2_scene.jpg"), cv2.cvtColor(cv2.resize(sheet, (1600, 900)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    log("F renders -> results/p2_scene.jpg; cameras:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)])
    (RES / "p2_check.txt").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
