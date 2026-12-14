"""One final-state frame: all plugs force-seated (no robot moves), cables settle 2 s, render front + top."""
import sys, argparse, numpy as np, mujoco, cv2
sys.path.insert(0, "scripts")
import p4_build as B, twin as T
a = argparse.Namespace(norender=False, w=1920, h=1080, short=False, fovy=32.0, only="", fdir="p4f_test2", top=False, maxframes=0)
b = B.Builder(a, B.Builder(a).cable_pass()); tw = b.tw
b.fdir = B.RES / "p4f_test2"; b.fdir.mkdir(exist_ok=True)
b.setup()
for p, h in [("w5v_bb", ["bb_c33"]), ("wtrig_bb", ["bb_c32"]), ("wecho_bb", ["bb_c31"]), ("wgnd_bb", ["bb_c30"]),
             ("sensor", ["bb_a33", "bb_a32", "bb_a31", "bb_a30"]), ("usbB", ["ar_USB"]), ("usbA", ["lap_USB"])]:
    if p != "usbB" and p != "usbA":
        b.d.eq_active[tw.plugs[p]["eq"]] = 0
    tw.force_seat(p, h)
mujoco.mj_forward(b.m, b.d)
for pl, h in (("usbB", "ar_USB"),):
    tp, tR = tw._site_frame(tw.plugs[pl]["tips"][0]); hp, hR = tw._site_frame(tw.holes[h][0])
    print("BEFORE settle", pl, np.round((tp - hp) * 1000, 1), round(float(np.degrees(np.arccos(np.clip(tR[:, 2] @ hR[:, 2], -1, 1)))), 1))
tw.settle(3.0)
for name, par, oth, *_ in T.CABLES:
    for pl, bn in ((oth, f"{name}_cB_last"),):
        b1 = mujoco.mj_name2id(b.m, mujoco.mjtObj.mjOBJ_BODY, bn); b0 = b1 - 1
        seg = b.d.xmat[b1].reshape(3, 3)[:, 0]
        e = mujoco.mj_name2id(b.m, mujoco.mjtObj.mjOBJ_EQUALITY, f"cable_{name}")
        viol = [abs(b.d.efc_pos[i]) for i in range(b.d.ne) if b.d.efc_id[i] == e]
        print(name, "weld viol max", round(max(viol), 4) if viol else None)
        ax = tw._site_frame(mujoco.mj_name2id(b.m, mujoco.mjtObj.mjOBJ_SITE, f"{pl}_end"))[1][:, 2]
        print(name, pl, "exit angle deg", round(float(np.degrees(np.arccos(abs(seg @ ax)))), 1))
for pl, h in (("usbB", "ar_USB"), ("usbA", "lap_USB")):
    tp, tR = tw._site_frame(tw.plugs[pl]["tips"][0]); hp, hR = tw._site_frame(tw.holes[h][0])
    print(pl, "tip-hole mm", np.round((tp - hp) * 1000, 1), "axis angle deg",
          round(float(np.degrees(np.arccos(np.clip(tR[:, 2] @ hR[:, 2], -1, 1)))), 1), "seat eq active",
          int(b.d.eq_active[tw.plugs[pl]["eq"]]))
print("seated", sorted(tw.seated), "speed mm/s", b.cable_speed())
b.caption = "P4f test: all plugs seated (teleported), cables settled 3 s"
b.frame()
Ct, Rt = b.top_cam(); fid = mujoco.mj_name2id(b.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
b.comp.set_camera(fid, Ct, Rt, B.TOP_FOVY); f, _, _ = b.comp.render("front")
cv2.imwrite(str(b.fdir / "top_final.jpg"), (f[..., ::-1] * 255).astype(np.uint8))
