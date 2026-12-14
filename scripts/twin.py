"""P2 MuJoCo twin of the scanned desk: SO-101 + Arduino Uno + breadboard + HC-SR04 + jumpers + USB.

Frame = desk frame of the scan (plane.npz c0/R), metres, z up.  build() writes assets/twin/scene.xml;
Twin wraps MjModel/MjData with the insertion rule, the netlist check and the sensor readout.

Sim simplifications (label them on screen / in the course):
- Desk collision = heightfield of the fitted desk surface (scan), 4 mm cells.
- Holes are not geometry: a pin is "inserted" when its tip is within TOL_LAT of a hole, its axis within
  TOL_ANG, and the plug presses on the board with > F_SEAT -> snapped to the seated pose + weld.
- Hole layouts from standard drawings (830-hole breadboard, Uno R3); which side of the photo texture is
  row a / the digital header is NOT yet checked against the photos.
- Cables are MuJoCo cable composites (elasticity plugin: bend + twist stiffness, capsules that rest on the desk and
  parts). Each starts inside one plug body and is welded to the other plug's housing (leaves both housings straight).
  Sim simplification: cables do not collide with the robot or with each other.
- HC-SR04 = one MuJoCo rangefinder ray (real sensor: ~15 deg cone).
- Laptop = CAD box from the scan footprint; USB port position is a PLACEHOLDER until measured in the scan.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/twin"
SO101 = ROOT / "third_party/SO-ARM100/Simulation/SO101"
PARTS = json.loads((ROOT / "assets/parts/twin_parts.json").read_text())["parts"]
P = 0.00254                     # 0.1 inch pitch
TOL_LAT, TOL_ANG, F_SEAT, F_SEAT_USB = 0.001, np.radians(10), 1.5, 3.0
JUMPER_LEN, USB_LEN = 0.20, 0.25   # USB: scan cable 0.52 m; 0.25 m A-B cable (real size) so its start U clears the robot base
LAPTOP = [(-0.267, -0.220), (0.047, -0.047), (0.200, -0.333), (-0.120, -0.547)]  # clean3d.py, front edge first
KEYB = [(-0.60, -0.267), (-0.267, -0.253), (-0.120, -0.547), (-0.16, -0.65), (-0.60, -0.65)]  # white keyboard
LAPTOP_PORT = (-0.0721, -0.1312, 0.0099)  # USB-A port, triangulated in 4 scan photos (port_views.py, resid <6 px)
# laptop orientation (scan): edge c1-c2 = front (palm rest, faces the breadboard), c0-c1 = RIGHT side (faces the Uno, port)
ROWS = "abcdefghij"
SENSOR_PINS = ["VCC", "TRIG", "ECHO", "GND"]
WIRE_RGBA = {"w5v": (0.45, 0.2, 0.75, 1), "wgnd": (0.92, 0.92, 0.9, 1), "wtrig": (0.55, 0.52, 0.5, 1), "wecho": (0.15, 0.2, 0.8, 1)}
USB_RGBA = (0.24, 0.26, 0.8, 1)    # blue braided USB cable
WIRES = [("w5v", "5V"), ("wgnd", "GND2"), ("wtrig", "D9"), ("wecho", "D10")]  # Arduino ends pre-plugged (stage A)


def yaw_quat(y):
    return np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)])


def fmt(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


# ---------------------------------------------------------------- hole layouts (part-local metres)
def breadboard_holes():
    """830 holes: 63 columns x rows a-j (+ 4 rails x 25). Returns {name: (x, y, net)}; top at z = h."""
    lay = json.loads((ROOT / "assets/parts/layout.json").read_text())["breadboard"]   # fitted to the photo (fix_layouts.py)
    h = {}
    for c, x in enumerate(lay["col_x"], 1):
        for i, r in enumerate(ROWS):
            h[f"{r}{c}"] = (x, lay["rows_y"][i], f"T{c}{'ae' if i < 5 else 'fj'}")
    for rail, yy in lay["rails"].items():           # "T-" = top (row A side) outer rail, minus (blue line), ...
        for j, x in enumerate(lay["rail_x"]):
            h[f"{rail}{j + 1}"] = (x, yy, f"RAIL{rail}")
    return h


def uno_pins():
    """Uno R3 header holes from the board drawing (mils from the lower-left corner) -> local metres."""
    mil = 0.0254e-3
    top = {f"D{i}": 2600 - 100 * i for i in range(8)}
    top.update({f"D{8 + i}": 1740 - 100 * i for i in range(6)})
    top.update({"GND1": 1140, "AREF": 1040, "SDA": 940, "SCL": 840})
    bot = {"NC": 1200, "IOREF": 1300, "RESET": 1400, "3V3": 1500, "5V": 1600, "GND2": 1700, "GND3": 1800, "VIN": 1900}
    bot.update({f"A{i}": 2100 + 100 * i for i in range(6)})   # checked against the photo's pad labels
    out = {}
    for d, y in ((top, 2000), (bot, 100)):
        for k, x in d.items():
            out[k] = (x * mil - 0.03429, y * mil - 0.02667, "GND" if k.startswith("GND") else k)
    return out


HEADER_H = 0.0085  # female header height above the PCB


# ---------------------------------------------------------------- desk heightfield
_DESK = None


def desk_map():
    """Desk height map (metres, desk frame). Uses your own scan (out/splat/twin/top.npz from the optional
    pipeline) if present, else the shipped assets/twin/desk_height.npz (desk area only)."""
    global _DESK
    if _DESK is None:
        own = ROOT / "out/splat/twin/top.npz"
        d = np.load(own if own.exists() else ROOT / "assets/twin/desk_height.npz")
        _DESK = {k: d[k] for k in ("surf", "deskm", "x0", "y1", "mpp")}
        _DESK["surf"] = _DESK["surf"].astype(np.float32)
    return _DESK


def write_desk_hfield(path, cell=0.004):
    d = desk_map()
    surf, deskm, x0, y1, mpp = d["surf"], d["deskm"].copy(), float(d["x0"]), float(d["y1"]), float(d["mpp"])
    import cv2                                       # laptop + keyboard stand ON the desk: keep the surface there,
    surf = np.nan_to_num(surf).copy()                 # at the height of the desk seen around them (the fit is
    for poly in (LAPTOP, KEYB):                       # extrapolated underneath: +7.5 mm under the laptop)
        pm = np.zeros_like(deskm)
        cv2.fillPoly(pm, [np.array([((x - x0) / mpp, (y1 - y) / mpp) for x, y in poly], np.int32)], 1)
        band = (cv2.dilate(pm, np.ones((61, 61), np.uint8)) > 0) & (pm == 0) & (deskm > 0)
        surf[pm > 0] = np.median(surf[band]); deskm[pm > 0] = 1
    deskm = deskm > 0
    k = int(round(cell / mpp))
    H, W = (surf.shape[0] // k) * k, (surf.shape[1] // k) * k
    s = np.nan_to_num(surf[:H, :W]).reshape(H // k, k, W // k, k).mean((1, 3))
    m = deskm[:H, :W].reshape(H // k, k, W // k, k).mean((1, 3)) > 0.5
    zmin = s[m].min() - 0.03
    s = np.where(m, s, zmin)
    s = s[::-1]                                     # MuJoCo row 0 = -y (checked by ray test in p2_check)
    nr, nc = s.shape
    path.write_bytes(np.array([nr, nc], np.int32).tobytes() + ((s - zmin) / (s.max() - zmin)).astype(np.float32).tobytes())
    rx, ry = nc * cell / 2, nr * cell / 2
    centre = (x0 + rx, y1 - ry)
    return dict(size=(rx, ry, s.max() - zmin, 0.02), pos=(centre[0], centre[1], zmin))


def desk_z(x, y):
    d = desk_map()
    r, c = int((float(d["y1"]) - y) / float(d["mpp"])), int((x - float(d["x0"])) / float(d["mpp"]))
    return float(np.nan_to_num(d["surf"][r, c]))


# ---------------------------------------------------------------- plug bodies
def dupont_xml(name, pos, quat, rgba, inner=""):
    return f"""
    <body name="{name}" pos="{fmt(pos)}" quat="{fmt(quat)}">
      <freejoint name="{name}"/>
      <geom name="{name}_house" type="box" size="0.00127 0.00127 0.007" mass="0.001" rgba="0.04 0.04 0.045 1" friction="1 0.01 0.001"/>
      <geom type="box" size="0.00095 0.00095 0.0008" pos="0 0 0.0076" rgba="0.06 0.06 0.065 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.0006 0.0006" pos="0 0 0.0089" rgba="{fmt(rgba)}" contype="0" conaffinity="0" mass="0"/>
      <geom name="{name}_pin0" type="box" size="0.00032 0.00032 0.003" pos="0 0 -0.010" mass="0.0002" rgba="0.82 0.82 0.84 1"/>
      <site name="{name}_tip0" pos="0 0 -0.013" quat="0 1 0 0" size="0.0004"/>
      <site name="{name}_end" pos="0 0 0.007" size="0.0004"/>{inner}
    </body>"""


def usb_xml(name, kind, pos, quat, inner=""):
    if kind == "B":   # overmold 16x13x22, metal insert 12x10.6x9
        house, ins, depth = (0.008, 0.0065, 0.011), (0.006, 0.0053, 0.0045), 0.009
    else:             # USB-A: overmold 16x8x22, shell 12x4.5x12
        house, ins, depth = (0.008, 0.004, 0.011), (0.006, 0.00225, 0.006), 0.012
    zi = -house[2] - ins[2]
    relief = "".join(f'<geom type="cylinder" size="{r:.5f} 0.0011" pos="0 0 {house[2] + 0.0011 + 0.0023 * i:.5f}" '
                     f'rgba="0.07 0.07 0.08 1" contype="0" conaffinity="0" mass="0"/>'
                     for i, r in enumerate((0.0042, 0.0036, 0.0042, 0.0033, 0.0038, 0.0029)))
    holes = "" if kind == "B" else "".join(
        f'<geom type="box" size="0.0008 0.0001 0.0008" pos="{x:.5f} {s * (ins[1] + 0.00002):.5f} {zi - 0.002:.5f}" '
        f'rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0" mass="0"/>' for x in (-0.0025, 0.0025) for s in (-1, 1))
    return f"""
    <body name="{name}" pos="{fmt(pos)}" quat="{fmt(quat)}">
      <freejoint name="{name}"/>
      <geom name="{name}_house" type="box" size="{fmt(house)}" mass="0.008" rgba="0.07 0.07 0.08 1" friction="1 0.01 0.001"/>
      <geom type="box" size="{ins[0] + 0.0004:.5f} {ins[1] + 0.0004:.5f} 0.0025" pos="0 0 {-house[2] + 0.0025:.5f}" rgba="0.8 0.8 0.83 1" contype="0" conaffinity="0" mass="0"/>
      {relief}
      <geom name="{name}_pin0" type="box" size="{fmt(ins)}" pos="0 0 {zi:.5f}" mass="0.002" rgba="0.8 0.8 0.83 1"/>
      {holes}
      <site name="{name}_tip0" pos="0 0 {zi - ins[2]:.5f}" quat="0 1 0 0" size="0.0005"/>
      <site name="{name}_end" pos="0 0 {house[2]:.5f}" size="0.0005"/>{inner}
    </body>""", depth


# ---------------------------------------------------------------- cables (MuJoCo cable composite)
# name, plug the cable starts in, plug it is welded to, length, radius (26 AWG jumper ~1.2 mm, USB ~4.5 mm), colour
CABLES = ([(w, f"{w}_ar", f"{w}_bb", JUMPER_LEN, 0.00075, WIRE_RGBA[w]) for w, _ in WIRES]   # dupont wire ~1.5 mm OD
          + [("usb", "usbB", "usbA", USB_LEN, 0.0022, USB_RGBA)])
CABLE_PLUGS = [c[1] for c in CABLES] + [c[2] for c in CABLES]
END_Z = {"dupont": 0.007, "usb": 0.011}            # _end site (top of the housing) in the plug frame
import os
# bend modulus (Pa; twist = E/2) + joint armature. Jumper: scratch test 12-13 stable at 1 ms; USB: thick+light segments
CABLE_END, CABLE_SOLREF = os.environ.get("CABLE_END", "weld"), os.environ.get("CABLE_SOLREF", "0.004 1")  # P4f: 0.02 let the end bend 5-14 deg out of the plug; 0.002 unstable
# + joint damping: below 1e-4 (jumper) / 1e-3 (USB) a hanging end whips up and the sim goes unstable (12-13 tests).
# The plugin's stress-free shape is the START shape (Cables.arc: smooth, no kinks).
# P4f 12-13: USB damping 1e-3 -> 1e-2 (user: the USB cable still moved after both ends were plugged).
CABLE_PHYS = {"jumper": (2e8, 1e-7, 1e-4), "usb": (4e6, 1e-6, 1e-2)}   # P4f: 2e7 twisted the seated plugs 46 deg out (straight memory)


def cable_xml(prefix, pts, r, rgba, E, arm, damp):
    """pts: vertices in the parent plug frame (first = its _end site). First body has no joint: rigid on the plug."""
    v = " ".join(" ".join(f"{x:.6f}" for x in p) for p in pts)
    return f"""
      <composite type="cable" prefix="{prefix}" vertex="{v}" initial="none">
        <plugin plugin="mujoco.elasticity.cable"><config key="twist" value="{E / 2:g}"/><config key="bend" value="{E:g}"/><config key="vmax" value="0"/></plugin>
        <joint kind="main" damping="{damp:g}" armature="{arm:g}"/>
        <geom type="capsule" size="{r}" rgba="{fmt(rgba)}" condim="1" density="3000" contype="8" conaffinity="7" friction="0.6 0.01 0.001"/>
      </composite>"""


def laptop_geom():
    c = np.array(LAPTOP)
    w = np.linalg.norm(c[1] - c[0]); dep = np.linalg.norm(c[3] - c[0])
    ux = (c[1] - c[0]) / w; uy = (c[3] - c[0]) / dep
    ctr = c.mean(0); yaw = np.arctan2(ux[1], ux[0])
    port = np.array(LAPTOP_PORT); n_in = uy                       # into the laptop through its right side (c0-c1)
    # move the box side onto the measured port, in the BOX's own axes (P2 shifted along the polygon edge, which is
    # 5 deg off the box axis and left the face 26 mm outside the port: the USB-A shell hit the case 26 mm early)
    by = np.array([-ux[1], ux[0]]); by *= -np.sign(by @ n_in)       # box axis pointing out through the port side
    face = (port[:2] - ctr) @ by; far = -dep / 2
    ctr = ctr + by * (face + far) / 2; dep = face - far
    z = desk_z(*port[:2])                                           # real desk beside the port (-1 mm)
    return dict(ctr=ctr, yaw=yaw, half=(w / 2, dep / 2, 0.010), z=z, port=port, port_axis=np.append(n_in, 0.0))


# ---------------------------------------------------------------- wrist camera
WRIST_FOVY = 75   # deg, typical 32x32 UVC module lens (approx., not measured)
WRIST_FWD = 0.015  # m along the view axis from the camera body origin (clears the lens mesh)


def wrist_camera_xml():
    """The SO-101 camera MJCF has only the camera mesh. Put a MuJoCo camera at the module, looking past the
    fingertips (3 cm beyond gripperframe), fingertips toward the image bottom."""
    m = mujoco.MjModel.from_xml_path(str(SO101 / "so101_new_calib_camera.xml")); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_camera")
    pc, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    ik = ArmIK(m); s = ik.site
    appr = d.site_xmat[s].reshape(3, 3) @ ik.ax_local
    f = d.site_xpos[s] + 0.03 * appr
    zc = -(f - pc) / np.linalg.norm(f - pc)                       # camera looks along -z
    yc = appr - zc * (appr @ zc); yc /= np.linalg.norm(yc)        # fingertips at the bottom of the image
    xc = np.cross(yc, zc)
    xl, yl, pl = Rb.T @ xc, Rb.T @ yc, Rb.T @ (-zc * WRIST_FWD)  # sit just in front of the lens mesh
    return f'<camera name="wrist" pos="{fmt(pl)}" xyaxes="{fmt(xl)} {fmt(yl)}" fovy="{WRIST_FOVY}"/>'


# ---------------------------------------------------------------- scene
def build(base_xy=(0.0, 0.2), base_yaw=0.0, wrist_cam=True, poses=None, cables=None):
    """poses: plug -> (pos, quat) start pose. cables: name -> world vertices (Twin.cable_arcs, from a first build with
    the plugs at these poses). Without cables the model has no wires (pass 1)."""
    poses = poses or {}
    inner, cab_eq, cab_ex, bent = {}, [], [], {}
    for name, parent, other, L, r, rgba in (CABLES if cables else []):
        pos, quat = (np.asarray(x, float) for x in poses[parent])
        R = np.zeros(9); mujoco.mju_quat2Mat(R, quat)
        loc = (np.asarray(cables[name]) - pos) @ R.reshape(3, 3)          # world -> parent frame
        if True:   # P4f user 12-13: jumpers + USB are STRAIGHT when free (real dupont wire): build straight (= the
            # stress-free shape), Twin.reset() bends it into the start arc (stored stress, springs back like a real one)
            sl = np.linalg.norm(np.diff(loc, axis=0), axis=1)
            u = (loc[1] - loc[0]) / sl[0]
            bent[name] = np.asarray(cables[name]).tolist()
            loc = loc[0] + u * np.concatenate([[0], np.cumsum(sl)])[:, None]
        inner[parent] = cable_xml(f"{name}_c", loc, r, rgba, *CABLE_PHYS["usb" if name == "usb" else "jumper"])
        ez = END_Z["usb" if other.startswith("usb") else "dupont"]
        if CABLE_END == "connect":
            cab_eq.append(f'<connect name="cable_{name}" site1="{name}_cS_last" site2="{other}_end" solref="{CABLE_SOLREF}"/>')
        else:
            cab_eq.append(f'<weld name="cable_{name}" body1="{name}_cB_last" body2="{other}" anchor="0 0 {ez}" solref="{CABLE_SOLREF}"/>')
        cab_ex.append(f'<exclude body1="{name}_cB_last" body2="{other}"/>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cable_bent.json").write_text(json.dumps(bent))
    (OUT / "assets").mkdir(exist_ok=True)
    import shutil
    for f in (SO101 / "assets").iterdir():
        if not (OUT / "assets" / f.name).exists():
            shutil.copy(f, OUT / "assets" / f.name)
    arm = (SO101 / ("so101_new_calib_camera.xml" if wrist_cam else "so101_new_calib.xml")).read_text()
    bz = desk_z(*base_xy)
    arm = arm.replace('<body name="base" pos="0 0 0" quat="1 0 0 0"',
                      f'<body name="base" pos="{base_xy[0]:.5f} {base_xy[1]:.5f} {bz:.5f}" quat="{fmt(yaw_quat(base_yaw))}"')
    assert f'pos="{base_xy[0]:.5f}' in arm, "arm base line not found"
    i = arm.index('<body name="base" '); j = arm.index(">", i) + 1   # cables-only box = the lattice base plate (base meshes: visual)
    arm = arm[:j] + ('<geom name="base_cable" type="box" size="0.07 0.056 0.006" pos="0.014 0 0.006" '
                     'contype="0" conaffinity="8" group="3" rgba="1 0 0 0.3"/>') + arm[j:]
    if wrist_cam:
        tag = '<body name="wrist_camera" '
        i = arm.index(tag); j = arm.index(">", i) + 1
        arm = arm[:j] + wrist_camera_xml() + arm[j:]
    (OUT / "so101.xml").write_text(arm)
    hf = write_desk_hfield(OUT / "assets/desk.bin")

    assets, world, eqs = [], [], []
    for name in ("arduino", "breadboard", "sensor"):
        assets.append(f'<mesh name="{name}" file="../../parts/{name}.obj"/>'
                      f'<texture name="{name}_tex" type="2d" file="../parts/{name}_top.png"/>'
                      f'<material name="{name}_mat" texture="{name}_tex"/>')
    meta = {"holes": {}, "pins": {}}

    # breadboard (static) + hole sites
    bb = PARTS["breadboard"]; L, Wd, Hb = bb["size"]
    sites = "".join(f'<site name="bb_{k}" pos="{x:.5f} {y:.5f} {Hb:.5f}" quat="0 1 0 0" size="0.0004" group="4"/>'
                    for k, (x, y, net) in breadboard_holes().items())
    world.append(f"""
    <body name="breadboard" pos="{fmt(bb['pos'])}" quat="{fmt(yaw_quat(bb['yaw']))}">
      <geom type="mesh" mesh="breadboard" material="breadboard_mat" contype="0" conaffinity="0" group="1"/>
      <geom name="bb_col" type="box" size="{L/2:.5f} {Wd/2:.5f} {Hb/2:.5f}" pos="0 0 {Hb/2:.5f}" group="3"/>
      <geom type="box" size="{L/2 + 0.0002:.5f} {Wd/2 + 0.0002:.5f} {(Hb - 0.002)/2:.5f}" pos="0 0 {(Hb - 0.002)/2:.5f}" rgba="0.93 0.92 0.88 1" contype="0" conaffinity="0" group="1"/>
      {sites}
    </body>""")
    meta["holes"].update({f"bb_{k}": net for k, (x, y, net) in breadboard_holes().items()})

    # Arduino (static): PCB, female headers (collision), USB-B socket + its site
    ar = PARTS["arduino"]; La, Wa, Ha = ar["size"]
    pins = uno_pins()
    hdr = ""
    for nm, keys in (("hd_top1", ["D8", "SCL"]), ("hd_top2", ["D0", "D7"]), ("hd_pwr", ["NC", "VIN"]), ("hd_ana", ["A0", "A5"])):
        xa, xb = sorted((pins[keys[0]][0], pins[keys[1]][0])); y = pins[keys[0]][1]
        hdr += (f'<geom name="{nm}" type="box" size="{(xb - xa) / 2 + P / 2:.5f} {P / 2:.5f} {HEADER_H / 2:.5f}" '
                f'pos="{(xa + xb) / 2:.5f} {y:.5f} {Ha + HEADER_H / 2:.5f}" rgba="0.08 0.08 0.08 1" group="1"/>')
    sites = "".join(f'<site name="ar_{k}" pos="{x:.5f} {y:.5f} {Ha + HEADER_H:.5f}" quat="0 1 0 0" size="0.0004" group="4"/>'
                    for k, (x, y, net) in pins.items())
    usb_y, usb_zc = 0.0113, Ha + 0.0055            # USB-B socket centre (Uno drawing, approx.)
    mouth_x = -La / 2 - 0.0062                      # socket overhangs the PCB edge (scan: 74 vs 68.6 mm)
    world.append(f"""
    <body name="arduino" pos="{fmt(ar['pos'])}" quat="{fmt(yaw_quat(ar['yaw']))}">
      <geom type="mesh" mesh="arduino" material="arduino_mat" contype="0" conaffinity="0" group="1"/>
      <geom name="ar_pcb" type="box" size="{La/2:.5f} {Wa/2:.5f} {Ha/2:.5f}" pos="0 0 {Ha/2:.5f}" group="3"/>
      <geom type="box" size="{La/2 + 0.0002:.5f} {Wa/2 + 0.0002:.5f} {(Ha - 0.0004)/2:.5f}" pos="0 0 {(Ha - 0.0004)/2:.5f}" rgba="0.06 0.22 0.55 1" contype="0" conaffinity="0" group="1"/>
      {hdr}
      <geom name="ar_usb" type="box" size="0.008 0.006 0.0055" pos="{mouth_x + 0.008:.5f} {usb_y:.5f} {usb_zc:.5f}" rgba="0.78 0.78 0.8 1" group="1"/>
      <geom type="box" size="0.0002 0.0045 0.0041" pos="{mouth_x - 0.0001:.5f} {usb_y:.5f} {usb_zc:.5f}" rgba="0.05 0.05 0.06 1" contype="0" conaffinity="0" group="1"/>
      <geom type="box" size="0.0003 0.0026 0.0016" pos="{mouth_x - 0.0003:.5f} {usb_y:.5f} {usb_zc:.5f}" rgba="0.92 0.92 0.9 1" contype="0" conaffinity="0" group="1"/>
      <site name="ar_USB" pos="{mouth_x:.5f} {usb_y:.5f} {usb_zc:.5f}" quat="0.5 0.5 0.5 0.5" size="0.0006" group="4"/>
      {sites}
      <site name="led13" pos="0.005 0.012 {Ha + 0.001:.5f}" size="0.0012" rgba="1 0.6 0 0.2" group="1"/>
      <site name="led_on" pos="0.020 0.012 {Ha + 0.001:.5f}" size="0.0012" rgba="0 1 0 0.2" group="1"/>
    </body>""")
    meta["holes"].update({f"ar_{k}": net for k, (x, y, net) in pins.items()})
    meta["holes"]["ar_USB"] = "USB_ARDUINO"

    # laptop CAD box + USB-A port site
    lp = laptop_geom()
    pz = lp["port"]; ax = lp["port_axis"]
    sx_ = np.cross([0, 0, 1.0], ax); sx_ /= np.linalg.norm(sx_)      # site z = into the port, x = plug width (horizontal)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([sx_, np.cross(ax, sx_), ax]).ravel())
    world.append(f"""
    <body name="laptop" pos="{lp['ctr'][0]:.5f} {lp['ctr'][1]:.5f} {lp['z'] + lp['half'][2]:.5f}" quat="{fmt(yaw_quat(lp['yaw']))}">
      <geom name="laptop_col" type="box" size="{fmt(lp['half'])}" rgba="0.55 0.55 0.58 1" group="1"/>
    </body>
    <site name="lap_USB" pos="{fmt(pz)}" quat="{fmt(q)}" size="0.0008" group="4"/>""")
    meta["holes"]["lap_USB"] = "USB_LAPTOP"

    # HC-SR04 (free): PCB slab + 2 transducers + 4 in-plane header pins along local -y
    se = PARTS["sensor"]; Ls, Ws, Hs = se["size"]
    # transducers as on the real HC-SR04: silver can, dark mesh face, thin silver rim
    caps = "".join(f'<geom type="cylinder" size="{c["radius"]} {c["half_height"]}" pos="{fmt(c["pos"])}" rgba="0.74 0.74 0.77 1" mass="0.002"/>'
                   f'<geom type="cylinder" size="{c["radius"] - 0.0009:.5f} 0.0002" pos="{c["pos"][0]} {c["pos"][1]} {c["pos"][2] + c["half_height"]:.5f}" '
                   f'rgba="0.17 0.17 0.19 1" contype="0" conaffinity="0" mass="0"/>'
                   for c in se["cylinders"])
    pins_x = [(i - 1.5) * P for i in range(4)]
    pg = "".join(f'<geom name="sensor_pin{i}" type="box" size="0.00032 0.003 0.00032" pos="{x:.5f} {-Ws/2 - 0.0025 - 0.003:.5f} {Hs/2:.5f}" mass="0.0002" rgba="0.85 0.7 0.3 1"/>'
                 f'<site name="sensor_tip{i}" pos="{x:.5f} {-Ws/2 - 0.0085:.5f} {Hs/2:.5f}" quat="0.707107 0.707107 0 0" size="0.0004"/>'
                 for i, x in enumerate(pins_x))
    sz = se["pos"][2] + 0.0005
    world.append(f"""
    <body name="sensor" pos="{se['pos'][0]:.5f} {se['pos'][1]:.5f} {sz:.5f}" quat="{fmt(yaw_quat(se['yaw']))}">
      <freejoint name="sensor"/>
      <geom type="mesh" mesh="sensor" material="sensor_mat" contype="0" conaffinity="0" group="1" mass="0"/>
      <geom name="sensor_pcb" type="box" size="{Ls/2} {Ws/2} {Hs/2}" pos="0 0 {Hs/2}" mass="0.004" group="3" friction="1 0.01 0.001"/>
      <geom name="sensor_hdr" type="box" size="0.0051 0.00125 0.00125" pos="0 {-Ws/2 - 0.00125:.5f} {Hs/2}" mass="0.0005" rgba="0.08 0.08 0.08 1"/>
      {caps}{pg}
      <site name="sensor_eye" pos="0 0 {Hs + 0.0125:.5f}" size="0.001"/>
    </body>""")
    meta["pins"]["sensor"] = dict(n=4, names=SENSOR_PINS, roll_sym=180, depth=0.006, force=F_SEAT)

    # jumpers: Arduino end pre-plugged (welded at start), free end lying on the desk
    colors = WIRE_RGBA
    meta["start_seated"] = {}
    for k, (w, pin) in enumerate(WIRES):
        free_pos = (0.012, -0.004 + 0.012 * k, desk_z(0.012, 0.0) + 0.0015)
        qflat = np.zeros(4); mujoco.mju_quatZ2Vec(qflat, np.array([-1.0, 0, 0]))  # lying, pin toward +x
        world.append(dupont_xml(f"{w}_bb", *poses.get(f"{w}_bb", (free_pos, qflat)), colors[w], inner.get(f"{w}_bb", "")))
        world.append(dupont_xml(f"{w}_ar", *poses.get(f"{w}_ar", ((0, 0, 0.3 + 0.02 * k), (1, 0, 0, 0))), colors[w],
                                inner.get(f"{w}_ar", "")))  # seated by Twin.reset
        meta["pins"][f"{w}_bb"] = dict(n=1, roll_sym=90, depth=0.006, force=F_SEAT)
        meta["pins"][f"{w}_ar"] = dict(n=1, roll_sym=90, depth=0.006, force=F_SEAT)
        meta["start_seated"][f"{w}_ar"] = [f"ar_{pin}"]
    # USB cable: B end near the Arduino socket, A end near the laptop (lying flat)
    qb = np.zeros(4); mujoco.mju_quatZ2Vec(qb, np.array([0, 1.0, 0]))
    xb, dB = usb_xml("usbB", "B", *poses.get("usbB", ((-0.15, -0.03, desk_z(-0.15, -0.03) + 0.0066), qb)), inner.get("usbB", ""))
    xa, dA = usb_xml("usbA", "A", *poses.get("usbA", ((0.03, -0.03, desk_z(0.03, -0.03) + 0.0041), qb)), inner.get("usbA", ""))
    world += [xb, xa]
    meta["pins"]["usbB"] = dict(n=1, roll_sym=360, depth=dB, force=F_SEAT_USB)
    meta["pins"]["usbA"] = dict(n=1, roll_sym=360, depth=dA, force=F_SEAT_USB)
    for plug in meta["pins"]:
        eqs.append(f'<weld name="seat_{plug}" body1="{plug}" active="false"/>')
    eqs += cab_eq
    ext = '<extension><plugin plugin="mujoco.elasticity.cable"/></extension>' if cables else ""

    xml = f"""<mujoco model="breadboard_twin">
  <include file="so101.xml"/>
  {ext}
  <option timestep="0.001" cone="elliptic" impratio="10"/>
  <visual><headlight diffuse="0.35 0.35 0.35" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>
  <asset>
    <hfield name="desk" file="desk.bin" size="{fmt(hf['size'])}"/>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.62 0.48 0.33" width="8" height="8"/>
    <material name="wood" texture="wood" rgba="1 1 1 1"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true" castshadow="true" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <geom name="desk" type="hfield" hfield="desk" pos="{fmt(hf['pos'])}" material="wood" friction="0.8 0.01 0.001"/>
    <camera name="front" pos="0.0 0.55 0.45" xyaxes="-1 0 0 0 -0.6 0.8"/>
    <camera name="top" pos="0.0 0.0 0.9" xyaxes="1 0 0 0 1 0"/>
    {''.join(world)}
  </worldbody>
  <contact>{''.join(cab_ex)}</contact>
  <equality>{''.join(eqs)}</equality>
  <sensor><rangefinder name="sonar" site="sensor_eye" cutoff="4.0"/></sensor>
</mujoco>"""
    (OUT / "scene.xml").write_text(xml)
    meta["base"] = dict(xy=list(base_xy), yaw=base_yaw, z=bz)
    (OUT / "scene_meta.json").write_text(json.dumps(meta, indent=1))
    return OUT / "scene.xml"


# ---------------------------------------------------------------- runtime
class Twin:
    def __init__(self, xml=OUT / "scene.xml"):
        self.xml = xml
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.meta = json.loads((Path(xml).parent / "scene_meta.json").read_text())
        m = self.m
        self.holes = {n: (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n), net) for n, net in self.meta["holes"].items()}
        self.plugs = {}
        for p, spec in self.meta["pins"].items():
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p)
            jid = m.body_jntadr[bid]
            self.plugs[p] = dict(spec, bid=bid, qadr=m.jnt_qposadr[jid], vadr=m.jnt_dofadr[jid],
                                 tips=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{p}_tip{i}") for i in range(spec["n"])],
                                 pins=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{p}_pin{i}") for i in range(spec["n"])],
                                 eq=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"seat_{p}"),
                                 geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g] == bid])
        # sim-only: weld softness (hand, foam park, seat) is scaled by body_invweight0 (compile time, ~1/inertia). A 1 g
        # dupont (~1e-8 kg m2) made every weld ~free in rotation: its cable's tiny bending torque swung it 40-70 deg in the
        # hand (12-13). Floor the plug inertia at ~a 50 g plug's and set invweight0 to match.
        for p in self.plugs.values():
            b_ = p["bid"]
            m.body_inertia[b_] = np.maximum(m.body_inertia[b_], 2e-6)
            m.body_invweight0[b_, 1] = min(m.body_invweight0[b_, 1], 1 / m.body_inertia[b_].mean())
        for p in ("usbA", "usbB"):  # P4f: the straight USB cable twisted the seated USB plugs 46-59 deg out of their
            if p in self.plugs:     # sockets; 10x stiffer welds (seat/park/hand) hold them (tested 12-13: 0.3/1.3 deg)
                m.body_invweight0[self.plugs[p]["bid"]] /= 10
        for name, *_ in CABLES:     # P4f: same for the welded last cable segment (0.5 g): the straight-memory cable's
            b_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{name}_cB_last")   # torque bent it out of the plug
            if b_ >= 0:
                m.body_inertia[b_] = np.maximum(m.body_inertia[b_], 2e-6)
                m.body_invweight0[b_, 1] = min(m.body_invweight0[b_, 1], 1 / m.body_inertia[b_].mean())
        self.seated = {}            # plug -> list of hole names (per pin)
        self.sonar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "sonar")
        self.led13 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "led13")
        self.led_on = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "led_on")
        self.cables = Cables(self)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.seated.clear()
        for p in self.plugs.values():
            self.m.geom_contype[p["pins"]] = 1; self.m.geom_conaffinity[p["pins"]] = 1
        mujoco.mj_forward(self.m, self.d)
        for p, holes in self.meta["start_seated"].items():
            self.force_seat(p, holes)
        self.bend_cables()

    def bend_cables(self):
        """Straight-built jumpers -> start arc (OUT/cable_bent.json, world): ball joints by parallel transport, then the
        end weld's relpose from that bent pose (MuJoCo took it from the straight qpos0)."""
        f = Path(self.xml).parent / "cable_bent.json"
        bent = json.loads(f.read_text()) if f.exists() else {}
        m, d = self.m, self.d
        for name, P in bent.items():
            b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{name}_cB_first")
            if b0 < 0:
                continue
            bl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{name}_cB_last")
            P = np.asarray(P); mujoco.mj_forward(m, d)
            Rw = d.xmat[b0].reshape(3, 3).copy()
            for i, b in enumerate(range(b0 + 1, bl + 1), 1):
                e = m.body_pos[b] / np.linalg.norm(m.body_pos[b])       # straight tangent in the parent frame
                if i + 1 < len(P):
                    t = P[i + 1] - P[i]; t /= np.linalg.norm(t)
                else:
                    t = Rw @ e
                a = Rw @ e; ax = np.cross(a, t); sn = np.linalg.norm(ax); cs = float(a @ t)
                A = np.eye(3)
                if sn > 1e-9:
                    k = ax / sn; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                    A = np.eye(3) + sn * K + (1 - cs) * K @ K
                q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rw.T @ A @ Rw).ravel())
                d.qpos[m.jnt_qposadr[m.body_jntadr[b]]:][:4] = q
                Rw = A @ Rw
            mujoco.mj_forward(m, d)
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"cable_{name}")
            b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
            R1 = d.xmat[b1].reshape(3, 3)
            q1i = np.zeros(4); mujoco.mju_negQuat(q1i, d.xquat[b1]); qr = np.zeros(4); mujoco.mju_mulQuat(qr, q1i, d.xquat[b2])
            R2 = d.xmat[b2].reshape(3, 3)     # relpose pos includes the anchor (body2 frame), as MuJoCo compiles it
            m.eq_data[e, 3:6] = R1.T @ (d.xpos[b2] + R2 @ m.eq_data[e, 0:3] - d.xpos[b1]); m.eq_data[e, 6:10] = qr
        mujoco.mj_forward(m, d)

    def settle(self, t=1.0):
        """Let the cables fall onto the desk and parts (physics), then restart the clock."""
        for _ in range(int(t / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0

    def cable_arcs(self):
        """World start shape of every cable from the plugs' current poses (pass 1: no cables in the model yet)."""
        mujoco.mj_forward(self.m, self.d)
        sid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, n)
        out = {}
        for name, parent, other, L, r, _ in CABLES:
            (pa, Ra), (pb, Rb) = self._site_frame(sid(f"{parent}_end")), self._site_frame(sid(f"{other}_end"))
            out[name] = (self.cables.u_arc if name == "usb" else self.cables.arc)(pa, Ra[:, 2], pb, Rb[:, 2], L, r)
        return out

    # -- geometry helpers
    def _site_frame(self, sid):
        return self.d.site_xpos[sid].copy(), self.d.site_xmat[sid].reshape(3, 3).copy()

    def _plug_force(self, plug):
        """Normal force pressing the plug's pin geoms against anything that is not the plug."""
        f6 = np.zeros(6); tot = 0.0; pins = set(self.plugs[plug]["pins"])
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in pins or c.geom2 in pins:
                mujoco.mj_contactForce(self.m, self.d, i, f6); tot += abs(f6[0])
        return tot

    def _match(self, plug):
        """Nearest hole per pin tip + lateral / axial / angle errors. None if any pin misses."""
        res = []
        used = set(h for hs in self.seated.values() for h in hs)
        for t in self.plugs[plug]["tips"]:
            tp, tR = self._site_frame(t)
            best = None
            for name, (sid, net) in self.holes.items():
                if name in used:
                    continue
                hp, hR = self._site_frame(sid)
                v = tp - hp; ax = hR[:, 2]
                lat = np.linalg.norm(v - ax * (v @ ax))
                if lat < TOL_LAT and -0.003 < -(v @ ax) < 0.003 and np.arccos(np.clip(tR[:, 2] @ ax, -1, 1)) < TOL_ANG:
                    if best is None or lat < best[0]:
                        best = (lat, name)
            if best is None:
                return None
            res.append(best[1])
        return res if len(set(res)) == len(res) else None

    def _seated_pose(self, plug, holes):
        """Rigid pose that puts the pin tips `depth` into the holes, axes aligned, roll snapped."""
        P_ = self.plugs[plug]
        bp, bR = self.d.xpos[P_["bid"]].copy(), self.d.xmat[P_["bid"]].reshape(3, 3).copy()
        tips = [self._site_frame(t) for t in P_["tips"]]
        hs = [self._site_frame(self.holes[h][0]) for h in holes]
        a_t, a_h = tips[0][1][:, 2], hs[0][1][:, 2]
        R1 = rot_between(a_t, a_h)                                   # align insertion axes
        if P_["n"] > 1:                                              # roll: pin line -> hole line
            u = R1 @ (tips[-1][0] - tips[0][0]); w = hs[-1][0] - hs[0][0]
        else:                                                        # roll: site x -> hole x, with symmetry
            u = R1 @ tips[0][1][:, 0]; w = hs[0][1][:, 0]
        u -= a_h * (u @ a_h); w -= a_h * (w @ a_h)
        ang = np.arctan2(np.cross(u, w) @ a_h, u @ w)
        sym = np.radians(P_["roll_sym"])
        if P_["n"] == 1:
            snapped = np.round(ang / sym) * sym
            if P_["roll_sym"] >= 360 and abs(ang - snapped) > np.radians(20):
                return None                                          # keyed plug upside down: no fit
            ang = ang - snapped                                      # nearest symmetric orientation
        R = axis_angle(a_h, ang) @ R1 @ bR
        tip_local = bR.T @ (tips[0][0] - bp)
        target_tip = hs[0][0] + a_h * P_["depth"]
        return target_tip - R @ tip_local, R

    def force_seat(self, plug, holes):
        """Seat a plug in the given holes regardless of where it is now (setup + tests)."""
        P_ = self.plugs[plug]
        hs = [self._site_frame(self.holes[h][0]) for h in holes]
        tips = [self._site_frame(t) for t in P_["tips"]]
        # first bring it above the holes with axes roughly aligned, then compute the exact seat
        bp, bR = self.d.xpos[P_["bid"]].copy(), self.d.xmat[P_["bid"]].reshape(3, 3).copy()
        R1 = rot_between(tips[0][1][:, 2], hs[0][1][:, 2]) @ bR
        a = hs[0][1][:, 2]
        if P_["n"] == 1:
            u = R1 @ bR.T @ tips[0][1][:, 0]; w = hs[0][1][:, 0]
            u -= a * (u @ a); w -= a * (w @ a)
            R1 = axis_angle(a, np.arctan2(np.cross(u, w) @ a, u @ w)) @ R1
        else:
            u = R1 @ bR.T @ (tips[-1][0] - tips[0][0]); w = hs[-1][0] - hs[0][0]
            u -= a * (u @ a); w -= a * (w @ a)
            R1 = axis_angle(a, np.arctan2(np.cross(u, w) @ a, u @ w)) @ R1
        tl = bR.T @ (tips[0][0] - bp)
        self._set_pose(plug, hs[0][0] - R1 @ tl, R1)
        mujoco.mj_forward(self.m, self.d)
        pose = self._seated_pose(plug, holes)
        assert pose is not None, f"{plug} cannot be seated in {holes}"
        self._seat(plug, holes, *pose)

    def _set_pose(self, plug, pos, R):
        P_ = self.plugs[plug]; q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
        self.d.qpos[P_["qadr"]:P_["qadr"] + 3] = pos; self.d.qpos[P_["qadr"] + 3:P_["qadr"] + 7] = q
        self.d.qvel[P_["vadr"]:P_["vadr"] + 6] = 0

    def _seat(self, plug, holes, pos, R):
        P_ = self.plugs[plug]
        self._set_pose(plug, pos, R)
        self.m.geom_contype[P_["pins"]] = 0; self.m.geom_conaffinity[P_["pins"]] = 0   # pins now inside the hole
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); qc = q * np.array([1, -1, -1, -1])
        e = P_["eq"]
        self.m.eq_data[e, 0:3] = pos; self.m.eq_data[e, 3:6] = 0; self.m.eq_data[e, 6:10] = qc   # weld to world at pose
        self.d.eq_active[e] = 1
        self.seated[plug] = list(holes)
        mujoco.mj_forward(self.m, self.d)

    def check_insertions(self):
        for plug, P_ in self.plugs.items():
            if plug in self.seated:
                continue
            holes = self._match(plug)
            if holes is None:
                continue
            if self._plug_force(plug) < P_["force"]:
                continue
            pose = self._seated_pose(plug, holes)
            if pose is not None:
                self._seat(plug, holes, *pose)

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self.check_insertions()
        return self.status()

    # -- netlist + "sketch"
    def nets(self):
        parent = {}
        def f(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        def u(a, b): parent[f(a)] = f(b)
        for plug, holes in self.seated.items():
            nets = [self.holes[h][1] for h in holes]
            if plug == "sensor":
                for nm, n in zip(SENSOR_PINS, nets):
                    u(f"S_{nm}", n)
            else:
                u(f"{plug}", nets[0])
        for w, _ in WIRES:
            u(f"{w}_ar", f"{w}_bb")
        u("usbA", "usbB")
        return f

    def status(self):
        f = self.nets()
        powered = f("USB_ARDUINO") == f("USB_LAPTOP")
        short = f("5V") == f("GND")
        wired = all(f(a) == f(b) for a, b in (("S_VCC", "5V"), ("S_GND", "GND"), ("S_TRIG", "D9"), ("S_ECHO", "D10")))
        r = float(self.d.sensordata[self.sonar])
        if not powered or short:
            dist, text = None, "(no serial port)" if not powered else "(USB power off: short 5V-GND)"
        elif not wired:
            dist, text = 0.0, "Distance: 0 cm"                     # pulseIn() timeout -> 0 in the sketch
        else:
            cm = r * 100 if 0.02 <= r <= 4.0 else 0.0
            dist, text = cm, f"Distance: {cm:.0f} cm"
        on = powered and not short
        period = np.clip((dist or 0) * 0.02, 0.05, 1.0) if on and wired and dist else None
        blink = on and period is not None and (self.d.time % period) < period / 2
        self.m.site_rgba[self.led_on, 3] = 1.0 if on else 0.2
        self.m.site_rgba[self.led13, 3] = 1.0 if blink else 0.2
        return dict(powered=powered, short=short, wired=wired, dist_cm=dist, serial=text, seated=dict(self.seated))


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = a @ b
    if c < -0.999999:
        p = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        return axis_angle(p / np.linalg.norm(p), np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_angle(a, t):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


# ---------------------------------------------------------------- IK (5 arm joints, position + approach axis)
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class ArmIK:
    def __init__(self, m):
        self.m = m; self.d = mujoco.MjData(m)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self.qa = [m.jnt_qposadr[j] for j in self.j]; self.va = [m.jnt_dofadr[j] for j in self.j]
        self.lo, self.hi = m.jnt_range[self.j, 0], m.jnt_range[self.j, 1]
        # approach axis of the gripper = site axis closest to (site - gripper body origin)
        mujoco.mj_forward(m, self.d)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        v = self.d.site_xpos[self.site] - self.d.xpos[g]
        R = self.d.site_xmat[self.site].reshape(3, 3)
        loc = R.T @ v; k = int(np.argmax(abs(loc)))
        self.ax_local = np.eye(3)[k] * np.sign(loc[k])

    def solve(self, target, approach=None, q0=None, iters=300, seeds=4, rng=np.random.default_rng(0)):
        best = None
        for s in range(seeds):
            q = (np.array(q0) if (q0 is not None and s == 0) else rng.uniform(self.lo * 0.8, self.hi * 0.8))
            for _ in range(iters):
                self.d.qpos[self.qa] = q
                mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
                p = self.d.site_xpos[self.site]; R = self.d.site_xmat[self.site].reshape(3, 3)
                jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
                mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
                e = [target - p]; J = [jp[:, self.va]]
                if approach is not None:
                    a = R @ self.ax_local
                    e.append(0.05 * np.cross(a, approach)); J.append(0.05 * jr[:, self.va])
                e = np.concatenate(e); J = np.vstack(J)
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
                q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
            self.d.qpos[self.qa] = q; mujoco.mj_kinematics(self.m, self.d)
            pe = np.linalg.norm(target - self.d.site_xpos[self.site])
            ae = 0.0 if approach is None else np.degrees(np.arccos(np.clip((self.d.site_xmat[self.site].reshape(3, 3) @ self.ax_local) @ approach, -1, 1)))
            margin = float(np.min(np.minimum(q - self.lo, self.hi - q)))
            score = (pe < 0.002 and ae < 5, margin, -pe)
            if best is None or score > best[0]:
                best = (score, q.copy(), pe, ae, margin)
        return dict(ok=best[0][0], q=best[1], pos_err=best[2], ang_err=best[3], margin=best[4])


# ---------------------------------------------------------------- desk height maps + cable start shapes
class Cables:
    """Desk height maps (surf0 = desk only, used by compose.py; surf = desk + part tops) and the start shape of each
    cable. The cables themselves are MuJoCo cable composites (build())."""
    def __init__(self, tw):
        self.tw = tw
        d = desk_map()
        self.surf = np.nan_to_num(d["surf"]); self.surf0 = self.surf.copy()  # desk only (surf gets part tops)
        self.x0, self.y1, self.mpp = float(d["x0"]), float(d["y1"]), float(d["mpp"])

    def _ground(self, p):
        r = np.clip(((self.y1 - p[:, 1]) / self.mpp).astype(int), 0, self.surf.shape[0] - 1)
        c = np.clip(((p[:, 0] - self.x0) / self.mpp).astype(int), 0, self.surf.shape[1] - 1)
        return self.surf[r, c]

    def _raise_parts(self):
        """Cables rest ON the breadboard, Uno and laptop (the desk map alone let them sag through the parts)."""
        if getattr(self, "_raised", False):
            return
        m, d = self.tw.m, self.tw.d
        H, W = self.surf.shape
        rr, cc = np.mgrid[0:H, 0:W]
        X = self.x0 + (cc + 0.5) * self.mpp; Y = self.y1 - (rr + 0.5) * self.mpp
        for n in ("bb_col", "ar_pcb", "laptop_col", "hd_top1", "hd_top2", "hd_pwr", "hd_ana", "foam", "base_cable"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            if g < 0:
                continue
            c, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            lx = (X - c[0]) * R[0, 0] + (Y - c[1]) * R[1, 0]; ly = (X - c[0]) * R[0, 1] + (Y - c[1]) * R[1, 1]
            inside = (abs(lx) < sz[0]) & (abs(ly) < sz[1])
            self.surf[inside] = np.maximum(self.surf[inside], c[2] + sz[2])
        self._raised = True

    def u_arc(self, pa, ta, pb, tb, L, r):
        """USB start shape: both plugs lie pointing the same way -> smooth U on the desk: straight legs out of the
        housings along ta/tb, then a half-ellipse; total length L (the rope solver curled 50 cm into knots, 12-13)."""
        self._raise_parts()
        u = (ta + tb) * [1, 1, 0]; u /= np.linalg.norm(u)
        A0, B0 = pa * [1, 1, 0], pb * [1, 1, 0]
        th = np.linspace(0, np.pi, 200)[:, None]

        def path(dl):
            A, B = A0 + u * dl, B0 + u * dl
            c, a = (A + B) / 2, (B - A) / 2
            ry = 0.2 * np.linalg.norm(a)                 # flat U: top stays clear of the robot base footprint
            ell = c - a * np.cos(th) + u * ry * np.sin(th)
            return np.vstack([A0 + u * np.linspace(0, dl, 30)[:, None], ell, B0 + u * np.linspace(dl, 0, 30)[:, None]])
        length = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        lo, hi = 0.0, L
        for _ in range(40):
            dl = (lo + hi) / 2; lo, hi = (dl, hi) if length(path(dl)) < L else (lo, dl)
        q = path(lo)
        q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-6]]
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        n = max(8, int(round(cum[-1] / 0.01)))
        P_ = np.column_stack([np.interp(np.linspace(0, cum[-1], n + 1), cum, q[:, i]) for i in range(2)] + [np.zeros(n + 1)])
        f = np.linspace(0, 1, n + 1)
        P_[:, 2] = np.maximum(pa[2] * (1 - f) + pb[2] * f, self._ground(P_) + r + 0.0005)
        # P4f 12-13 (user: "Arduino cable is hassle"): the cable must leave EACH plug along ITS axis at plug height (the
        # 1st segment used to drop to the desk + follow the mean axis -> it came out of the side/top of the housings).
        seg = cum[-1] / n; K = 6                           # 2 rigid-straight segments, then blend over 4
        for p0, t0, idx in ((pa, ta, np.arange(K)), (pb, tb, len(P_) - 1 - np.arange(K))):
            for j, i in enumerate(idx):
                w = 1.0 if j <= 2 else 1 - (j - 2) / (K - 2)
                P_[i] = w * (p0 + t0 * seg * j) + (1 - w) * P_[i]
        for _ in range(6):
            P_[3:-3] = 0.5 * P_[3:-3] + 0.25 * (P_[2:-4] + P_[4:-2])
            P_[3:-3, 2] = np.maximum(P_[3:-3, 2], self._ground(P_[3:-3]) + r + 0.0005)
        return P_

    def arc(self, pa, ta, pb, tb, L, r, settle=300, dt=1 / 60):
        """Start shape of one cable (= the cable plugin's stress-free shape): the P2-P4 visual rope solver (look
        approved 12-12): particle chain of length L, end tangents along the plugs (leaves the housings straight),
        bending limit (~36 deg per joint jumper, USB springier), gravity, rests on desk + part tops."""
        self._raise_parts()
        # P4f 12-13: 4 mm segments, <=16 deg per joint (was 8 mm / 36 deg: the user saw polygon zigzags up close)
        n = max(12, int(L / 0.004)); seg = L / (n - 1); bend = 1.97 if L > 0.3 else 1.98
        t = np.linspace(0, 1, n)[:, None]
        e = (pb - pa) * [1, 1, 0]; side = np.array([-e[1], e[0], 0]) / (np.linalg.norm(e) + 1e-9)
        away = (pa + pb) / 2 - np.append(np.mean(LAPTOP, 0), 0)          # loose loop bulges away from the laptop
        side *= np.sign(side @ away) or 1
        lo, hi = 0.0, L                                                  # bulge height so the arc length = L
        for _ in range(40):
            h = (lo + hi) / 2; q = pa + (pb - pa) * t + side * h * np.sin(np.pi * t)
            lo, hi = (h, hi) if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < L else (lo, h)
        p, prev = q.copy(), q.copy()
        g = np.array([0, 0, -9.81]) * dt * dt
        for _ in range(settle):
            v = (p - prev) * 0.9; prev[:] = p; p += v + g
            for _ in range(20):
                p[0], p[1] = pa, pa + ta * seg; p[-1], p[-2] = pb, pb + tb * seg
                dv = p[1:] - p[:-1]; dl = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-9
                corr = dv * (1 - seg / dl) * 0.5
                p[:-1] += corr; p[1:] -= corr
                dv2 = p[2:] - p[:-2]; dl2 = np.linalg.norm(dv2, axis=1, keepdims=True) + 1e-9
                short = np.minimum(dl2 - bend * seg, 0) / dl2 * 0.25
                p[:-2] += dv2 * short; p[2:] -= dv2 * short
                p[:, 2] = np.maximum(p[:, 2], self._ground(p) + r)
            p[0], p[1] = pa, pa + ta * seg; p[-1], p[-2] = pb, pb + tb * seg
        for _ in range(4):                                               # light smoothing (ends + tangents kept)
            p[2:-2] = 0.5 * p[2:-2] + 0.25 * (p[1:-3] + p[3:-1])
            p[2:-2, 2] = np.maximum(p[2:-2, 2], self._ground(p[2:-2]) + r)
        return p
