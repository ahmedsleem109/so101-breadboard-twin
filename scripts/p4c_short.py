"""P4c: first Short (9:16, 20 s) from the portrait build render.

Input : results/p4c_frames/*.jpg + results/p4c_meta.json  (scripts/p4_build.py --short --w 1080 --h 1920)
Output: results/p4c_short.mp4 (silent AAC track: the voice intro/outro is recorded in the booth, lines in
        results/p4c_voice.txt) + results/p4c_short_sheet.jpg (contact sheet to check before sharing).

Shorts rules: real sim footage only, visual hook first, small sparse captions, edits = speed ramp / push-in / freeze.
Timeline (30 fps, 600 frames):
  0.0- 3.0 s  HOOK    wave, hand 15 -> 5 cm, serial reading jumps; slow push-in
  3.0-~22 s   BUILD   whole build time-remapped (speed badge shows it). P4d-2 (user 12-13): inserts from the close
                      camera c*.jpg at real time, picks/transit from the TOP view t*.jpg (needs --top) at 5x / 8x;
                      if the build exceeds BUILD_MAX only the top-view parts are sped up further
  then        PAYOFF  rest of the wave at real time (15 / 6 / 20 cm), portrait chase camera
  last 0.5 s  FREEZE  last reading held
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SRC = RES / "p4c_frames"
OUT = RES / "p4c_short_frames"
FPS, W, H = 30, 1080, 1920
HOOK, BUILD_MAX, PAYOFF, FREEZE = 90, 570, 120, 15
HOOK_OFF = 10   # skip the first wave frames ("Distance: 0 cm" with the gripper over the sensor)
F_CAP = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
F_SER = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 46)
F_SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
HOOK_TXT = "No robot arm. No sensor kit. Just my desk."   # edit freely: viewer's pain, not the fix
PAYOFF_TXT = "Wired right -> it measures"
SPEED = {"close": 1.0, "insert": 2.5, "pick": 5.0, "fast": 8.0}


def step_label(cap):
    return cap.split(":")[0] if ": pick" in cap or ": pull" in cap else cap


def text(dr, xy, s, font, fill, anchor="mm"):
    dr.text(xy, s, font=font, fill=fill, anchor=anchor, stroke_width=4, stroke_fill=(0, 0, 0))


def overlay(img, m, cap, badge=None):
    im = Image.fromarray(img[..., ::-1])
    dr = ImageDraw.Draw(im, "RGBA")
    if cap:
        text(dr, (W // 2, 250), cap, F_CAP, (255, 255, 255))
    ok = m["dist"] not in (None, 0.0)
    ser = m["serial"]
    w = dr.textlength(ser, font=F_SER) + 60
    y = 1300
    dr.rounded_rectangle((W // 2 - w / 2, y - 48, W // 2 + w / 2, y + 48), 18, fill=(10, 14, 20, 210),
                         outline=(80, 255, 120, 255) if ok else (120, 120, 120, 255), width=3)
    dr.text((W // 2, y), ser, font=F_SER, fill=(90, 255, 120) if ok else (190, 190, 190), anchor="mm")
    dr.text((W // 2, y - 72), "Arduino serial port", font=F_SMALL, fill=(220, 220, 220), anchor="mm",
            stroke_width=3, stroke_fill=(0, 0, 0))
    text(dr, (W // 2, 1480), "sim robot  |  real desk 3D scan", F_SMALL, (225, 225, 225))
    if badge:
        text(dr, (W - 190, 250), badge, F_CAP, (255, 220, 90))
    return np.asarray(im)[..., ::-1]


def load(i, m):
    """Source frame i (0-based): close insert camera while inserting, else top view, else portrait chase."""
    for pre in (("c", "t", "") if m.get("close") else ("t", "")):
        f = SRC / f"{pre}{i + 1:05d}.jpg"
        if f.exists():
            img = cv2.imread(str(f))
            h, w = img.shape[:2]
            if (w, h) != (W, H):  # cover-crop to 9:16
                s = max(W / w, H / h)
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
                img = img[y0:y0 + H, x0:x0 + W]
            return img
    raise FileNotFoundError(i)


def push_in(img, z):
    if z <= 1.0:
        return img
    cw, ch = int(W / z), int(H / z)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC)


def main():
    meta = json.loads((RES / "p4c_meta.json").read_text())
    n = len(meta)
    wave0 = next(i for i, m in enumerate(meta) if m["cap"].startswith("It works"))
    assert wave0 + HOOK_OFF + HOOK + PAYOFF <= n, (wave0, n)
    # BUILD: speed per source frame, then scale so the build fits exactly BUILD output frames
    close = np.array([bool(m.get("close")) and (SRC / f"c{i + 1:05d}.jpg").exists() for i, m in enumerate(meta[:wave0])])
    sp = np.array([SPEED["close"] if c else SPEED["fast"] if m["fast"] else SPEED["insert"] if "->" in m["cap"]
                   else SPEED["pick"] for c, m in zip(close, meta[:wave0])])
    dur = 1.0 / sp
    if dur.sum() > BUILD_MAX:   # squeeze the non-close parts first, then everything
        rest = BUILD_MAX - dur[close].sum()
        if rest > 0.15 * BUILD_MAX:
            dur[~close] *= rest / dur[~close].sum()
        else:
            dur *= BUILD_MAX / dur.sum()
    BUILD = int(round(dur.sum()))
    dur *= BUILD / dur.sum()
    print(f"build: {close.sum()} close src frames, {BUILD / FPS:.1f} s")
    t = np.concatenate([[0], np.cumsum(dur)])           # output time (frames) at each source frame start
    plan = []                                           # (src index, caption, badge, zoom)
    for k in range(HOOK):
        plan.append((wave0 + HOOK_OFF + k, HOOK_TXT, None, 1.0 + 0.10 * k / HOOK))
    for k in range(BUILD):
        i = min(int(np.searchsorted(t, k + 0.5) - 1), wave0 - 1)
        plan.append((i, step_label(meta[i]["cap"]), f"{1 / dur[i]:.0f}x", 1.0))
    for k in range(PAYOFF):
        plan.append((wave0 + HOOK_OFF + HOOK + k, PAYOFF_TXT, None, 1.0))
    plan += [plan[-1]] * FREEZE
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.jpg"):
        f.unlink()
    sheet = []
    for k, (i, cap, badge, z) in enumerate(plan, 1):
        img = push_in(load(i, meta[i]) if HOOK <= k - 1 < HOOK + BUILD else cv2.imread(str(SRC / f"{i + 1:05d}.jpg")), z)
        img = overlay(img, meta[i], cap, badge)
        cv2.imwrite(str(OUT / f"{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if k % 50 == 1:
            sheet.append(cv2.resize(img, (270, 480)))
    rows = [np.hstack(sheet[r:r + 6] + [np.zeros_like(sheet[0])] * (6 - len(sheet[r:r + 6])))
            for r in range(0, len(sheet), 6)]
    cv2.imwrite(str(RES / "p4c_short_sheet.jpg"), np.vstack(rows))
    out = RES / "p4c_short.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(OUT / "%05d.jpg"),
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", str(out)], check=True)
    print(f"wrote {out.relative_to(ROOT)}: {len(plan) / FPS:.1f} s, build {wave0} src frames -> {BUILD}, "
          f"wave from src {wave0}")


if __name__ == "__main__":
    main()
