"""Guided phone capture over adb: tap the Samsung camera shutter every INTERVAL s,
pull each photo, convert HEIC -> JPG, score sharpness/brightness, build a contact sheet.

usage: .venv/bin/python scripts/capture.py <name> <shots> [interval_s]
out:   capture/<name>/NNN.jpg, capture/<name>/scores.tsv, capture/<name>/sheet.jpg
Phone: portrait, camera app open in PHOTO mode (shutter at 540,1935 on 1080x2340).
"""
import subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, pillow_heif

name, shots = sys.argv[1], int(sys.argv[2])
interval = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
out = Path(__file__).resolve().parent.parent / "capture" / name
out.mkdir(parents=True, exist_ok=True)
DCIM = "/sdcard/DCIM/Camera"


def adb(*a):
    return subprocess.run(["adb", *a], capture_output=True, text=True).stdout


def newest():
    return adb("shell", "ls", "-t", DCIM).split()[0]


adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
# camera app follows the phone's rotation; shutter/PHOTO-label spots per display orientation
SPOTS = {0: ((540, 1935), (324, 2152)), 2: ((540, 405), (756, 188)),
         3: ((400, 540), (184, 512)), 1: ((1940, 540), (2156, 568))}


def orient():
    for ln in adb("shell", "dumpsys", "input").splitlines():
        if "Viewport INTERNAL" in ln and "orientation=" in ln:
            return int(ln.split("orientation=")[1].split(",")[0])
    return 0


def tap(k):
    x, y = SPOTS.get(orient(), SPOTS[0])[k]
    adb("shell", "input", "tap", str(x), str(y))


tap(1)  # "PHOTO" mode label (video mode makes taps record)
time.sleep(1.5)
last = newest()
rows, thumbs = [], []
for i in range(shots):
    t0 = time.time()
    tap(0)
    f = last
    while f == last and time.time() - t0 < 5:
        time.sleep(0.3)
        f = newest()
    if f == last:
        print(f"{i:03d} no photo"); continue
    last = f
    if not f.endswith((".heic", ".jpg")):
        sys.exit(f"{f}: camera not in PHOTO mode; stop and fix")
    time.sleep(0.5)  # let the phone finish writing
    tmp = out / f
    adb("pull", f"{DCIM}/{f}", str(tmp))
    a = np.asarray(pillow_heif.open_heif(str(tmp)))[:, :, ::-1] if f.endswith(".heic") else cv2.imread(str(tmp))
    tmp.unlink()
    cv2.imwrite(str(out / f"{i:03d}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    g = cv2.cvtColor(cv2.resize(a, (1000, int(1000 * a.shape[0] / a.shape[1]))), cv2.COLOR_BGR2GRAY)
    sharp, bright = cv2.Laplacian(g, cv2.CV_64F).var(), g.mean()
    rows.append(f"{i:03d}\t{f}\t{sharp:.0f}\t{bright:.0f}")
    th = cv2.resize(a, (180, int(180 * a.shape[0] / a.shape[1])))
    cv2.putText(th, f"{i} s{sharp:.0f}", (4, 18), 0, 0.5, (0, 0, 255) if sharp < 120 else (0, 255, 0), 2)
    thumbs.append(th)
    print(rows[-1], flush=True)
    time.sleep(max(0, interval - (time.time() - t0)))

(out / "scores.tsv").write_text("idx\tfile\tsharp\tbright\n" + "\n".join(rows) + "\n")
if thumbs:
    h = max(t.shape[0] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, 0) for t in thumbs]
    thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % 8)
    cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(thumbs[r:r + 8]) for r in range(0, len(thumbs), 8)]))
print("done", len(rows), "photos ->", out)
