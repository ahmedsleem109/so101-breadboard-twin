"""Gap: hole layouts vs the photo textures.
Breadboard: detect the holes in breadboard_top.png, fit the photo's column pitch/offset and row positions, warp the
texture so the terminal grid lands on the standard 2.54 mm grid, read rail rows + rail hole positions from the photo.
Uno: header rows are fixed by the shield standard (1.9" apart); warp the texture in y so the photo's pad rows land on
them (rows picked from the render, results/holes_arduino.jpg).
Out: assets/parts/layout.json, *_top.png corrected (originals kept as *_top_raw.png), results/fix_layouts.txt"""
import json, shutil
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]; A = ROOT / "assets/parts"
P = 2.54
parts = json.loads((A / "twin_parts.json").read_text())["parts"]
log = []

def raw(name):
    r = A / f"{name}_top_raw.png"
    if not r.exists():
        shutil.copy(A / f"{name}_top.png", r)
    return cv2.imread(str(r))

def warp(img, L, W, fx, fy):
    """new texture whose local (x', y') shows the raw texture at (fx(x'), fy(y')); png top = +y, left = -x."""
    H_, W_ = img.shape[:2]
    xs = (np.arange(W_) + 0.5) / W_ * L - L / 2; ys = W / 2 - (np.arange(H_) + 0.5) / H_ * W
    X, Y = np.meshgrid(xs, ys)
    mx = (fx(X, Y) + L / 2) / L * W_ - 0.5; my = (W / 2 - fy(X, Y)) / W * H_ - 0.5
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

# ---------------- breadboard
img = raw("breadboard"); L, W = [v * 1000 for v in parts["breadboard"]["size"][:2]]
H_, W_ = img.shape[:2]
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats((bh > 40).astype(np.uint8))
ok = (st[:, 4] >= 6) & (st[:, 4] <= 120) & (st[:, 2] <= 12) & (st[:, 3] <= 12)
ok[0] = False
x = (cen[ok, 0] + 0.5) / W_ * L - L / 2; y = W / 2 - (cen[ok, 1] + 0.5) / H_ * W
log.append(f"breadboard: {ok.sum()} hole blobs detected")
term = np.abs(y) < 16.5
a, b = 1.0, 0.0
for _ in range(5):                                    # x = a*k*P + b
    k = np.round((x[term] - b) / (a * P))
    a, b = np.linalg.lstsq(np.stack([k * P, np.ones_like(k)], 1), x[term], rcond=None)[0]
rows_std = np.array([3.81 + P * (4 - i) if i < 5 else -(3.81 + P * (i - 5)) for i in range(10)])  # photo: row A on top (+y)
c, d = 1.0, 0.0
for _ in range(5):                                    # y = c*y_std + d
    yt = y[term]; idx = np.argmin(np.abs((yt[:, None] - d) / c - rows_std[None]), 1)
    c, d = np.linalg.lstsq(np.stack([rows_std[idx], np.ones_like(yt)], 1), yt, rcond=None)[0]
k = np.round((x[term] - b) / (a * P)).astype(int)
cnt = {kk: (k == kk).sum() for kk in set(k)}
cols = sorted(kk for kk, v in cnt.items() if v >= 3)
log.append(f"  pitch in photo {a * P:.3f} mm (x scale {a:.4f}), x offset {b:.2f} mm; row scale {c:.4f}, y offset {d:.2f} mm")
log.append(f"  terminal columns found {len(cols)}: k {cols[0]}..{cols[-1]}")
k0 = -31   # photo ends checked by eye: first/last hole columns at -78.8 / +78.9 mm -> 63 centred columns (k -31..31)
log.append(f"  63 columns chosen: k {k0}..{k0 + 62} (holes per column min {min(cnt.get(k0 + i, 0) for i in range(63))})")
resid = np.abs(x[term] - (a * k * P + b)); log.append(f"  terminal x residual median {np.median(resid):.2f} mm")
# corrected coordinates of every blob
xc = (x - b) / a; yc = (y - d) / c
rail = np.abs(yc) > 16.5
ry = yc[rail]; rx = xc[rail]
centres = np.array([-22.2, -19.7, 19.7, 22.2])
for _ in range(10):
    idx = np.argmin(np.abs(ry[:, None] - centres[None]), 1)
    centres = np.array([np.median(ry[idx == i]) for i in range(4)])
log.append(f"  rail rows y (corrected) {np.round(centres, 2)}")
xs_all = np.sort(rx); groups = []
for v in xs_all:
    if groups and v - groups[-1][-1] < 1.0: groups[-1].append(v)
    else: groups.append([v])
det = np.array([float(np.median(gp)) for gp in groups if len(gp) >= 2])
ph = np.angle(np.exp(2j * np.pi * det / P).mean()) / (2 * np.pi) * P          # rail grid phase
idx = set(np.round((det - ph) / P).astype(int))
best = max(range(min(idx) - 10, max(idx) + 1), key=lambda s0: sum((s0 + g * 6 + i) in idx for g in range(10) for i in range(5)))
rail_x = [ph + (best + g * 6 + i) * P for g in range(10) for i in range(5)]
hit = sum((best + g * 6 + i) in idx for g in range(10) for i in range(5))
log.append(f"  rail: {len(det)} spots, phase {ph:.2f} mm; 10x5 pattern matches {hit}/50, x {rail_x[0]:.1f}..{rail_x[-1]:.1f}")
cv2.imwrite(str(A / "breadboard_top.png"), warp(img, L, W, lambda X, Y: a * X + b, lambda X, Y: c * Y + d))
# rail polarity from the photo: top (+y) side = outer '-' (blue line), inner '+'; bottom: inner '-', outer '+'
layout = {"breadboard": dict(col_x=[(k0 + i) * P / 1000 for i in range(63)], rows_y=list(rows_std / 1000),
                             rails={"T-": centres[3] / 1000, "T+": centres[2] / 1000, "B-": centres[1] / 1000, "B+": centres[0] / 1000},
                             printed_label="column - 2 (label 0 over column 2, 10 over 12; row A on top)",
                             rail_x=[v / 1000 for v in rail_x])}

# ---------------- Uno: pad rows in the photo at +22.0 / -21.2 mm (render 12.17 px/mm), standard +-24.13
img = raw("arduino"); La, Wa = [v * 1000 for v in parts["arduino"]["size"][:2]]
sy = (22.0 + 21.2) / 48.26; oy = 22.0 - sy * 24.13
SHEAR = 0.9   # mm: photo's bottom header labels sit ~0.9 mm right of the pins (ortho overlay), top row exact
cv2.imwrite(str(A / "arduino_top.png"), warp(img, La, Wa, lambda X, Y: X + SHEAR * (24.13 - Y) / 48.26, lambda X, Y: sy * Y + oy))
log.append(f"uno: texture y = {sy:.4f} * y_std + {oy:.2f} mm (photo pad rows 22.0 / -21.2 -> standard +-24.13)")
layout["uno"] = {"note": "Uno R3 drawing; bottom NC..VIN 1.2-1.9 in, A0..A5 2.1-2.6 in (checked vs photo labels)"}
(A / "layout.json").write_text(json.dumps(layout, indent=1))
(ROOT / "results/fix_layouts.txt").write_text("\n".join(log) + "\n"); print("\n".join(log))
