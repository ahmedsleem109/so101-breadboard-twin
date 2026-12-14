"""P1d: digital cleanup of the scan frames (user decision 12-12).

Per undistorted COLMAP image:
  1. Grounding DINO (text prompts) -> boxes per item, SAM2 -> masks per item.
  2. Vote: COLMAP 3D points seen inside a part mask get that part's label
     (CAD placement reference: arduino / breadboard / sensor / laptop).
  3. LaMa inpaints the union of "remove" masks (minus the laptop, which stays),
     at half res; only the masked pixels are pasted back into the full-res frame.

Out: out/clean/labels/<name>.png (label index per pixel), out/clean/images/<name>
     (inpainted, same names -> train_splat.py --images), out/clean/votes.npz,
     out/clean/sheet.jpg (before/after preview).
Run : scripts/guarded.sh scripts/clean_masks.py [--limit N] [--every K] [--no-inpaint]
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
UND = ROOT / "out/sfm/undist"
OUT = ROOT / "out/clean"
# label id -> (name, DINO prompt, remove?)
ITEMS = [
    (1, "arduino", "arduino board", True),
    (2, "breadboard", "white breadboard", True),
    (3, "sensor", "ultrasonic sensor", True),
    (4, "wire", "jumper wire", True),
    (5, "usb", "blue usb cable", True),
    (6, "stand", "laptop stand", True),
    (7, "keys", "keys", True),
    (8, "bottle", "green bottle", True),
    (9, "mouse", "computer mouse", True),
    (10, "cable", "black cable", True),
    (11, "laptop", "laptop", False),
]
PROMPT_RM = ". ".join(p for _, _, p, r in ITEMS if r) + "."
LAPTOP, STAND, THIN = 11, 6, 21  # THIN: strokes narrower than this (px) count as wire


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-6)


def label_of(text):
    best = None
    for i, _, p, _ in ITEMS:  # longest prompt contained in DINO's phrase wins
        if p in text or text in p:
            if best is None or len(p) > len(best[1]):
                best = (i, p)
    return best[0] if best else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--box", type=float, default=0.25)
    ap.add_argument("--text", type=float, default=0.20)
    ap.add_argument("--no-inpaint", action="store_true")
    a = ap.parse_args()
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    dev = "cuda"
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base").to(dev).eval()
    sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                                        str(ROOT / "models/sam2.1_hiera_large.pt"), device=dev))
    lama = None
    if not a.no_inpaint:
        os.environ["LAMA_MODEL"] = str(ROOT / "models/big-lama.pt")
        from simple_lama_inpainting import SimpleLama
        lama = SimpleLama()

    rec = pycolmap.Reconstruction(UND / "sparse")
    ims = sorted(rec.images.values(), key=lambda i: i.name)[:: a.every]
    if a.limit:
        ims = ims[: a.limit]
    votes = defaultdict(lambda: np.zeros(len(ITEMS) + 1, np.int32))
    keep = {i for i, _, _, r in ITEMS if not r}
    sheet = []
    for k, im in enumerate(ims):
        bgr = cv2.imread(str(UND / "images" / im.name))
        H, W = bgr.shape[:2]
        rgb = Image.fromarray(bgr[:, :, ::-1])
        def detect(text):
            with torch.no_grad():
                inp = proc(images=rgb, text=text, return_tensors="pt").to(dev)
                r = proc.post_process_grounded_object_detection(
                    dino(**inp), inp.input_ids, box_threshold=a.box,
                    text_threshold=a.text, target_sizes=[(H, W)])[0]
            return list(zip(r["boxes"].cpu().numpy(), r["labels"]))

        # laptop alone: in the joint prompt "laptop stand" swallows it
        lap = [b for b, _ in detect("laptop.")]
        boxes, labs = [], []
        for b, t in detect(PROMPT_RM):
            lid = label_of(t)
            area = (b[2] - b[0]) * (b[3] - b[1]) / (H * W)
            if lid == LAPTOP or not lid or area >= 0.4:
                continue
            if lid == STAND and any(iou(b, l) > 0.5 for l in lap):
                continue  # the laptop itself detected as "laptop stand"
            boxes.append(b)
            labs.append(lid)
        # a "laptop" box on the breadboard/Arduino would protect it: drop small or overlapping ones
        lap = [l for l in lap if (l[2] - l[0]) * (l[3] - l[1]) / (H * W) > 0.08
               and not any(iou(l, b) > 0.3 for b, t in zip(boxes, labs) if t in (1, 2, 3))]
        boxes += lap
        labs += [LAPTOP] * len(lap)
        lab = np.zeros((H, W), np.uint8)
        if boxes:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sam.set_image(np.ascontiguousarray(bgr[:, :, ::-1]))
                m, _, _ = sam.predict(box=np.array(boxes), multimask_output=False)
            m = m.reshape(len(boxes), H, W) > 0.5
            # paint big masks first so small parts (wires, sensor) stay on top
            for j in np.argsort([-x.sum() for x in m]):
                if labs[j] != LAPTOP:
                    lab[m[j]] = labs[j]
            # thin non-desk strokes (wires/cables SAM misses) inside part boxes
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            desk = (hsv[..., 0] >= 3) & (hsv[..., 0] <= 25) & (hsv[..., 1] > 80) & (hsv[..., 2] > 60)
            nd = (~desk).astype(np.uint8)
            thin = nd & (1 - cv2.morphologyEx(nd, cv2.MORPH_OPEN, np.ones((THIN, THIN), np.uint8)))
            inbox = np.zeros((H, W), bool)
            for b, l in zip(boxes, labs):
                if l in (1, 2, 3, 4, 5, 10):
                    x0, y0, x1, y1 = b.astype(int)
                    pw, ph = (x1 - x0) // 10, (y1 - y0) // 10
                    inbox[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw] = True
            lab[(thin > 0) & inbox & (lab == 0)] = 4
            for j in range(len(boxes)):  # laptop always last = kept
                if labs[j] == LAPTOP:
                    lab[m[j]] = LAPTOP
        # 3D point votes (undistorted coords match the label image)
        for p in im.points2D:
            if p.has_point3D():
                x, y = int(p.xy[0]), int(p.xy[1])
                if 0 <= x < W and 0 <= y < H:
                    votes[p.point3D_id][lab[y, x]] += 1
        out_l = OUT / "labels" / (im.name + ".png")
        out_l.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_l), lab)
        rm = np.isin(lab, [i for i, _, _, r in ITEMS if r]).astype(np.uint8)
        rm = cv2.dilate(rm, np.ones((41, 41), np.uint8))
        # cast shadows: darker-than-desk pixels in a band around the holes
        v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
        vd = np.median(v[(lab == 0) & (rm == 0)]) if ((lab == 0) & (rm == 0)).any() else 128
        near = cv2.dilate(rm, np.ones((81, 81), np.uint8)) > 0
        rm[near & (v < 0.7 * vd) & ~np.isin(lab, list(keep))] = 1
        rm = cv2.morphologyEx(rm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cs, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rm = cv2.drawContours(np.zeros_like(rm), cs, -1, 1, -1)  # no unmasked islands
        rm[np.isin(lab, list(keep))] = 0
        clean = bgr
        if lama is not None and rm.any():
            hs, ws = H // 2, W // 2
            small = cv2.resize(bgr, (ws, hs), interpolation=cv2.INTER_AREA)
            ms = cv2.resize(rm * 255, (ws, hs), interpolation=cv2.INTER_NEAREST)
            fill = np.array(lama(Image.fromarray(small[:, :, ::-1]), Image.fromarray(ms)))
            fill = cv2.resize(fill[:hs, :ws, ::-1], (W, H), interpolation=cv2.INTER_CUBIC)
            clean = bgr.copy()
            clean[rm > 0] = fill[rm > 0]
        out_i = OUT / "images" / im.name
        out_i.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_i), clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if k % max(1, len(ims) // 6) == 0 and len(sheet) < 6:
            ov = bgr.copy()
            ov[rm > 0] = (0.5 * ov[rm > 0] + [0, 0, 127]).astype(np.uint8)
            row = np.hstack([cv2.resize(x, (640, int(640 * H / W))) for x in (ov, clean)])
            sheet.append(row)
        found = sorted({ITEMS[i - 1][1] for i in labs})
        print(f"[{k + 1}/{len(ims)}] {im.name} rm={rm.mean():.3f} {found}", flush=True)

    ids = np.array(list(votes.keys()))
    V = np.stack([votes[i] for i in ids]) if len(ids) else np.zeros((0, len(ITEMS) + 1))
    np.savez(OUT / "votes.npz", ids=ids, V=V, names=["bg"] + [n for _, n, _, _ in ITEMS])
    if sheet:
        w = max(r.shape[1] for r in sheet)
        cv2.imwrite(str(OUT / "sheet.jpg"), np.vstack([r[:, :w] for r in sheet if r.shape[1] == w]))
    print("done", len(ims), "images;", (V[:, 1:].max(1) >= 3).sum() if len(V) else 0,
          "labelled 3D points")


if __name__ == "__main__":
    main()
