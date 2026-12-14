"""P6: alpha-over the Blender sim layer (p6_blender.py --plate) onto the splat plate (p6_plate.py).

  .venv/bin/python scripts/p6_comp.py results/p6/plate/sim.png results/p6/plate/comp.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plate = cv2.imread(str(ROOT / "results/p6/plate/plate.png")).astype(np.float32) / 255
sim = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
a = sim[..., 3:]
out = sim[..., :3] * a + plate * (1 - a)               # shadow-catcher pixels: black rgb, alpha = shadow
cv2.imwrite(sys.argv[2], (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
print("comp ->", sys.argv[2])
