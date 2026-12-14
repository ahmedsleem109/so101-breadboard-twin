"""P1a: camera poses for the desk scan (COLMAP via pycolmap-cuda12).

Inputs : capture/v_sel/*.jpg (video frames, 1080x1920) + capture/r1_high/*.jpg (50 MP photos)
Outputs: out/sfm/images/{v,pl,pp,...}/   images fed to COLMAP (photos downscaled to 2000 px)
         out/sfm/sparse/0/               model (OPENCV cameras, one per folder)
         out/sfm/undist/                 undistorted PINHOLE images + sparse model for gsplat
Run    : scripts/guarded.sh scripts/sfm.py
"""
import shutil
import sys
import time
from pathlib import Path

import cv2
import pycolmap

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / "capture"
OUT = ROOT / "out" / "sfm"
IMG = OUT / "images"
DB = OUT / "database.db"
PHOTO_LONG = 2000


def prep_images():
    if IMG.exists():
        shutil.rmtree(IMG)
    (IMG / "v").mkdir(parents=True)
    for f in sorted((CAP / "v_sel").glob("*.jpg")):
        (IMG / "v" / f.name).symlink_to(f)
    # Photos: cv2.imread applies EXIF rotation; one folder per final size so each
    # folder gets its own camera (portrait vs landscape share a lens, not a K).
    for f in sorted((CAP / "r1_high").glob("*.jpg")):
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        s = PHOTO_LONG / max(h, w)
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        sub = "pp" if h > w else "pl"
        if abs(max(h, w) / min(h, w) - 8160 / 4592) > 0.02:
            sub = f"px_{w}x{h}"  # odd aspect (crop/thumbnail) -> own camera
        (IMG / sub).mkdir(exist_ok=True)
        cv2.imwrite(str(IMG / sub / f"p_{f.name}"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    for d in IMG.iterdir():
        n = len(list(d.iterdir()))
        print(f"  {d.name}: {n} images", flush=True)
        if n < 3:
            print(f"  drop folder {d.name} (too few for its own camera)")
            shutil.rmtree(d)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("prep images", flush=True)
    prep_images()
    DB.unlink(missing_ok=True)

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = 2000
    ext.sift.max_num_features = 8192
    print("extract", flush=True)
    pycolmap.extract_features(DB, IMG, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                              reader_options=reader, extraction_options=ext,
                              device=pycolmap.Device.cuda)
    print(f"  {time.time()-t0:.0f}s; match exhaustive", flush=True)
    pycolmap.match_exhaustive(DB, device=pycolmap.Device.cuda)
    print(f"  {time.time()-t0:.0f}s; incremental mapping", flush=True)
    sp = OUT / "sparse"
    if sp.exists():
        shutil.rmtree(sp)
    sp.mkdir()
    recs = pycolmap.incremental_mapping(DB, IMG, sp)
    if not recs:
        sys.exit("mapping failed: no model")
    for i, r in recs.items():
        print(f"  model {i}: {r.num_reg_images()} images, {r.num_points3D()} pts, "
              f"reproj {r.compute_mean_reprojection_error():.3f} px", flush=True)
    best = max(recs, key=lambda i: recs[i].num_reg_images())
    n_total = sum(1 for _ in IMG.rglob("*.jpg"))
    print(f"best model {best}: {recs[best].num_reg_images()}/{n_total} registered", flush=True)
    for cid, cam in recs[best].cameras.items():
        print(f"  cam {cid}: {cam.model} {cam.width}x{cam.height} {[round(x,3) for x in cam.params]}")
    und = OUT / "undist"
    if und.exists():
        shutil.rmtree(und)
    pycolmap.undistort_images(und, sp / str(best), IMG)
    print(f"done {time.time()-t0:.0f}s -> {und}", flush=True)


if __name__ == "__main__":
    main()
