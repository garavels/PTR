"""
generate_corrupted_nuscenes.py
-------------------------------
Generates safe-OOD (weather-corrupted) nuScenes camera frames for the
directional tail-risk experiment.

Only KEY CAMERA FRAMES are processed (2,424 out of 14,008 total entries).
Key frames are the annotated, one-per-sample frames — sweeps are discarded.

Corruptions applied (physics-grounded, semantically preserving):
  - fog   (Koschmieder atmospheric scattering)  severity 2 and 3
  - rain  (directional streak overlay)           severity 2 and 3

Gaussian/impulse/uniform noise are intentionally excluded — they model
broken sensors, not weather. Including them would pollute the
"safe OOD = weather" claim.

Dependencies: numpy, scipy, Pillow  (all in the project env)

Usage:
  python plan3_directional_risk/generate_corrupted_nuscenes.py

Output:
  data/nuscenes_corrupted/fog_2/samples/CAM_*/...
  data/nuscenes_corrupted/fog_3/samples/CAM_*/...
  data/nuscenes_corrupted/rain_2/samples/CAM_*/...
  data/nuscenes_corrupted/rain_3/samples/CAM_*/...
  plan3_directional_risk/cache/manifests/
      nuscenes_clean.txt
      nuscenes_fog_2.txt
      nuscenes_fog_3.txt
      nuscenes_rain_2.txt
      nuscenes_rain_3.txt
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

# ── paths ────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
NUSCENES_ROOT = REPO_ROOT / "data" / "nuscenes"
CORRUPTED_ROOT = REPO_ROOT / "data" / "nuscenes_corrupted"
MANIFEST_DIR = REPO_ROOT / "plan3_directional_risk" / "cache" / "manifests"

SAMPLE_DATA_JSON = NUSCENES_ROOT / "v1.0-mini" / "sample_data.json"


# ── corruption implementations ───────────────────────────────────────────────

def add_fog(img_np: np.ndarray, severity: int) -> np.ndarray:
    """
    Koschmieder's law:  I = I₀ · t + A · (1 - t)
    where t = transmission (lower = more fog), A = atmospheric light.

    Also adds mild Gaussian blur (depth-of-field collapses in dense fog).
    Severity 1–5; we target 2–3 for 'safe OOD'.
    """
    transmission = [0.88, 0.72, 0.55, 0.38, 0.22][severity - 1]
    blur_sigma   = [0.3,  0.7,  1.2,  1.8,  2.5 ][severity - 1]

    # atmospheric light: slightly warm white (typical overcast sky)
    A = np.array([245, 245, 248], dtype=np.float32)

    img_f = img_np.astype(np.float32)

    # optional pre-blur (mimics soft edges in thick fog)
    if blur_sigma > 0.5:
        img_f = np.stack([
            gaussian_filter(img_f[:, :, c], sigma=blur_sigma)
            for c in range(3)
        ], axis=2)

    fogged = img_f * transmission + A * (1.0 - transmission)
    return np.clip(fogged, 0, 255).astype(np.uint8)


def add_rain(img_np: np.ndarray, severity: int) -> np.ndarray:
    """
    Rain model:
    1. Slight grey desaturation (overcast sky, wet road reflections).
    2. Vertical-ish rain streaks via motion-blurred noise mask.
    3. Brightness reduction (light absorption by water droplets).
    """
    n_drops       = [300,  600,  1000, 1500, 2500][severity - 1]
    gray_blend    = [0.10, 0.18, 0.26, 0.34, 0.42][severity - 1]
    brightness    = [0.95, 0.90, 0.84, 0.78, 0.72][severity - 1]
    streak_length = [12,   16,   22,   28,   36  ][severity - 1]

    h, w = img_np.shape[:2]
    rng = np.random.default_rng(seed=42 + severity)

    # Step 1 — grey desaturation
    rain_img = img_np.astype(np.float32)
    rain_img = rain_img * (1.0 - gray_blend) + np.full_like(rain_img, 110) * gray_blend

    # Step 2 — streak mask: random bright points, motion-blurred downward
    streak_mask = np.zeros((h, w), dtype=np.float32)
    xs = rng.integers(0, w, size=n_drops)
    ys = rng.integers(0, h, size=n_drops)
    intensities = rng.uniform(0.6, 1.0, size=n_drops)
    streak_mask[ys, xs] = intensities

    # vertical motion blur (simulate rain falling mostly downward)
    kernel = np.zeros((streak_length, 1), dtype=np.float32)
    kernel[:, 0] = 1.0 / streak_length
    from scipy.ndimage import convolve
    streak_mask = convolve(streak_mask, kernel)
    streak_mask = np.clip(streak_mask * 3.0, 0.0, 1.0)  # amplify for visibility

    # composite: rain streaks are light blue-white
    streak_color = np.array([200, 210, 230], dtype=np.float32)
    for c in range(3):
        rain_img[:, :, c] = (
            rain_img[:, :, c] * (1.0 - streak_mask * 0.5)
            + streak_color[c] * streak_mask * 0.5
        )

    # Step 3 — brightness reduction
    rain_img = rain_img * brightness

    return np.clip(rain_img, 0, 255).astype(np.uint8)


CORRUPTION_FNS = {
    "fog_2":  lambda img: add_fog(img, severity=2),
    "fog_3":  lambda img: add_fog(img, severity=3),
    "rain_2": lambda img: add_rain(img, severity=2),
    "rain_3": lambda img: add_rain(img, severity=3),
}


# ── main ─────────────────────────────────────────────────────────────────────

def enumerate_key_camera_frames() -> list[dict]:
    """Return sample_data entries for key-frame camera images only."""
    with open(SAMPLE_DATA_JSON) as f:
        sample_data = json.load(f)

    key_cam = [
        sd for sd in sample_data
        if sd["fileformat"] == "jpg" and sd["is_key_frame"]
    ]
    print(f"Key camera frames found: {len(key_cam)}")
    return key_cam


def process_corruption(
    key_cam_entries: list[dict],
    corruption_name: str,
    corrupt_fn,
    dry_run: bool = False,
) -> list[str]:
    """
    Apply corrupt_fn to each frame, write output, return list of output paths.
    """
    out_root = CORRUPTED_ROOT / corruption_name
    out_paths = []

    for i, sd in enumerate(key_cam_entries):
        src = NUSCENES_ROOT / sd["filename"]
        dst = out_root / sd["filename"]

        out_paths.append(str(dst))

        if dry_run:
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue  # skip already-processed frames on reruns

        img = np.array(Image.open(src).convert("RGB"))
        img_corrupted = corrupt_fn(img)
        Image.fromarray(img_corrupted).save(dst, quality=92)

        if (i + 1) % 200 == 0:
            print(f"  [{corruption_name}] {i + 1}/{len(key_cam_entries)}")

    return out_paths


def write_manifest(name: str, paths: list[str]) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / f"{name}.txt"
    out.write_text("\n".join(paths) + "\n")
    print(f"Manifest written: {out}  ({len(paths)} entries)")


def main(dry_run: bool = False) -> None:
    if not SAMPLE_DATA_JSON.exists():
        sys.exit(f"nuScenes not found at {NUSCENES_ROOT}. "
                 "Extract v1.0-mini.tgz first.")

    key_cam = enumerate_key_camera_frames()

    # clean manifest
    clean_paths = [str(NUSCENES_ROOT / sd["filename"]) for sd in key_cam]
    write_manifest("nuscenes_clean", clean_paths)

    # corrupted variants
    for cname, cfn in CORRUPTION_FNS.items():
        print(f"\nProcessing: {cname} …")
        if not dry_run:
            out_paths = process_corruption(key_cam, cname, cfn, dry_run=False)
        else:
            out_paths = process_corruption(key_cam, cname, cfn, dry_run=True)
        write_manifest(f"nuscenes_{cname}", out_paths)

    print("\nDone.")
    print(f"Clean frames:    {len(clean_paths)}")
    print(f"Corrupted sets:  {len(CORRUPTION_FNS)}  ×  {len(clean_paths)} frames")
    print(f"Total safe-OOD:  {len(CORRUPTION_FNS) * len(clean_paths)}")
    print(f"\nOutput root: {CORRUPTED_ROOT}")
    print(f"Manifests:   {MANIFEST_DIR}")


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    if dry_run:
        print("DRY RUN — manifests only, no image writes.")
    main(dry_run=dry_run)
