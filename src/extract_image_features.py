"""
Stage 2: Data Engineering - Parallel Computer Vision Feature Extraction
Processes all ~61,319 raw Bangkok CCTV images across 100 cameras on CPU.

Key techniques:
  - Filename metadata parsing (camera_id, exact timestamp)
  - Automated CCTV data quality screening (corrupted, blackout, frozen frames)
  - Per-camera, per-lighting-regime (Night / Morning / Midday / Evening) Median
    Background Modeling to isolate vehicles from static road/building scenery
  - Road Region-of-Interest (ROI) cropping to exclude sky & timestamp overlays
  - Extraction of vehicle occupancy (foreground ratio & intensity), delta edge
    density (vehicle clutter), luminance, contrast, saturation, and wet-road glare
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT_DIR / "cctv_images"
INTERIM_DIR = ROOT_DIR / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

IMG_W, IMG_H = 160, 120
# Road ROI excludes top 12% (sky/trees) and bottom 10% (camera timestamp bar)
ROI_Y0, ROI_Y1 = int(IMG_H * 0.12), int(IMG_H * 0.90)
ROI_X0, ROI_X1 = int(IMG_W * 0.04), int(IMG_W * 0.96)

TS_PATTERN = re.compile(r"(\d{8})_(\d{6})")


def _time_regime(hour: int) -> str:
    if 6 <= hour <= 10:
        return "morning"
    if 11 <= hour <= 15:
        return "midday"
    if 16 <= hour <= 19:
        return "evening"
    return "night"


def _compute_edge_energy(gray_roi: np.ndarray) -> float:
    dx = np.abs(np.diff(gray_roi, axis=1))
    dy = np.abs(np.diff(gray_roi, axis=0))
    return float(0.5 * (dx.mean() + dy.mean()))


def process_single_camera(cam_dir_str: str) -> list[dict[str, Any]]:
    """Process all images for one CCTV camera folder."""
    cam_dir = Path(cam_dir_str)
    cam_id = int(cam_dir.name)
    files = sorted([f for f in cam_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])

    parsed: list[dict[str, Any]] = []
    roi_arrays: list[np.ndarray | None] = []
    prev_gray_small: np.ndarray | None = None

    for fpath in files:
        m = TS_PATTERN.search(fpath.name)
        if not m:
            continue
        ts_str = f"{m.group(1)}_{m.group(2)}"
        rec: dict[str, Any] = {
            "camera_id": cam_id,
            "filename": fpath.name,
            "rel_path": f"cctv_images/{cam_id}/{fpath.name}",
            "timestamp_str": ts_str,
            "hour": int(m.group(2)[:2]),
            "file_size_bytes": fpath.stat().st_size,
            "is_corrupted": 0,
            "is_blackout": 0,
            "is_frozen": 0,
            "brightness_mean": np.nan,
            "brightness_std": np.nan,
            "saturation_mean": np.nan,
            "glare_ratio": np.nan,
            "edge_energy": np.nan,
            "frame_diff_prev": np.nan,
            "fg_ratio": np.nan,
            "fg_intensity": np.nan,
            "delta_edge_energy": np.nan,
        }

        if rec["file_size_bytes"] < 1500:
            rec["is_corrupted"] = 1
            parsed.append(rec)
            roi_arrays.append(None)
            continue

        try:
            with Image.open(fpath) as im:
                im_rgb = im.convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
                arr = np.asarray(im_rgb, dtype=np.float32)
        except Exception:
            rec["is_corrupted"] = 1
            parsed.append(rec)
            roi_arrays.append(None)
            continue

        roi = arr[ROI_Y0:ROI_Y1, ROI_X0:ROI_X1, :]
        gray = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]

        b_mean = float(gray.mean())
        b_std = float(gray.std())
        c_max = roi.max(axis=2)
        c_min = roi.min(axis=2)
        sat = np.where(c_max > 1.0, (c_max - c_min) / np.maximum(c_max, 1.0), 0.0)

        rec["brightness_mean"] = round(b_mean, 3)
        rec["brightness_std"] = round(b_std, 3)
        rec["saturation_mean"] = round(float(sat.mean()), 4)
        rec["glare_ratio"] = round(float((gray > 235.0).mean()), 5)
        rec["edge_energy"] = round(_compute_edge_energy(gray), 4)

        if b_mean < 14.0 or b_std < 7.0:
            rec["is_blackout"] = 1

        # Frozen-frame detection against immediately previous valid frame
        gray_small = gray[::4, ::4]
        if prev_gray_small is not None and rec["is_blackout"] == 0:
            fdiff = float(np.abs(gray_small - prev_gray_small).mean())
            rec["frame_diff_prev"] = round(fdiff, 4)
            if fdiff < 0.75:
                rec["is_frozen"] = 1
        if rec["is_blackout"] == 0:
            prev_gray_small = gray_small

        parsed.append(rec)
        if rec["is_blackout"] == 0:
            roi_arrays.append(roi)
        else:
            roi_arrays.append(None)

    # Build per-lighting-regime median background images (empty road estimate)
    regime_indices: dict[str, list[int]] = {"morning": [], "midday": [], "evening": [], "night": []}
    for idx, rec in enumerate(parsed):
        if roi_arrays[idx] is not None and rec["is_frozen"] == 0:
            regime_indices[_time_regime(rec["hour"])].append(idx)

    bg_models: dict[str, tuple[np.ndarray, float]] = {}
    for regime, idxs in regime_indices.items():
        if not idxs:
            continue
        # Sample up to 75 evenly spaced frames for fast, clean median estimation
        if len(idxs) > 75:
            step = max(1, len(idxs) // 75)
            sample_idxs = idxs[::step][:75]
        else:
            sample_idxs = idxs
        stack = np.stack([roi_arrays[i] for i in sample_idxs], axis=0)
        bg_rgb = np.median(stack, axis=0).astype(np.float32)
        bg_gray = 0.299 * bg_rgb[:, :, 0] + 0.587 * bg_rgb[:, :, 1] + 0.114 * bg_rgb[:, :, 2]
        bg_edge = _compute_edge_energy(bg_gray)
        bg_models[regime] = (bg_rgb, bg_edge)

    # Compute foreground vehicle occupancy & delta edge density for every valid frame
    for idx, rec in enumerate(parsed):
        roi = roi_arrays[idx]
        if roi is None:
            continue
        regime = _time_regime(rec["hour"])
        if regime not in bg_models:
            continue
        bg_rgb, bg_edge = bg_models[regime]
        diff = np.abs(roi - bg_rgb).mean(axis=2)
        thresh = max(18.0, min(32.0, 0.35 * rec["brightness_std"]))
        fg_ratio = float((diff > thresh).mean())
        fg_intensity = float(diff.mean())
        delta_edge = max(0.0, float(rec["edge_energy"] - bg_edge))

        rec["fg_ratio"] = round(fg_ratio, 5)
        rec["fg_intensity"] = round(fg_intensity, 4)
        rec["delta_edge_energy"] = round(delta_edge, 4)

    return parsed


def main() -> None:
    t0 = time.time()
    cam_dirs = sorted([d for d in IMAGES_DIR.iterdir() if d.is_dir()], key=lambda p: int(p.name))
    workers = max(1, min(os.cpu_count() or 4, 8))
    print(f"=== Stage 2: Extracting CV Features from {len(cam_dirs)} cameras using {workers} workers ===")

    all_rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_single_camera, str(d)): d.name for d in cam_dirs}
        for fut in as_completed(futures):
            cam_name = futures[fut]
            rows = fut.result()
            all_rows.extend(rows)
            done += 1
            if done % 10 == 0 or done == len(cam_dirs):
                elapsed = time.time() - t0
                print(f"  [{done:3d}/{len(cam_dirs)}] cameras processed ({len(all_rows):,} images, {elapsed:.1f}s)")

    df = pd.DataFrame(all_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp_str"], format="%Y%m%d_%H%M%S", errors="coerce")
    df.sort_values(["camera_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    out_csv = INTERIM_DIR / "cctv_raw_features.csv"
    df.to_csv(out_csv, index=False)

    elapsed = time.time() - t0
    stats = {
        "total_images": int(len(df)),
        "cameras": int(df["camera_id"].nunique()),
        "corrupted_images": int(df["is_corrupted"].sum()),
        "blackout_images": int(df["is_blackout"].sum()),
        "frozen_images": int(df["is_frozen"].sum()),
        "valid_images": int(((df["is_corrupted"] == 0) & (df["is_blackout"] == 0) & (df["is_frozen"] == 0)).sum()),
        "elapsed_seconds": round(elapsed, 2),
    }
    (INTERIM_DIR / "extraction_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("=== Stage 2 Complete ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
