#!/usr/bin/env python
# evaluate_poc.py — Multi-scenario POC evaluation script
"""
Tests the pipeline across LOW / MEDIUM / HIGH congestion scenarios
by injecting synthetic detection counts — no real video required.

Also supports running on a folder of images for batch evaluation.

Usage
-----
# Synthetic scenario test (no input needed)
python evaluate_poc.py --synthetic

# Batch evaluation on a folder of images
python evaluate_poc.py --folder /path/to/images --save

# Evaluate on AICity21 extracted frames folder
python evaluate_poc.py --folder /path/to/aicity_frames --save
"""

from __future__ import annotations
import argparse
import csv
import os
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO

import config
from lane_segmentation import Lane, build_lanes, assign_vehicles_to_lanes, draw_lane_overlays, draw_bounding_boxes
from density_estimator import estimate_density, LaneDensity
from signal_controller import compute_signal, print_decision, draw_signal_hud
from poc_pipeline import process_frame


# ── Synthetic scenario tests ───────────────────────────────────────────────────

def synthetic_scenario(
    name: str,
    vehicle_counts_per_lane: List[int],
) -> None:
    """
    Build a fake blank frame, inject vehicle counts manually,
    run through density + signal stages, and print the result.
    """
    print(f"\n{'='*55}")
    print(f"  SCENARIO: {name}")
    print(f"  Vehicle counts: {vehicle_counts_per_lane}")
    print(f"{'='*55}")

    # Validate count matches configured lanes
    n = len(config.LANE_BOUNDARIES)
    if len(vehicle_counts_per_lane) != n:
        # Pad or trim to match
        vehicle_counts_per_lane = (vehicle_counts_per_lane + [0] * n)[:n]

    # Build LaneDensity objects directly (skip detection step)
    from density_estimator import classify_density
    reports: List[LaneDensity] = []
    for i, count in enumerate(vehicle_counts_per_lane):
        name_lane = config.LANE_NAMES[i] if i < len(config.LANE_NAMES) else f"Lane {i+1}"
        reports.append(LaneDensity(
            lane_index    = i,
            lane_name     = name_lane,
            vehicle_count = count,
            density_level = classify_density(count),
        ))

    decision = compute_signal(reports)
    print_decision(decision)

    # Render a visualisation on a blank canvas
    frame_w, frame_h = 1280, 720
    canvas = np.full((frame_h, frame_w, 3), 40, dtype=np.uint8)

    # Draw grid lines as fake road markings
    for y in range(0, frame_h, 60):
        cv2.line(canvas, (0, y), (frame_w, y), (60, 60, 60), 1)

    lanes = build_lanes(frame_w, frame_h)

    # Inject fake vehicle positions for visualisation
    fake_detections = []
    for i, (lane, count) in enumerate(zip(lanes, vehicle_counts_per_lane)):
        lane_cx = (lane.x_start + lane.x_end) // 2
        for j in range(count):
            spacing = (lane.y_end - lane.y_start) // max(count + 1, 1)
            cy = lane.y_start + (j + 1) * spacing
            fake_detections.append({
                "x1": lane_cx - 30, "y1": cy - 20,
                "x2": lane_cx + 30, "y2": cy + 20,
                "conf": 0.85, "cls_id": 2, "cls_name": "car",
            })

    lanes = assign_vehicles_to_lanes(fake_detections, lanes)
    density_reports = estimate_density(lanes)
    signal_decision = compute_signal(density_reports)

    canvas = draw_lane_overlays(canvas, lanes)
    canvas = draw_bounding_boxes(canvas, lanes)
    canvas = draw_signal_hud(canvas, signal_decision)

    # Add scenario title
    cv2.putText(
        canvas, f"Scenario: {name}",
        (10, frame_h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # Save to output dir
    out_dir = Path(config.OUTPUT_DIR) / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.lower().replace(" ", "_").replace("/", "_")
    out_path  = out_dir / f"scenario_{safe_name}.jpg"
    cv2.imwrite(str(out_path), canvas)
    print(f"  [Saved] {out_path}")

    cv2.imshow(f"Scenario: {name}  (any key → next)", canvas)
    cv2.waitKey(0)


def run_all_synthetic_scenarios() -> None:
    """Run the three core POC scenarios plus edge cases."""
    scenarios = [
        # (name,                         vehicle counts per lane [L1,L2,L3,L4])
        ("LOW congestion — even",         [1, 2, 1, 2]),
        ("MEDIUM congestion — uneven",    [3, 7, 5, 4]),
        ("HIGH congestion — bottleneck",  [2, 12, 9, 3]),
        ("All lanes empty",               [0, 0, 0, 0]),
        ("Single lane critical",          [0, 0, 15, 0]),
        ("Near-equal medium lanes",       [6, 7, 6, 7]),
    ]

    # Ensure lane config matches 4-lane scenarios
    if len(config.LANE_BOUNDARIES) != 4:
        config.LANE_BOUNDARIES = [(i/4, (i+1)/4) for i in range(4)]
        config.LANE_NAMES      = [f"Lane {i+1}" for i in range(4)]

    for name, counts in scenarios:
        synthetic_scenario(name, counts)

    cv2.destroyAllWindows()
    print("\n[INFO] All synthetic scenarios completed.")


# ── Batch image evaluation ─────────────────────────────────────────────────────

def run_batch_folder(
    folder: str,
    model:  YOLO,
    save:   bool,
    extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp"),
) -> None:
    """
    Run the full pipeline on every image in a folder.
    Writes a CSV summary: filename, total_vehicles, priority_lane, green_duration.
    """
    folder_path = Path(folder)
    images = sorted([
        p for p in folder_path.iterdir()
        if p.suffix.lower() in extensions
    ])

    if not images:
        print(f"[WARN] No images found in {folder}")
        return

    print(f"[INFO] Batch evaluation: {len(images)} images in {folder}")

    out_dir = Path(config.OUTPUT_DIR) / "batch"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "results.csv"
    rows = []

    for i, img_path in enumerate(images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"  [SKIP] Cannot read {img_path.name}")
            continue

        annotated, info = process_frame(frame, model, frame_id=i, verbose=False)

        decision = info["decision"]
        rows.append({
            "filename":       img_path.name,
            "total_vehicles": info["total_vehicles"],
            "priority_lane":  decision.priority_lane,
            "green_sec":      decision.green_duration_sec,
            "yellow_sec":     decision.yellow_duration_sec,
        })

        if save:
            out_img = out_dir / (img_path.stem + "_lanevision.jpg")
            cv2.imwrite(str(out_img), annotated)

        if (i + 1) % 10 == 0 or (i + 1) == len(images):
            print(f"  [{i+1}/{len(images)}]  {img_path.name}  "
                  f"total={info['total_vehicles']}  "
                  f"priority={decision.priority_lane}")

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["filename", "total_vehicles", "priority_lane", "green_sec", "yellow_sec"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[INFO] Results saved to {csv_path}")
    print(f"[INFO] Annotated images in {out_dir}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="LaneVision POC Evaluation")
    p.add_argument("--synthetic", action="store_true",
                   help="Run synthetic scenario tests")
    p.add_argument("--folder", default=None,
                   help="Path to folder of images for batch evaluation")
    p.add_argument("--weights", default=config.MODEL_WEIGHTS,
                   help="YOLO weights (.pt)")
    p.add_argument("--save", action="store_true",
                   help="Save annotated images to output dir")
    args = p.parse_args()

    if args.synthetic:
        run_all_synthetic_scenarios()
    elif args.folder:
        print(f"[INFO] Loading model: {args.weights}")
        model = YOLO(args.weights)
        run_batch_folder(args.folder, model, save=args.save)
    else:
        p.print_help()


if __name__ == "__main__":
    main()