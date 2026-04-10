#!/usr/bin/env python
# poc_pipeline.py — LaneVision POC: main entry point
"""
Usage
-----
# Run on an image
python poc_pipeline.py --source traffic.jpg

# Run on a video
python poc_pipeline.py --source Short.mp4

# Run on the AICity21 videos (point to any extracted .mp4)
python poc_pipeline.py --source /path/to/aicity_video.mp4 --lanes 3

# Override number of lanes at runtime (overrides config.py)
python poc_pipeline.py --source Short.mp4 --lanes 2

# Use your Roboflow-trained custom weights
python poc_pipeline.py --source Short.mp4 --weights best.pt

# Save annotated output
python poc_pipeline.py --source Short.mp4 --save

Pipeline
--------
  Camera/File → YOLO detection → Lane assignment
      → Density estimation → Signal decision → Annotated output
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO

import config
from lane_segmentation import (
    build_lanes, assign_vehicles_to_lanes,
    draw_lane_overlays, draw_bounding_boxes,
)
from density_estimator import estimate_density, density_summary
from signal_controller import compute_signal, draw_signal_hud, print_decision


# ── COCO class name lookup (used when running pretrained yolov8n) ──────────────
COCO_NAMES = {
    0:"person", 1:"bicycle", 2:"car", 3:"motorcycle", 4:"airplane",
    5:"bus", 6:"train", 7:"truck", 8:"boat", 9:"traffic light",
    10:"fire hydrant", 11:"stop sign", 12:"parking meter", 13:"bench",
}


# ── Detection helpers ──────────────────────────────────────────────────────────

def run_yolo(model: YOLO, frame: np.ndarray) -> List[dict]:
    """
    Run YOLOv8 inference on a single frame.

    Returns
    -------
    list[dict]  one dict per detection with keys:
        x1, y1, x2, y2  (int pixels)
        conf             (float)
        cls_id           (int)
        cls_name         (str)
    """
    results = model.predict(
        source=frame,
        conf=config.CONFIDENCE,
        iou=config.IOU_THRESHOLD,
        verbose=False,
    )
    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in config.VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf":     float(box.conf[0]),
                "cls_id":   cls_id,
                "cls_name": COCO_NAMES.get(cls_id, str(cls_id)),
            })
    return detections


# ── Per-frame processing ───────────────────────────────────────────────────────

def process_frame(
    frame:    np.ndarray,
    model:    YOLO,
    frame_id: int = 0,
    verbose:  bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Full pipeline for a single frame.

    Returns
    -------
    annotated_frame : np.ndarray
    info            : dict  (summary for logging / evaluation)
    """
    h, w = frame.shape[:2]

    # 1. Build lane zones
    lanes = build_lanes(w, h)

    # 2. Detect vehicles
    detections = run_yolo(model, frame)

    # 3. Assign detections to lanes
    lanes = assign_vehicles_to_lanes(detections, lanes)

    # 4. Estimate density
    density_reports = estimate_density(lanes)

    # 5. Decide signal
    decision = compute_signal(density_reports)

    # 6. Annotate frame
    annotated = draw_lane_overlays(frame.copy(), lanes)
    annotated = draw_bounding_boxes(annotated, lanes)
    annotated = draw_signal_hud(annotated, decision)

    if verbose:
        print_decision(decision, frame_id)

    summary = density_summary(density_reports)
    summary["frame_id"] = frame_id
    summary["decision"] = decision

    return annotated, summary


# ── Image pipeline ─────────────────────────────────────────────────────────────

def run_on_image(source: str, model: YOLO, save: bool) -> None:
    frame = cv2.imread(source)
    if frame is None:
        sys.exit(f"[ERROR] Cannot read image: {source}")

    print(f"[INFO] Processing image: {source}  ({frame.shape[1]}x{frame.shape[0]})")
    annotated, info = process_frame(frame, model, frame_id=0, verbose=True)

    if save:
        out_dir = Path(config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (Path(source).stem + "_lanevision.jpg")
        cv2.imwrite(str(out_path), annotated)
        print(f"[INFO] Saved: {out_path}")

    # Show preview (press any key to close)
    cv2.imshow("LaneVision POC", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Video pipeline ─────────────────────────────────────────────────────────────

def run_on_video(source: str, model: YOLO, save: bool) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {source}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {source}")
    print(f"       {width}x{height} @ {fps:.1f} fps  |  {total} frames")

    writer = None
    if save:
        out_dir = Path(config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (Path(source).stem + "_lanevision.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        print(f"[INFO] Saving output to: {out_path}")

    frame_id   = 0
    t_start    = time.time()
    skip       = config.VIDEO_SAMPLE_RATE

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1

        # Optionally skip frames
        if (frame_id % skip) != 0:
            if writer:
                writer.write(frame)   # write unmodified skipped frames
            continue

        annotated, info = process_frame(
            frame, model, frame_id,
            verbose=(frame_id % 30 == 0),   # print every 30 processed frames
        )

        if writer:
            writer.write(annotated)

        cv2.imshow("LaneVision POC  (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Interrupted by user.")
            break

    elapsed = time.time() - t_start
    print(f"\n[INFO] Done. {frame_id} frames in {elapsed:.1f}s ({frame_id/elapsed:.1f} fps effective)")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LaneVision POC — Lane-aware traffic signal optimisation"
    )
    p.add_argument("--source",  required=True, help="Path to image or video file")
    p.add_argument("--weights", default=config.MODEL_WEIGHTS, help="YOLO weights (.pt)")
    p.add_argument("--lanes",   type=int, default=None,
                   help="Number of equal lanes (overrides config.LANE_BOUNDARIES)")
    p.add_argument("--conf",    type=float, default=config.CONFIDENCE,
                   help="Detection confidence threshold")
    p.add_argument("--save",    action="store_true", help="Save annotated output")
    p.add_argument("--no-display", action="store_true", help="Suppress preview window")
    return p.parse_args()


def apply_runtime_overrides(args: argparse.Namespace) -> None:
    """Apply CLI overrides to config (avoids touching config.py on disk)."""
    config.CONFIDENCE = args.conf
    config.MODEL_WEIGHTS = args.weights

    if args.lanes:
        # Generate N equal vertical lanes
        n = args.lanes
        config.LANE_BOUNDARIES = [(i / n, (i + 1) / n) for i in range(n)]
        config.LANE_NAMES = [f"Lane {i + 1}" for i in range(n)]
        print(f"[INFO] Lane override: {n} equal vertical lanes")

    if args.no_display:
        # Monkey-patch cv2.imshow to no-op
        cv2.imshow = lambda *a, **kw: None
        cv2.waitKey = lambda *a, **kw: -1


def main() -> None:
    args = parse_args()
    apply_runtime_overrides(args)

    print(f"[INFO] Loading model: {config.MODEL_WEIGHTS}")
    model = YOLO(config.MODEL_WEIGHTS)

    source = args.source
    ext    = Path(source).suffix.lower()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}

    if ext in image_exts:
        run_on_image(source, model, save=args.save)
    elif ext in video_exts:
        run_on_video(source, model, save=args.save)
    else:
        sys.exit(f"[ERROR] Unsupported file type: {ext}")


if __name__ == "__main__":
    main()