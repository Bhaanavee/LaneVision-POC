# LaneVision POC

Lane-Aware Predictive Traffic Optimization — Proof of Concept  
Built on YOLOv8 + region-based lane segmentation + rule-based signal control.

---

## File Structure

```
lanevision_poc/
├── config.py              ← All tunable parameters (edit this first)
├── lane_segmentation.py   ← Frame → lane zones + vehicle assignment
├── density_estimator.py   ← Vehicle count → LOW/MEDIUM/HIGH density
├── signal_controller.py   ← Density → GREEN/YELLOW/RED decision + HUD
├── poc_pipeline.py        ← Main runner (image & video)
└── evaluate_poc.py        ← Scenario tests + batch image evaluation
```

---

## Setup

```bash
pip install ultralytics opencv-python numpy
```

YOLOv8 weights download automatically on first run (`yolov8n.pt`).  
To use your Roboflow-trained weights, drop `best.pt` in the same folder.

---

## Quick Start

### Run on a single video (e.g. from AICity21 or Short.mp4)
```bash
python poc_pipeline.py --source Short.mp4
```

### Run on an image
```bash
python poc_pipeline.py --source traffic.jpg
```

### Use your custom-trained Roboflow weights
```bash
python poc_pipeline.py --source Short.mp4 --weights best.pt
```

### Override number of lanes at runtime
```bash
python poc_pipeline.py --source Short.mp4 --lanes 3
```

### Save annotated output
```bash
python poc_pipeline.py --source Short.mp4 --save
```
Output goes to `runs/lanevision/`.

---

## Evaluation

### Synthetic scenario tests (no video needed — great for demo)
```bash
python evaluate_poc.py --synthetic
```
Runs 6 scenarios: LOW/MEDIUM/HIGH congestion, all-empty, single-lane critical, near-equal lanes.  
Press any key to advance between scenarios. Saves images to `runs/lanevision/scenarios/`.

### Batch evaluation on a folder of images
```bash
python evaluate_poc.py --folder /path/to/images --save
```
Processes every image, prints per-image summary, writes `results.csv`.

### Evaluate on AICity21 frames
Extract frames from any AICity21 video first:
```bash
python -c "
import cv2, os
cap = cv2.VideoCapture('aicity_video.mp4')
os.makedirs('frames', exist_ok=True)
i = 0
while True:
    ret, f = cap.read()
    if not ret: break
    if i % 30 == 0:  # 1 frame per second at 30fps
        cv2.imwrite(f'frames/frame_{i:05d}.jpg', f)
    i += 1
cap.release()
print(f'Extracted {i//30} frames')
"
python evaluate_poc.py --folder frames --save
```

---

## Configuration

All parameters live in `config.py`. Key ones:

| Parameter | Default | Description |
|---|---|---|
| `MODEL_WEIGHTS` | `yolov8n.pt` | Swap for `best.pt` after Roboflow training |
| `CONFIDENCE` | `0.25` | Lower = more detections, more noise |
| `VEHICLE_CLASSES` | `[2,3,5,7]` | Car, motorcycle, bus, truck (COCO IDs) |
| `LANE_BOUNDARIES` | 4 equal lanes | Fractional x-boundaries per lane |
| `ROI_Y_START` | `0.35` | Ignore top 35% of frame (sky) |
| `DENSITY_LOW_MAX` | `3` | 0–3 vehicles → LOW |
| `DENSITY_MEDIUM_MAX` | `8` | 4–8 vehicles → MEDIUM, 9+ → HIGH |
| `GREEN_LOW/MEDIUM/HIGH` | `20/35/55s` | Green phase duration per density level |
| `YELLOW_BUFFER` | `4s` | Fixed yellow phase before transition |
| `VIDEO_SAMPLE_RATE` | `1` | Process every Nth frame (1 = all frames) |

---

## Pipeline Summary

```
Input (image/video)
        ↓
  YOLOv8 detection
  (bounding boxes + class IDs)
        ↓
  Lane segmentation
  (region-based, no annotation needed)
        ↓
  Vehicle → lane assignment
  (bounding box centre → lane zone)
        ↓
  Density estimation per lane
  (count → LOW / MEDIUM / HIGH)
        ↓
  Signal decision
  (highest density → GREEN, others → RED, + YELLOW buffer)
        ↓
  Annotated output
  (lane overlays + bboxes + signal HUD)
```

---

## Using the Roboflow Dataset

1. Download your dataset from Roboflow in **YOLOv8 format**
2. Train: `yolo detect train data=data.yaml model=yolov8n.pt epochs=50`
3. Find weights at `runs/detect/train/weights/best.pt`
4. Run: `python poc_pipeline.py --source video.mp4 --weights best.pt`

Custom class IDs from your Roboflow model will differ from COCO.  
Update `config.VEHICLE_CLASSES` to match your dataset's class indices.