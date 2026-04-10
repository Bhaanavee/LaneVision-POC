# config.py — LaneVision POC Configuration
# Adjust these values without touching any other file.

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_WEIGHTS   = "yolov8n.pt"   # swap for your Roboflow-trained weights
CONFIDENCE      = 0.25           # detection confidence threshold
IOU_THRESHOLD   = 0.45           # NMS IoU threshold

# ── Vehicle classes (COCO indices for pretrained; adjust for custom model) ─────
# 2=car, 3=motorcycle, 5=bus, 7=truck, 0=person
VEHICLE_CLASSES = [2, 3, 5, 7]   # exclude person by default; add 0 if needed

# ── Lane layout ────────────────────────────────────────────────────────────────
# Each lane is defined as a fraction of frame width: (x_start_frac, x_end_frac)
# Default: 4 equal vertical lanes across the full frame width.
# Override with custom boundaries for your specific camera angle.
LANE_BOUNDARIES = [
    (0.00, 0.25),   # Lane 1 — leftmost
    (0.25, 0.50),   # Lane 2
    (0.50, 0.75),   # Lane 3
    (0.75, 1.00),   # Lane 4 — rightmost
]
LANE_NAMES = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]

# ── Region of Interest (ROI) ───────────────────────────────────────────────────
# Fraction of frame height to analyse (skip sky / far horizon).
# 0.0 = top of frame, 1.0 = bottom of frame.
ROI_Y_START = 0.35   # ignore top 35 %  (sky, overpasses)
ROI_Y_END   = 1.00   # include down to bottom

# ── Density thresholds (vehicles per lane) ─────────────────────────────────────
DENSITY_LOW_MAX    = 3    # 0–3   vehicles → LOW
DENSITY_MEDIUM_MAX = 8    # 4–8   vehicles → MEDIUM
                          # 9+    vehicles → HIGH

# ── Signal timing (seconds) ────────────────────────────────────────────────────
GREEN_LOW      = 20   # green duration for low density
GREEN_MEDIUM   = 35   # green duration for medium density
GREEN_HIGH     = 55   # green duration for high density
YELLOW_BUFFER  = 4    # fixed yellow phase between green → red

# ── Visualisation ──────────────────────────────────────────────────────────────
LANE_ALPHA        = 0.18   # opacity of lane overlay shading
SHOW_BBOXES       = True   # draw bounding boxes on detections
SHOW_LANE_OVERLAY = True   # shade lane regions
SHOW_SIGNAL_HUD   = True   # draw signal status panel
FONT_SCALE        = 0.55
FONT_THICKNESS    = 1

# Colour map: signal state → BGR
SIGNAL_COLORS = {
    "GREEN":  (0,  200,  60),
    "YELLOW": (0,  200, 220),
    "RED":    (40,  40, 220),
}

# Density → lane overlay colour (BGR)
DENSITY_COLORS = {
    "LOW":    (60, 180,  60),
    "MEDIUM": (30, 165, 230),
    "HIGH":   (40,  40, 220),
}

# ── Output ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR        = "runs/lanevision"
SAVE_ANNOTATED    = True    # write annotated image/video to OUTPUT_DIR
VIDEO_SAMPLE_RATE = 1       # process every Nth frame (1 = every frame)