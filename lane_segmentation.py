#Region-based lane segmentation
"""
Divides a video frame into N vertical lane zones using configurable
boundary fractions. No lane annotations required from the dataset.

Each detected vehicle bounding box is assigned to a lane based on
the horizontal centre of its bounding box.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import numpy as np
import config


@dataclass
class Lane:
    """Represents a single lane region within a frame."""
    index:      int               # 0-based lane index
    name:       str               # display name, e.g. "Lane 1"
    x_start:    int               # pixel x start (absolute)
    x_end:      int               # pixel x end   (absolute)
    y_start:    int               # pixel y start (ROI top)
    y_end:      int               # pixel y end   (frame bottom)
    vehicles:   List[dict] = field(default_factory=list)   # detections assigned here

    @property
    def width(self) -> int:
        return self.x_end - self.x_start

    @property
    def count(self) -> int:
        return len(self.vehicles)

    def contains_center(self, cx: float) -> bool:
        """Return True if horizontal centre cx falls within this lane."""
        return self.x_start <= cx < self.x_end


def build_lanes(frame_w: int, frame_h: int) -> List[Lane]:
    """
    Construct Lane objects from config.LANE_BOUNDARIES scaled to
    the actual frame dimensions.

    Parameters
    ----------
    frame_w : int   frame width  in pixels
    frame_h : int   frame height in pixels

    Returns
    -------
    list[Lane]  one Lane per entry in config.LANE_BOUNDARIES
    """
    roi_y_start = int(frame_h * config.ROI_Y_START)
    roi_y_end   = int(frame_h * config.ROI_Y_END)

    lanes = []
    for i, (frac_start, frac_end) in enumerate(config.LANE_BOUNDARIES):
        name = (
            config.LANE_NAMES[i]
            if i < len(config.LANE_NAMES)
            else f"Lane {i + 1}"
        )
        lanes.append(Lane(
            index   = i,
            name    = name,
            x_start = int(frame_w * frac_start),
            x_end   = int(frame_w * frac_end),
            y_start = roi_y_start,
            y_end   = roi_y_end,
        ))
    return lanes


def assign_vehicles_to_lanes(
    detections: List[dict],
    lanes: List[Lane],
) -> List[Lane]:
    """
    Clear previous assignments, then map each detection to the lane
    whose horizontal span contains the detection's bounding-box centre.

    Parameters
    ----------
    detections : list[dict]
        Each dict must have keys: x1, y1, x2, y2, cls_id, conf
    lanes : list[Lane]
        Produced by build_lanes(); mutated in-place and returned.

    Returns
    -------
    list[Lane]  with .vehicles populated
    """
    # Reset counts from previous frame
    for lane in lanes:
        lane.vehicles.clear()

    for det in detections:
        cx = (det["x1"] + det["x2"]) / 2.0
        cy = (det["y1"] + det["y2"]) / 2.0

        # Only count vehicles inside the ROI
        if not (lanes[0].y_start <= cy <= lanes[0].y_end):
            continue

        for lane in lanes:
            if lane.contains_center(cx):
                lane.vehicles.append(det)
                break   # each vehicle goes to exactly one lane

    return lanes


# ── Drawing helpers ─────────────────────────────────────────────────────────────

def draw_lane_overlays(frame: np.ndarray, lanes: List[Lane]) -> np.ndarray:
    """
    Shade each lane zone with a semi-transparent colour based on its
    current density level.  Returns a copy of the frame with overlays.
    """
    if not config.SHOW_LANE_OVERLAY:
        return frame

    overlay = frame.copy()
    from density_estimator import classify_density   # avoid circular at module level

    for lane in lanes:
        density = classify_density(lane.count)
        color   = config.DENSITY_COLORS.get(density, (200, 200, 200))
        cv2.rectangle(
            overlay,
            (lane.x_start, lane.y_start),
            (lane.x_end,   lane.y_end),
            color,
            thickness=-1,
        )
        # Lane label at top of zone
        label_x = lane.x_start + 6
        label_y = lane.y_start + 18
        cv2.putText(
            overlay, lane.name,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.FONT_SCALE, (255, 255, 255),
            config.FONT_THICKNESS, cv2.LINE_AA,
        )

    # Blend with original at configured alpha
    blended = cv2.addWeighted(overlay, config.LANE_ALPHA, frame, 1 - config.LANE_ALPHA, 0)

    # Draw hard lane boundary lines
    for lane in lanes:
        cv2.line(
            blended,
            (lane.x_start, lane.y_start),
            (lane.x_start, lane.y_end),
            (200, 200, 200), 1,
        )
    # Rightmost boundary
    last = lanes[-1]
    cv2.line(blended, (last.x_end, last.y_start), (last.x_end, last.y_end), (200, 200, 200), 1)

    return blended


def draw_bounding_boxes(frame: np.ndarray, lanes: List[Lane]) -> np.ndarray:
    """Draw detection bounding boxes colour-coded by lane."""
    if not config.SHOW_BBOXES:
        return frame

    palette = [
        (255, 80, 80), (80, 200, 255), (80, 255, 130), (255, 200, 60),
        (200, 80, 255), (255, 130, 200), (60, 255, 220), (255, 160, 60),
    ]

    for lane in lanes:
        color = palette[lane.index % len(palette)]
        for det in lane.vehicles:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det.get('cls_name','?')} {det['conf']:.2f}"
            cv2.putText(
                frame, label, (x1, max(y1 - 6, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE, color,
                config.FONT_THICKNESS, cv2.LINE_AA,
            )

    return frame