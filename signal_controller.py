# signal_controller.py — Rule-based adaptive traffic signal controller
"""
Implements the decision engine described in the POC specification:

  1.  Rank lanes by vehicle count (highest → priority).
  2.  Assign the highest-density lane GREEN.
  3.  All other lanes receive RED.
  4.  A YELLOW buffer phase follows every GREEN phase before transition.

Signal durations scale with density level (config.GREEN_LOW/MEDIUM/HIGH).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional
import cv2
import numpy as np
import config
from density_estimator import LaneDensity, density_summary


# ── Data types ─────────────────────────────────────────────────────────────────

@dataclass
class SignalDecision:
    """Output of the signal controller for a single frame/cycle."""
    lane_signals:       Dict[str, str]   # lane_name → "GREEN" | "YELLOW" | "RED"
    priority_lane:      str              # name of the lane that got GREEN
    priority_count:     int              # vehicle count that drove the decision
    green_duration_sec: int              # recommended green phase duration
    yellow_duration_sec: int             # fixed yellow buffer (from config)
    density_reports:    List[LaneDensity]


# ── Core decision logic ────────────────────────────────────────────────────────

def compute_signal(density_reports: List[LaneDensity]) -> SignalDecision:
    """
    Determine signal state for every lane given current density reports.

    Priority rule: the lane with the **most vehicles** gets GREEN.
    Ties are broken by lane index (lower index wins).

    Parameters
    ----------
    density_reports : list[LaneDensity]

    Returns
    -------
    SignalDecision
    """
    if not density_reports:
        raise ValueError("density_reports must not be empty")

    # Sort by vehicle count descending, then by lane index ascending (tie-break)
    ranked = sorted(density_reports, key=lambda r: (-r.vehicle_count, r.lane_index))
    winner = ranked[0]

    # Map density level → green duration
    duration_map = {
        "LOW":    config.GREEN_LOW,
        "MEDIUM": config.GREEN_MEDIUM,
        "HIGH":   config.GREEN_HIGH,
    }
    green_duration = duration_map.get(winner.density_level, config.GREEN_MEDIUM)

    # Build per-lane signal assignments
    signals: Dict[str, str] = {}
    for report in density_reports:
        if report.lane_name == winner.lane_name:
            signals[report.lane_name] = "GREEN"
        else:
            signals[report.lane_name] = "RED"

    return SignalDecision(
        lane_signals        = signals,
        priority_lane       = winner.lane_name,
        priority_count      = winner.vehicle_count,
        green_duration_sec  = green_duration,
        yellow_duration_sec = config.YELLOW_BUFFER,
        density_reports     = density_reports,
    )


# ── HUD rendering ──────────────────────────────────────────────────────────────

def draw_signal_hud(frame: np.ndarray, decision: SignalDecision) -> np.ndarray:
    """
    Render a compact signal status panel in the top-left corner of the frame.
    Shows: lane name, vehicle count, density level, signal colour.
    """
    if not config.SHOW_SIGNAL_HUD:
        return frame

    panel_x, panel_y = 8, 8
    row_h   = 22
    padding = 8
    n_lanes = len(decision.density_reports)
    panel_w = 280
    panel_h = padding + (n_lanes + 2) * row_h + padding

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (20, 20, 20), -1,
    )
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Header
    cv2.putText(
        frame, "LaneVision Signal Control",
        (panel_x + padding, panel_y + padding + 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # Separator line
    sep_y = panel_y + padding + row_h
    cv2.line(frame, (panel_x + 4, sep_y), (panel_x + panel_w - 4, sep_y), (80, 80, 80), 1)

    # Per-lane rows
    for i, report in enumerate(decision.density_reports):
        row_y  = sep_y + padding + i * row_h + 12
        signal = decision.lane_signals.get(report.lane_name, "RED")
        s_color = config.SIGNAL_COLORS.get(signal, (200, 200, 200))
        d_color = config.DENSITY_COLORS.get(report.density_level, (200, 200, 200))

        # Signal indicator dot
        cv2.circle(frame, (panel_x + padding + 6, row_y - 3), 6, s_color, -1)

        # Lane info text
        text = f"{report.lane_name}: {report.vehicle_count} veh  [{report.density_level}]"
        cv2.putText(
            frame, text,
            (panel_x + padding + 18, row_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA,
        )

    # Footer: priority lane + timing
    footer_y = sep_y + padding + n_lanes * row_h + 14
    footer   = f"Priority: {decision.priority_lane}  G={decision.green_duration_sec}s  Y={decision.yellow_duration_sec}s"
    cv2.putText(
        frame, footer,
        (panel_x + padding, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 220, 180), 1, cv2.LINE_AA,
    )

    return frame


def print_decision(decision: SignalDecision, frame_id: Optional[int] = None) -> None:
    """Pretty-print a SignalDecision to stdout for logging."""
    prefix = f"[Frame {frame_id:05d}]" if frame_id is not None else "[Decision]"
    print(f"\n{prefix}")
    print(f"  Priority lane : {decision.priority_lane} ({decision.priority_count} vehicles)")
    print(f"  Green duration: {decision.green_duration_sec}s  |  Yellow buffer: {decision.yellow_duration_sec}s")
    for lane, sig in decision.lane_signals.items():
        icon = "🟢" if sig == "GREEN" else "🔴" if sig == "RED" else "🟡"
        print(f"  {icon}  {lane}: {sig}")