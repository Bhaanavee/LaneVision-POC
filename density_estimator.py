# density_estimator.py — Vehicle density estimation per lane
"""
Counts vehicles in each lane and classifies congestion level.
Thresholds are fully configurable via config.py.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import config
from lane_segmentation import Lane


# ── Density classification ──────────────────────────────────────────────────────

def classify_density(count: int) -> str:
    """
    Map a raw vehicle count to a congestion category string.

    Returns
    -------
    "LOW" | "MEDIUM" | "HIGH"
    """
    if count <= config.DENSITY_LOW_MAX:
        return "LOW"
    elif count <= config.DENSITY_MEDIUM_MAX:
        return "MEDIUM"
    else:
        return "HIGH"


# ── Per-lane density report ────────────────────────────────────────────────────

@dataclass
class LaneDensity:
    lane_index:    int
    lane_name:     str
    vehicle_count: int
    density_level: str   # LOW / MEDIUM / HIGH


def estimate_density(lanes: List[Lane]) -> List[LaneDensity]:
    """
    Compute density for every lane and return a list of LaneDensity
    objects sorted by lane index.

    Parameters
    ----------
    lanes : list[Lane]  with .vehicles already populated by assign_vehicles_to_lanes

    Returns
    -------
    list[LaneDensity]
    """
    reports = []
    for lane in lanes:
        level = classify_density(lane.count)
        reports.append(LaneDensity(
            lane_index    = lane.index,
            lane_name     = lane.name,
            vehicle_count = lane.count,
            density_level = level,
        ))
    return reports


def density_summary(reports: List[LaneDensity]) -> Dict:
    """
    Produce a concise summary dict for logging and HUD display.

    Returns
    -------
    dict with keys:
        per_lane      – list of (name, count, level) tuples
        most_congested_lane – LaneDensity with highest count
        total_vehicles      – sum of all vehicle counts
    """
    if not reports:
        return {"per_lane": [], "most_congested_lane": None, "total_vehicles": 0}

    most_congested = max(reports, key=lambda r: r.vehicle_count)
    total = sum(r.vehicle_count for r in reports)

    return {
        "per_lane": [(r.lane_name, r.vehicle_count, r.density_level) for r in reports],
        "most_congested_lane": most_congested,
        "total_vehicles": total,
    }