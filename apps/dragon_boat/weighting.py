"""Within-race relative-time weighting engine.

Controls for wind drag, current, and water depth by comparing each team's
finish time strictly against the other teams in the exact same race/heat,
using robust median + MAD scaling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

INVALID_MARKERS = {"dnf", "dns", "dsq", "dq", "n/a", ""}


@dataclass
class RaceWeightResult:
    team: str
    finish_time_sec: float
    heat_median_sec: float
    delta_vs_median_sec: float  # negative = faster than field
    pct_faster_than_median: float
    z_score: float  # positive = faster than field (robust MAD-based)
    importance_weight: float


def parse_race_time(time_str: str | float) -> float | None:
    """Parse 'HH:MM:SS.mmm', 'M:SS.mmm', or float seconds; return None for DNF/invalid."""
    if isinstance(time_str, (int, float)):
        v = float(time_str)
        return v if (math.isfinite(v) and v > 0) else None
    s = str(time_str).strip().lower()
    if s in INVALID_MARKERS:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 3:
            val = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        elif len(parts) == 2:
            val = int(parts[0]) * 60.0 + float(parts[1])
        else:
            val = float(parts[0])
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0) else None


def compute_heat_weights(
    heat_times: dict[str, str | float],
    alpha: float = 0.65,
    min_weight: float = 0.25,
    max_weight: float = 3.0,
) -> dict[str, RaceWeightResult]:
    """Compute condition-normalized importance weights for all valid teams in one heat."""
    parsed = {
        team: t
        for team, raw in heat_times.items()
        if (t := parse_race_time(raw)) is not None
    }
    if len(parsed) < 2:
        raise ValueError("Need at least 2 valid finish times in the same race/heat.")

    vals = np.array(list(parsed.values()), dtype=np.float64)
    median_t = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median_t)))
    # Robust scale with 1% median floor so tiny 0.01s margins don't saturate weights
    robust_scale = max(1.4826 * mad, 0.01 * median_t)

    results: dict[str, RaceWeightResult] = {}
    for team, t in parsed.items():
        delta = t - median_t
        pct_faster = ((median_t - t) / median_t) * 100.0
        z = (median_t - t) / robust_scale
        raw_w = math.exp(z * alpha)
        w = max(min_weight, min(max_weight, raw_w))
        results[team] = RaceWeightResult(
            team=team,
            finish_time_sec=round(t, 3),
            heat_median_sec=round(median_t, 3),
            delta_vs_median_sec=round(delta, 3),
            pct_faster_than_median=round(pct_faster, 3),
            z_score=round(z, 3),
            importance_weight=round(w, 3),
        )
    return results
