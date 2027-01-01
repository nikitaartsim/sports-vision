"""Unified Markdown Coaching & Telemetry Report Generator for Sports Vision Analyzer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_dragon_boat_md(data: dict) -> str:
    lines = [
        f"# Dragon Boat Biomechanics Report — `{Path(data['video']).name}`",
        "",
        "## Crew Summary",
        f"- **Within-Race Importance Weight:** `{data.get('race_importance_weight')}x`",
        f"- **Seated Paddlers Analyzed:** `{data.get('paddlers_analyzed')}`",
        f"- **Crew Avg Stroke Rate (Cadence):** `{data.get('crew_avg_spm')} SPM` (`n={data.get('paddlers_with_5plus_strokes')}` paddlers w/ 5+ strokes)",
        f"- **Time in Air (Recovery):** `{data.get('crew_air_time_sec')} s` (`{data.get('crew_air_time_pct')}%` of stroke)",
        f"- **Wrist Height vs. Hip (norm):** `{data.get('crew_wrist_height_vs_hip')}` torso-lengths",
        f"- **Torso Hinge Amplitude:** `{data.get('crew_hinge_range_deg')} deg`",
        f"- **Torso Rotation Amplitude:** `{data.get('crew_rotation_range_norm')}`",
        f"- **Crew Sync Spread:** `{data.get('crew_sync_spread_ms')} ms`",
        f"- **Drive-to-Recovery Ratio (D:R):** `{data.get('crew_drive_recovery_ratio')}` *(ideal: 0.45–0.55)*",
        f"- **Torso-to-Arm Kinetic Lag:** `{data.get('crew_kinetic_lag_ms')} ms` *(ideal: +20 to +60 ms)*",
        f"- **Bow-to-Stern Wave Delay:** `{data.get('wave_delay_ms_per_seat')} ms/seat`",
        f"- **Boat-Pitch Stability (norm):** `{data.get('boat_pitch_norm')}`",
        "",
        "## Actionable Coaching Callouts",
    ]
    callouts = data.get("coaching_callouts") or ["No major technical outliers flagged."]
    for c in callouts:
        lines.append(f"- {c}")

    lines.extend(
        [
            "",
            "## Per-Paddler Breakdown",
            "| Paddler | Side | SPM | D:R | Kinetic Lag (ms) | Catch Offset (ms) | Forward Lean (deg) | Reach Range | Head Bob |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pid, m in (data.get("paddlers") or {}).items():
        lines.append(
            f"| {pid} | {m.get('locked_side')} | {m.get('stroke_rate_spm')} | {m.get('drive_recovery_ratio')} | "
            f"{m.get('kinetic_lag_ms')} | {m.get('avg_catch_offset_ms')} | {m.get('avg_forward_lean_deg')} | "
            f"{m.get('reach_range')} | {m.get('head_bob_norm')} |"
        )
    return "\n".join(lines) + "\n"


def render_f1_md(data: dict) -> str:
    lines = [
        f"# F1 Pit-Crew Telemetry Report — {data.get('team')}",
        "",
        "## Stop & Choreography Summary",
        f"- **Estimated Stop Time:** `{data.get('estimated_stop_sec')}s` (`{data.get('stop_start_sec')}s` → `{data.get('stop_end_sec')}s`, `{data.get('travel_direction')}`)",
        f"- **Clear-to-Release Lag:** `{data.get('clear_to_release_lag_ms')} ms`",
        f"- **Bottleneck Corner:** `{data.get('bottleneck_corner')}`",
        f"- **Front-vs-Rear Balance Delta:** `{data.get('front_rear_delta_ms')} ms`",
        f"- **Left-vs-Right Balance Delta:** `{data.get('left_right_delta_ms')} ms`",
        f"- **Approach Creep Duration:** `{data.get('approach_creep_ms')} ms`",
        f"- **Crew Envelope Spread (min / retraction):** `{data.get('min_crew_spread')}` / `{data.get('retraction_margin')}`",
        "",
        "## Corner Phase Splits",
        "| Corner | Mean Activity | Engage (s) | Swap Peak (s) | Clear (s) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    means = data.get("corner_activity_mean") or {}
    phases = data.get("corner_phases") or {}
    for c in ("FL", "FR", "RL", "RR"):
        p = phases.get(c, {})
        lines.append(
            f"| {c} | {means.get(c)} | {p.get('t_engage_s')} | {p.get('t_peak_s')} | {p.get('t_clear_s')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Markdown report from analyzer JSON.")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.json.read_text(encoding="utf-8"))
    md = render_dragon_boat_md(data) if "paddlers" in data else render_f1_md(data)
    out_path = args.out or args.json.with_suffix(".md")
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
