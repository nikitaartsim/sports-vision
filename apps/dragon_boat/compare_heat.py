"""Compare two or more Dragon Boat crews in the same race/heat.

Uses within-race relative-time weighting (`weighting.py`) to cancel out wind
drag, current, and water depth, then compares stroke rate (SPM), crew sync
spread (ms), forward lean, reach range, and per-seat coaching callouts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from apps.dragon_boat.analyze import analyze_dragon_boat
from apps.dragon_boat.weighting import compute_heat_weights


def compare_heat(
    entries: list[tuple[str, str, Path]],
    out_dir: Path = Path("outputs/dragon_heat"),
    max_frames: int | None = 300,
) -> dict:
    """entries: list of (team_name, finish_time_str, video_path)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    heat_times = {team: t_str for team, t_str, _ in entries}
    weights = compute_heat_weights(heat_times)

    crew_reports = []
    for team, _, vpath in entries:
        rw = weights[team]
        out_vid = out_dir / f"{team.lower().replace(' ', '_')}_{vpath.stem}_hud.mp4"
        res = analyze_dragon_boat(vpath, out_vid, race_weight=rw.importance_weight, max_frames=max_frames)
        res["team"] = team
        res["race_weighting"] = asdict(rw)
        crew_reports.append(res)

    crew_reports.sort(key=lambda r: r["race_weighting"]["finish_time_sec"])
    report = {"crews": crew_reports}
    report_path = out_dir / "dragon_heat_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SAME-HEAT DRAGON BOAT COMPARISON ===")
    for r in crew_reports:
        rw = r["race_weighting"]
        print(
            f"{r['team']:16s} | time={rw['finish_time_sec']:.3f}s (w={rw['importance_weight']:.2f}x) "
            f"| paddlers={r['paddlers_analyzed']} | SPM={r['crew_avg_spm']} "
            f"| sync_spread={r['crew_sync_spread_ms']}ms"
        )
        for note in r.get("coaching_callouts", []):
            print(f"    -> {note}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two Dragon Boat crews from the same heat.")
    parser.add_argument("--boat1", nargs=3, metavar=("TEAM", "TIME", "VIDEO"), required=True)
    parser.add_argument("--boat2", nargs=3, metavar=("TEAM", "TIME", "VIDEO"), required=True)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    entries = [
        (args.boat1[0], args.boat1[1], Path(args.boat1[2])),
        (args.boat2[0], args.boat2[1], Path(args.boat2[2])),
    ]
    compare_heat(entries, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
