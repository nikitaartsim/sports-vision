"""Batch F1 Pit-Stop Analyzer: sources clean 1x-speed overhead stops for
McLaren, Red Bull, and Ferrari, runs GPU analysis, and aggregates real
corner-bottleneck & clear-to-release lag statistics.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from apps.f1_pitstop.analyze import analyze_pitstop
from core.video_sourcer import download_video, search_youtube

EXCLUDE_KEYWORDS = ("slow", "slow-mo", "slow mo", "top 10", "compilation", "history", "evolution", "lego", "game", "f1 24", "f1 23")

TEAM_QUERIES: dict[str, list[str]] = {
    "McLaren": [
        "DHL Fastest Pit Stop Award McLaren Formula 1",
        "McLaren fastest pit stop Grand Prix DHL",
    ],
    "Red Bull": [
        "DHL Fastest Pit Stop Award Red Bull Racing Formula 1",
        "Red Bull fastest pit stop Grand Prix DHL",
    ],
    "Ferrari": [
        "DHL Fastest Pit Stop Award Ferrari Formula 1",
        "Ferrari fastest pit stop Grand Prix DHL",
    ],
}


def _is_clean_single_stop(title: str, duration: float | None, team: str) -> bool:
    t = title.lower()
    if team.lower() not in t:
        return False
    if any(bad in t for bad in EXCLUDE_KEYWORDS):
        return False
    if duration is not None and not (12 <= duration <= 120):
        return False
    return True


def run_batch(per_team: int = 3, data_dir: Path = Path("data/f1_batch"), out_dir: Path = Path("outputs/f1_batch")) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for team, queries in TEAM_QUERIES.items():
        seen_ids: set[str] = set()
        picked = []
        for q in queries:
            for c in search_youtube(q, max_results=8):
                if c.video_id in seen_ids:
                    continue
                if _is_clean_single_stop(c.title, c.duration_sec, team):
                    seen_ids.add(c.video_id)
                    picked.append(c)
                if len(picked) >= per_team:
                    break
            if len(picked) >= per_team:
                break

        print(f"\n=== {team}: {len(picked)} clean 1x-speed clips ===")
        for c in picked:
            vpath = data_dir / f"{c.video_id}.mp4"
            if not vpath.exists():
                print(f"  Downloading: {c.title}")
                try:
                    vpath = download_video(c, data_dir, max_height=720)
                except Exception as exc:
                    print(f"  Skipped {c.video_id}: {exc}")
                    continue

            out_vid = out_dir / f"{team.lower().replace(' ', '_')}_{c.video_id}_hud.mp4"
            print(f"  Analyzing: {c.title}")
            summary = analyze_pitstop(vpath, out_vid, team_name=team, max_frames=None)
            summary["title"] = c.title
            summary["url"] = c.url

            # Preserve unclamped clear-to-release lag from analyze_pitstop (exposes anomalies)
            if "clear_to_release_lag_ms" not in summary:
                summary["clear_to_release_lag_ms"] = None
            results.append(summary)

    # Aggregate cross-team insights
    valid = [r for r in results if r.get("estimated_stop_sec") is not None and 1.2 <= r["estimated_stop_sec"] <= 5.0]
    by_team: dict[str, list[dict]] = defaultdict(list)
    for r in valid:
        by_team[r["team"]].append(r)

    team_stats = {}
    all_bottlenecks = Counter()
    for team, rows in by_team.items():
        stops = [r["estimated_stop_sec"] for r in rows]
        b_counts = Counter(r["bottleneck_corner"] for r in rows if r.get("bottleneck_corner"))
        all_bottlenecks.update(b_counts)
        lags = [r["clear_to_release_lag_ms"] for r in rows if r.get("clear_to_release_lag_ms") is not None]
        team_stats[team] = {
            "valid_stops_analyzed": len(rows),
            "avg_est_stop_sec": round(float(np.mean(stops)), 3),
            "best_est_stop_sec": round(float(np.min(stops)), 3),
            "bottleneck_counts": dict(b_counts),
            "avg_clear_to_release_lag_ms": round(float(np.mean(lags)), 1) if lags else None,
        }

    report = {
        "total_clips_processed": len(results),
        "valid_overhead_stops": len(valid),
        "overall_bottleneck_corner_counts": dict(all_bottlenecks),
        "team_stats": team_stats,
        "clips": results,
    }
    report_path = out_dir / "f1_batch_insights.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved batch insights to {report_path}")
    print(json.dumps({"valid_overhead_stops": len(valid), "overall_bottleneck_corner_counts": dict(all_bottlenecks), "team_stats": team_stats}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-stop F1 pit-crew batch insights.")
    parser.add_argument("--per-team", type=int, default=3, help="Clean clips per team (default 3).")
    args = parser.parse_args()
    run_batch(per_team=args.per_team)


if __name__ == "__main__":
    main()
