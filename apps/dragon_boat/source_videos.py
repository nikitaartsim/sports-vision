"""Automated Dragon Boat race video sourcer with within-race weighting."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from apps.dragon_boat.weighting import compute_heat_weights
from core.video_sourcer import VideoCandidate, download_video, save_manifest, search_youtube

DEFAULT_QUERIES = [
    "IDBF World Dragon Boat Racing Championships 500m Grand Final",
    "IDBF Club Crew World Championships 500m final dragon boat",
    "dragon boat 200m final side view race",
]


def score_dragon_boat_candidate(
    c: VideoCandidate,
    heat_times: dict[str, str | float] | None = None,
    target_team: str | None = None,
) -> float:
    title_l = c.title.lower()
    weight = 1.0

    if "grand final" in title_l or "final" in title_l:
        weight += 0.35
    if "idbf" in title_l or "world" in title_l:
        weight += 0.25
    if c.duration_sec is not None:
        if 60 <= c.duration_sec <= 600:
            weight += 0.25
        elif c.duration_sec > 3600:
            weight *= 0.6  # full-day stream needs section trimming

    race_info = None
    if heat_times and target_team and target_team in heat_times:
        heat_weights = compute_heat_weights(heat_times)
        rw = heat_weights[target_team]
        weight *= rw.importance_weight
        race_info = asdict(rw)

    c.weight = round(weight, 3)
    c.metadata = {"sport": "dragon_boat", "within_race_weighting": race_info}
    return c.weight


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and download Dragon Boat race videos.")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("data/dragon_boat"))
    args = parser.parse_args()

    seen: dict[str, VideoCandidate] = {}
    for q in DEFAULT_QUERIES:
        for cand in search_youtube(q, max_results=5):
            if cand.video_id not in seen:
                score_dragon_boat_candidate(cand)
                seen[cand.video_id] = cand

    ranked = sorted(seen.values(), key=lambda x: x.weight, reverse=True)
    save_manifest(ranked, args.out_dir / "manifest.json")
    print(f"Found {len(ranked)} unique Dragon Boat candidates. Top {min(5, len(ranked))}:")
    for c in ranked[:5]:
        print(f"  [w={c.weight:.2f}] ({c.duration_sec}s) {c.title} -> {c.url}")

    if not args.search_only:
        for c in ranked[: args.limit]:
            print(f"Downloading: {c.title}")
            # Trim long streams to a 45s sample window automatically
            section = "*00:01:00-00:01:45" if (c.duration_sec and c.duration_sec > 900) else None
            path = download_video(c, args.out_dir, max_height=1080, section=section)
            print(f"  Saved to {path}")


if __name__ == "__main__":
    main()
