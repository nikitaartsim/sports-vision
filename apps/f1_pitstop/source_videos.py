"""Automated F1 pit-stop video sourcer prioritizing top-performing pit crew teams."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.video_sourcer import VideoCandidate, download_video, save_manifest, search_youtube

# DHL Fastest Pit Stop Award leaders & top-performing crews (higher = stronger benchmark)
TOP_TEAM_WEIGHTS: dict[str, float] = {
    "mclaren": 1.60,
    "red bull": 1.60,
    "ferrari": 1.40,
    "mercedes": 1.25,
    "aston martin": 1.10,
}

ANGLE_BONUS_KEYWORDS = ("overhead", "gantry", "top down", "slow-mo", "slow mo", "fastest pit stop", "1.80", "1.82")

DEFAULT_QUERIES = [
    "McLaren 1.80 second fastest pit stop F1 overhead",
    "Red Bull fastest pit stop F1 overhead gantry",
    "DHL Fastest Pit Stop Award F1 top 10",
    "Ferrari fastest pit stop F1 overhead",
]


def score_f1_candidate(c: VideoCandidate) -> float:
    title_l = c.title.lower()
    weight = 1.0
    matched_teams = []
    for team, w in TOP_TEAM_WEIGHTS.items():
        if team in title_l:
            weight = max(weight, w)
            matched_teams.append(team.title())

    for kw in ANGLE_BONUS_KEYWORDS:
        if kw in title_l:
            weight += 0.15

    # Prefer concise clips (10s - 180s) over hour-long streams
    if c.duration_sec is not None:
        if 10 <= c.duration_sec <= 180:
            weight += 0.35
        elif c.duration_sec > 600:
            weight *= 0.5

    c.weight = round(weight, 3)
    c.metadata = {"matched_teams": matched_teams, "sport": "f1_pitstop"}
    return c.weight


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and download top-team F1 pit stop clips.")
    parser.add_argument("--limit", type=int, default=3, help="Number of top videos to download.")
    parser.add_argument("--search-only", action="store_true", help="Only build manifest, skip downloading.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/f1"))
    args = parser.parse_args()

    seen: dict[str, VideoCandidate] = {}
    for q in DEFAULT_QUERIES:
        for cand in search_youtube(q, max_results=5):
            if cand.video_id not in seen:
                score_f1_candidate(cand)
                seen[cand.video_id] = cand

    ranked = sorted(seen.values(), key=lambda x: x.weight, reverse=True)
    save_manifest(ranked, args.out_dir / "manifest.json")
    print(f"Found {len(ranked)} unique F1 pit-stop candidates. Top {min(5, len(ranked))}:")
    for c in ranked[:5]:
        print(f"  [w={c.weight:.2f}] ({c.duration_sec}s) {c.title} -> {c.url}")

    if not args.search_only:
        for c in ranked[: args.limit]:
            print(f"Downloading: {c.title}")
            path = download_video(c, args.out_dir, max_height=1080)
            print(f"  Saved to {path}")


if __name__ == "__main__":
    main()
