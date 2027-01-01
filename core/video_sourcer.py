"""Automated video discovery and downloading via yt-dlp."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


@dataclass
class VideoCandidate:
    video_id: str
    title: str
    url: str
    channel: str
    duration_sec: float | None
    view_count: int | None
    query: str
    weight: float = 1.0
    metadata: dict | None = None


def search_youtube(query: str, max_results: int = 8) -> list[VideoCandidate]:
    """Search YouTube via yt-dlp without downloading and return structured candidates."""
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        f"ytsearch{max_results}:{query}",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp search failed: {proc.stderr.strip()}")

    candidates: list[VideoCandidate] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        vid = item.get("id")
        if not vid:
            continue
        url = item.get("url") or f"https://www.youtube.com/watch?v={vid}"
        if not url.startswith("http"):
            url = f"https://www.youtube.com/watch?v={vid}"
        candidates.append(
            VideoCandidate(
                video_id=vid,
                title=item.get("title", ""),
                url=url,
                channel=item.get("channel") or item.get("uploader") or "",
                duration_sec=item.get("duration"),
                view_count=item.get("view_count"),
                query=query,
            )
        )
    return candidates


def download_video(
    candidate: VideoCandidate,
    out_dir: Path,
    max_height: int = 1080,
    section: str | None = None,
) -> Path:
    """Download a YouTube candidate to out_dir as MP4 and save sidecar metadata JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(out_dir / f"{candidate.video_id}.%(ext)s")
    fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        candidate.url,
        "--retries",
        "3",
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        out_template,
        "--no-warnings",
    ]
    if section:
        # e.g. "*00:00:10-00:00:35"
        cmd.extend(["--download-sections", section, "--force-keyframes-at-cuts"])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp download failed for {candidate.url}: {proc.stderr.strip()}")

    video_path = out_dir / f"{candidate.video_id}.mp4"
    meta_path = out_dir / f"{candidate.video_id}.meta.json"
    meta_path.write_text(json.dumps(asdict(candidate), indent=2), encoding="utf-8")
    return video_path


def save_manifest(candidates: Iterable[VideoCandidate], manifest_path: Path) -> None:
    """Persist ranked/weighted video candidates to a JSON manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(c) for c in candidates]
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
