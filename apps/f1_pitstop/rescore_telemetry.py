"""Instant (<1s) telemetry re-scorer for already-processed F1 pit-stop clips.

Applies FPS-normalized flow scaling to saved `.telemetry.jsonl` files so we can
verify stop-time accuracy across all 9 clips without re-running YOLO.
"""

from __future__ import annotations

import json
from pathlib import Path


def rescore_clip(json_path: Path) -> dict | None:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    t_path = Path(meta.get("telemetry_jsonl", ""))
    if not t_path.exists():
        return None

    fps = float(meta.get("fps") or 25.0)
    fps_scale = fps / 25.0

    shot_frames = 0
    car_entered = False
    settled = 0
    moving = 0
    stop_start = None
    stop_end = None
    stop_shot = None

    for line in t_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("cut"):
            shot_frames = 0
            car_entered = False
            settled = 0
            moving = 0
            if stop_end is None:
                stop_start = None
                stop_shot = None

        shot_frames += 1
        # analyze.py already logs FPS-normalized box_flow & bg_flow (do NOT double-scale)
        box_flow = float(row.get("box_flow", 0.0))
        bg_flow = float(row.get("bg_flow", 0.0))
        crew = int(row.get("crew", 0))
        t = float(row["t"])
        shot = int(row.get("shot", 0))

        is_static = bg_flow < 0.8 and shot_frames >= 3
        active = stop_start is not None and stop_end is None and stop_shot == shot

        if is_static and stop_end is None:
            if not car_entered and box_flow > 2.2:
                car_entered = True
            elif car_entered and stop_start is None:
                if box_flow < 1.35 and crew >= 3:
                    settled += 1
                    if settled >= 3:
                        stop_start = t
                        stop_shot = shot
                else:
                    settled = 0
            elif active:
                if box_flow > 2.2:
                    moving += 1
                    if moving >= 3:
                        stop_end = t
                else:
                    moving = 0

    est = round(stop_end - stop_start, 3) if (stop_start is not None and stop_end is not None) else None
    return {
        "team": meta.get("team"),
        "clip": json_path.stem,
        "fps": fps,
        "stop_start_sec": stop_start,
        "stop_end_sec": stop_end,
        "estimated_stop_sec": est,
    }


def main() -> None:
    batch_dir = Path("outputs/f1_batch")
    rows = []
    for jp in sorted(batch_dir.glob("*_hud.json")):
        r = rescore_clip(jp)
        if r:
            rows.append(r)
            print(f"{r['team']:10s} | {r['clip']:30s} | {r['fps']:4.0f}fps | est={r['estimated_stop_sec']}s")
    valid = [r for r in rows if r["estimated_stop_sec"] is not None and 1.2 <= r["estimated_stop_sec"] <= 4.0]
    print(f"\nValid stops (1.2s–4.0s): {len(valid)} / {len(rows)}")


if __name__ == "__main__":
    main()
