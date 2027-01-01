"""Compare pit-crew skeletal path efficiency, travel distance, and dwell ratio
between Red Bull (1.82s, Brazil 2019) and Ferrari (1.97s, Brazil 2018).

Uses unsmoothed `raw_keypoints` from YOLO11m-Pose, normalized by each mechanic's
own shoulder width so 1080p (Red Bull) and 720p (Ferrari) are directly comparable.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.tracker import VisionEngine

L_SH, R_SH, L_WR, R_WR = 5, 6, 9, 10


def analyze_crew_paths(video_path: Path, stop_f: int, wheels_on_f: int, leave_f: int, label: str) -> dict:
    engine = VisionEngine(model_name="yolo11m-pose.pt", conf=0.20, imgsz=960, classes=[0], hold_frames=6)

    # Track per-mechanic shoulder-relative wrist positions during [stop_f, wheels_on_f]
    tracks: dict[int, list[tuple[np.ndarray, float]]] = defaultdict(list)

    for res in engine.track_video(str(video_path), max_frames=leave_f + 2):
        if not (stop_f <= res.frame_idx <= wheels_on_f):
            continue
        for m in res.objects:
            if m.class_id != 0 or m.is_predicted or m.raw_keypoints is None or m.track_id < 0:
                continue
            kp = m.raw_keypoints
            if kp[L_SH, 2] < 0.25 or kp[R_SH, 2] < 0.25:
                continue
            sh_mid = (kp[L_SH, :2] + kp[R_SH, :2]) / 2.0
            sh_w = float(np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]))
            if sh_w < 8.0:
                continue

            # Pick higher-confidence wrist relative to own shoulder midpoint (removes whole-body travel!)
            if kp[L_WR, 2] >= kp[R_WR, 2] and kp[L_WR, 2] >= 0.25:
                wr_rel = (kp[L_WR, :2] - sh_mid) / sh_w
            elif kp[R_WR, 2] >= 0.25:
                wr_rel = (kp[R_WR, :2] - sh_mid) / sh_w
            else:
                continue
            tracks[m.track_id].append((wr_rel, sh_w))

    efficiencies = []
    travels = []
    dwell_ratios = []
    per_mech = {}

    for tid, pts in tracks.items():
        if len(pts) < 10:
            continue
        coords = np.array([p[0] for p in pts], dtype=np.float64)
        steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        # Filter out outlier single-frame keypoint jumps (> 1.5 shoulder-widths/frame)
        steps = steps[steps < 1.5]
        if len(steps) < 8:
            continue
        total_path = float(np.sum(steps))
        net_disp = float(np.linalg.norm(coords[-1] - coords[0]))
        efficiency = net_disp / total_path if total_path > 1e-4 else 0.0
        dwell = float(np.mean(steps < 0.08))

        efficiencies.append(efficiency)
        travels.append(total_path)
        dwell_ratios.append(dwell)
        per_mech[f"mech_{tid}"] = {
            "frames": len(pts),
            "wrist_path_sh_widths": round(total_path, 2),
            "path_efficiency": round(efficiency, 3),
            "dwell_ratio": round(dwell, 3),
        }

    return {
        "team": label,
        "window_frames": wheels_on_f - stop_f,
        "mechanics_tracked": len(per_mech),
        "median_wrist_path_sh_widths": round(float(np.median(travels)), 2) if travels else None,
        "median_path_efficiency": round(float(np.median(efficiencies)), 3) if efficiencies else None,
        "median_dwell_ratio": round(float(np.median(dwell_ratios)), 3) if dwell_ratios else None,
        "mechanics": per_mech,
    }


def main() -> None:
    rb = analyze_crew_paths(Path("data/f1/wsCriICZ-nA.mp4"), 84, 111, 129, "Red Bull (1.82s)")
    fer = analyze_crew_paths(Path("data/f1/OAd_t4wibM0.mp4"), 66, 97, 115, "Ferrari (1.97s)")
    out = {"red_bull": rb, "ferrari": fer}
    out_file = Path("outputs/f1_crew_path_comparison.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in ("red_bull", "ferrari"):
        r = out[k]
        print(
            f"{r['team']:18s} | mechs={r['mechanics_tracked']:2d} "
            f"| wrist_path={r['median_wrist_path_sh_widths']} sh-w "
            f"| efficiency={r['median_path_efficiency']} "
            f"| dwell={r['median_dwell_ratio']}"
        )


if __name__ == "__main__":
    main()
