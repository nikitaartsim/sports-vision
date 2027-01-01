"""F1 Pit-Stop Overhead Analyzer: shot-cut aware, optical-flow car stop/release timer,
4-corner bottleneck detector, and per-frame telemetry + contact-sheet verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from core.hud import draw_panel, draw_progress_bar, draw_text
from core.tracker import VisionEngine
from core.verify import VerificationRecorder

# Track pit crew (COCO person=0)
CREW_CLASSES = [0]


def _hsv_hist(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def analyze_pitstop(
    video_path: Path,
    out_video: Path,
    team_name: str = "F1 Pit Crew",
    max_frames: int | None = None,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_video}")

    verifier = VerificationRecorder(
        out_prefix=out_video.with_suffix(""),
        sample_every_n=max(1, int(fps * 0.5)),
        max_tiles=9,
    )
    engine = VisionEngine(model_name="yolo11m.pt", conf=0.20, imgsz=960, classes=CREW_CLASSES, hold_frames=8)

    # Central pit-box ROI (normalized) for car arrival/stop/release optical flow
    bx1, by1, bx2, by2 = int(w * 0.22), int(h * 0.22), int(w * 0.78), int(h * 0.68)
    bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
    # Raw camera quadrants (mapped to true FL/FR/RL/RR once car travel direction is known)
    quad_rois = {
        "TL": (int(w * 0.12), int(h * 0.08), bcx, bcy),
        "BL": (int(w * 0.12), bcy, bcx, int(h * 0.85)),
        "TR": (bcx, int(h * 0.08), int(w * 0.88), bcy),
        "BR": (bcx, bcy, int(w * 0.88), int(h * 0.85)),
    }
    fps_scale = fps / 25.0

    prev_hist: np.ndarray | None = None
    prev_gray_small: np.ndarray | None = None
    prev_gray: np.ndarray | None = None

    shot_id = 0
    shot_frames = 0
    car_entered = False
    settled_streak = 0
    moving_streak = 0
    approach_dx_samples: list[float] = []

    stop_start_sec: float | None = None
    stop_end_sec: float | None = None
    stop_shot_id: int | None = None

    # Active-stop quadrant timelines: list of (t_rel, motion_val)
    quad_timelines: dict[str, list[tuple[float, float]]] = {k: [] for k in quad_rois}
    crew_counts: list[int] = []
    approach_flows: list[tuple[float, float]] = []  # (t, box_flow)
    stop_crew_spreads: list[float] = []
    min_streak_frames = max(3, int(round(0.12 * fps)))

    try:
        for res in engine.track_video(str(video_path), max_frames=max_frames):
            frame = res.frame.copy()
            gray = cv2.cvtColor(res.frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (320, 180))
            hist = _hsv_hist(res.frame)

            # 1. Shot-boundary detection
            is_cut = False
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                if corr < 0.62:
                    is_cut = True
                    shot_id += 1
                    shot_frames = 0
                    prev_gray_small = None
                    prev_gray = None
                    car_entered = False
                    settled_streak = 0
                    moving_streak = 0
                    if stop_end_sec is None:
                        approach_dx_samples.clear()
                        approach_flows.clear()
                        stop_start_sec = None
                        stop_shot_id = None
                        stop_crew_spreads.clear()
                        for k in quad_timelines:
                            quad_timelines[k].clear()
                    engine.reset_tracker()
            prev_hist = hist
            shot_frames += 1

            crew = [o for o in res.objects if o.class_id == 0]
            crew_counts.append(len(crew))

            # 2. Central pit-box optical flow (FPS-normalized so 25/30/50/60fps match)
            box_flow = 0.0
            bg_flow = 0.0
            if prev_gray_small is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray_small, gray_small, None, 0.5, 2, 11, 2, 5, 1.1, 0
                )
                mag = np.hypot(flow[..., 0], flow[..., 1]) * fps_scale
                sx, sy = 320 / w, 180 / h
                ry1, ry2, rx1, rx2 = int(by1 * sy), int(by2 * sy), int(bx1 * sx), int(bx2 * sx)
                roi_mag = mag[ry1:ry2, rx1:rx2]
                box_flow = float(np.percentile(roi_mag, 85)) if roi_mag.size > 0 else 0.0
                bg_flow = float(np.median(mag[:20, :]))
                if car_entered and stop_start_sec is None and roi_mag.size > 0:
                    approach_dx_samples.append(float(np.mean(flow[ry1:ry2, rx1:rx2, 0])))

            is_static_cam = bg_flow < 0.8 and shot_frames >= 3
            active_stop = (
                stop_start_sec is not None
                and stop_end_sec is None
                and stop_shot_id == shot_id
            )

            # State machine (time-based hysteresis works identically at 25/30/50/60fps)
            if is_static_cam and stop_end_sec is None:
                if not car_entered and box_flow > 2.2:
                    car_entered = True
                    approach_flows.append((res.timestamp_sec, box_flow))
                elif car_entered and stop_start_sec is None:
                    approach_flows.append((res.timestamp_sec, box_flow))
                    if box_flow < 1.35 and len(crew) >= 3:
                        settled_streak += 1
                        if settled_streak >= min_streak_frames:
                            # Backdate to the first settled frame so hysteresis doesn't add lag
                            stop_start_sec = max(0.0, res.timestamp_sec - (min_streak_frames - 1) / fps)
                            stop_shot_id = shot_id
                    else:
                        settled_streak = 0
                elif active_stop:
                    if crew:
                        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                        sp = float(
                            np.mean(
                                [
                                    np.hypot(((m.bbox[0] + m.bbox[2]) / 2.0 - bcx) / bw, ((m.bbox[1] + m.bbox[3]) / 2.0 - bcy) / bh)
                                    for m in crew
                                ]
                            )
                        )
                        stop_crew_spreads.append(sp)
                    if box_flow > 2.2:
                        moving_streak += 1
                        if moving_streak >= min_streak_frames:
                            stop_end_sec = max(0.0, res.timestamp_sec - (min_streak_frames - 1) / fps)
                    else:
                        moving_streak = 0

            # 3. Re-evaluate active_stop AFTER state update so departure frames never leak in
            active_stop = (
                stop_start_sec is not None
                and stop_end_sec is None
                and stop_shot_id == shot_id
            )
            cur_quads = {k: 0.0 for k in quad_rois}
            if prev_gray is not None and not is_cut:
                diff = cv2.absdiff(gray, prev_gray)
                for k, (zx1, zy1, zx2, zy2) in quad_rois.items():
                    roi = diff[zy1:zy2, zx1:zx2]
                    val = float(np.mean(roi)) if roi.size > 0 else 0.0
                    cur_quads[k] = val
                    if active_stop and stop_start_sec is not None:
                        quad_timelines[k].append((res.timestamp_sec - stop_start_sec, val))

            # Draw pit-box ROI & tracked crew
            box_col = (0, 230, 150) if active_stop else (0, 210, 255)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_col, 2)
            for m in crew:
                x1, y1, x2, y2 = map(int, m.bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 150), 1)
                if m.track_id >= 0:
                    draw_text(frame, f"#{m.track_id}", (x1, max(16, y1 - 4)), 0.42, (0, 230, 150), 1)

            # Broadcast HUD
            elapsed_stop = 0.0
            state_label = "APPROACH" if car_entered else "SCANNING"
            if active_stop and stop_start_sec is not None:
                elapsed_stop = res.timestamp_sec - stop_start_sec
                state_label = "PIT STOP ACTIVE"
            elif stop_start_sec is not None and stop_end_sec is not None:
                elapsed_stop = stop_end_sec - stop_start_sec
                state_label = "RELEASED"

            draw_panel(frame, 18, 18, 345, 185)
            draw_text(frame, f"F1 PIT ANALYZER | {team_name.upper()}", (32, 44), 0.55, (0, 210, 255), 2)
            draw_text(frame, f"SHOT #{shot_id} | {state_label}", (32, 72), 0.50, (240, 244, 248), 1)
            draw_text(frame, f"STOP TIME: {elapsed_stop:.2f}s", (32, 102), 0.72, (255, 255, 255), 2)
            draw_text(frame, f"FLOW: {box_flow:.2f} | CREW: {len(crew)}", (32, 130), 0.48, (180, 235, 200), 1)

            for idx, zname in enumerate(("TL", "BL", "TR", "BR")):
                bx = 32 + idx * 78
                draw_text(frame, zname, (bx, 158), 0.45, (200, 210, 220), 1)
                draw_progress_bar(frame, bx, 166, 64, 10, min(1.0, cur_quads[zname] / 30.0), box_col)

            verifier.record(
                frame_idx=res.frame_idx,
                timestamp_sec=res.timestamp_sec,
                metrics={
                    "shot": shot_id,
                    "cut": is_cut,
                    "state": state_label,
                    "box_flow": round(box_flow, 3),
                    "bg_flow": round(bg_flow, 3),
                    "crew": len(crew),
                    "stop_elapsed": round(elapsed_stop, 3),
                },
                frame=frame,
                force_capture=(is_cut or state_label == "PIT STOP ACTIVE" and res.frame_idx % max(1, int(fps * 0.4)) == 0),
                label=f"s{shot_id} {state_label} t={res.timestamp_sec:.2f}s ({elapsed_stop:.2f}s)",
            )

            prev_gray_small = gray_small
            prev_gray = gray
            writer.write(frame)
    finally:
        writer.release()
        telemetry_path, contact_sheet_path = verifier.close()

    # Trim quadrant timelines strictly to t <= stop_duration (removes backdated departure frames)
    stop_duration = (
        round(stop_end_sec - stop_start_sec, 3)
        if (stop_start_sec is not None and stop_end_sec is not None)
        else None
    )
    if stop_duration is not None:
        for q in quad_timelines:
            quad_timelines[q] = [(t, v) for t, v in quad_timelines[q] if 0.0 <= t <= stop_duration]

    # Map camera quadrants to physical FL/FR/RL/RR only if travel direction was actually observed
    if not approach_dx_samples:
        travel_dir = None
        corner_timelines = {q: series for q, series in quad_timelines.items()}
        corner_keys = ("TL", "BL", "TR", "BR")
    else:
        travel_dx = float(np.mean(approach_dx_samples))
        if travel_dx < 0:
            travel_dir = "R->L"
            quad_to_corner = {"BL": "FL", "TL": "FR", "BR": "RL", "TR": "RR"}
        else:
            travel_dir = "L->R"
            quad_to_corner = {"TR": "FL", "BR": "FR", "TL": "RL", "BL": "RR"}
        corner_timelines = {quad_to_corner[q]: series for q, series in quad_timelines.items()}
        corner_keys = ("FL", "FR", "RL", "RR")

    # Bottleneck = corner that finishes strictly last (>= 60ms after runner-up), else SYNCHRONIZED
    corner_last_active: dict[str, float] = {}
    corner_means: dict[str, float] = {}
    for k in corner_keys:
        series = corner_timelines.get(k, [])
        if not series:
            corner_last_active[k] = 0.0
            corner_means[k] = 0.0
            continue
        vals = [v for _, v in series]
        corner_means[k] = round(float(np.mean(vals)), 2)
        thresh = max(8.0, float(np.median(vals)) * 0.85)
        active_ts = [t for t, v in series if v >= thresh]
        corner_last_active[k] = round(max(active_ts), 3) if active_ts else 0.0

    ranked_corners = sorted(corner_last_active.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked_corners or ranked_corners[0][1] == 0.0:
        bottleneck_corner = None
    elif len(ranked_corners) >= 2 and (ranked_corners[0][1] - ranked_corners[1][1]) < 0.06:
        bottleneck_corner = "SYNCHRONIZED"
    else:
        bottleneck_corner = ranked_corners[0][0]

    # Advanced F1 Pit-Crew Telemetry:
    # 1. Per-corner phase splits (engage / peak / clear)
    corner_phases: dict[str, dict] = {}
    for k in corner_keys:
        series = corner_timelines.get(k, [])
        if len(series) < 3:
            continue
        ts_c = np.array([t for t, _ in series], dtype=np.float64)
        vs_c = np.array([v for _, v in series], dtype=np.float64)
        vmax = float(np.max(vs_c)) or 1.0
        norm_v = vs_c / vmax
        eng_idx = next((i for i, v in enumerate(norm_v) if v >= 0.35), 0)
        peak_idx = int(np.argmax(norm_v))
        corner_phases[k] = {
            "t_engage_s": round(float(ts_c[eng_idx]), 3),
            "t_peak_s": round(float(ts_c[peak_idx]), 3),
            "t_clear_s": corner_last_active[k],
        }

    # 2. Clear-to-release lag (unclamped: negative values expose timing anomalies)
    t_all_clear = max(corner_last_active.values()) if corner_last_active else 0.0
    clear_to_release_ms = (
        round((stop_duration - t_all_clear) * 1000.0, 1)
        if (stop_duration is not None and t_all_clear > 0)
        else None
    )
    if travel_dir is not None:
        front_rear_delta_ms = round(
            (max(corner_last_active["FL"], corner_last_active["FR"]) - max(corner_last_active["RL"], corner_last_active["RR"])) * 1000.0,
            1,
        )
        left_right_delta_ms = round(
            (max(corner_last_active["FL"], corner_last_active["RL"]) - max(corner_last_active["FR"], corner_last_active["RR"])) * 1000.0,
            1,
        )
    else:
        front_rear_delta_ms = None
        left_right_delta_ms = None

    # 3. Approach creep duration (ms spent between 0.8 and 2.2 flow before full stop)
    creep_duration_ms = round(
        sum(1.0 / fps for _, fl in approach_flows if 0.8 < fl < 2.2) * 1000.0,
        1,
    ) if approach_flows else None

    # 4. Crew working-envelope spread & release retraction margin
    min_crew_spread = round(float(min(stop_crew_spreads)), 3) if stop_crew_spreads else None
    retraction_margin = (
        round(float(stop_crew_spreads[-1] - min(stop_crew_spreads)), 3)
        if len(stop_crew_spreads) >= 2
        else None
    )

    summary = {
        "team": team_name,
        "video": str(video_path),
        "output_video": str(out_video),
        "telemetry_jsonl": str(telemetry_path),
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "fps": fps,
        "travel_direction": travel_dir,
        "stop_shot_id": stop_shot_id,
        "stop_start_sec": round(stop_start_sec, 3) if stop_start_sec is not None else None,
        "stop_end_sec": round(stop_end_sec, 3) if stop_end_sec is not None else None,
        "estimated_stop_sec": stop_duration,
        "clear_to_release_lag_ms": clear_to_release_ms,
        "front_rear_delta_ms": front_rear_delta_ms,
        "left_right_delta_ms": left_right_delta_ms,
        "approach_creep_ms": creep_duration_ms,
        "min_crew_spread": min_crew_spread,
        "retraction_margin": retraction_margin,
        "avg_crew_detected": round(float(np.mean(crew_counts)), 1) if crew_counts else 0.0,
        "corner_activity_mean": corner_means,
        "corner_last_active_sec": corner_last_active,
        "corner_phases": corner_phases,
        "bottleneck_corner": bottleneck_corner,
    }
    out_video.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an F1 pit-stop video.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--team", type=str, default="Top Team")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    out_path = args.out or Path("outputs") / f"f1_{args.video.stem}_hud.mp4"
    summary = analyze_pitstop(args.video, out_path, team_name=args.team, max_frames=args.max_frames)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
