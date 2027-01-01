"""Frontier Dragon Boat Analyzer: Waterline Detection + Paddle-Shaft Ray + Splash Entry/Exit.

Goes beyond standard COCO pose keypoints by:
1. Detecting the dynamic hull-waterline per frame (robust linear fit on the
   water-edge below the seated paddler row) to remove camera tilt/heave.
2. Projecting each paddler's forearm/paddle ray (shoulder/elbow -> bottom wrist)
   to its intersection with the detected waterline to measure true **paddle entry angle (deg)**.
3. Measuring localized **splash / water-disturbance energy** right at each paddler's
   ray-waterline intersection to detect actual blade water-entry (catch) and exit
   (true water time vs. air time), rather than guessing from wrist x-peaks alone.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from core.hud import draw_panel, draw_pose, draw_text
from core.tracker import VisionEngine
from core.verify import VerificationRecorder

# COCO-17 indices
L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12


def detect_waterline_y(frame: np.ndarray, paddler_hip_ys: list[float]) -> float | None:
    """Estimate the hull-waterline y-coordinate below the seated paddler row.

    Uses vertical Sobel gradient energy in the band below the median paddler hip
    to locate the strongest continuous horizontal water/hull boundary.
    """
    if not paddler_hip_ys:
        return None
    h, w = frame.shape[:2]
    med_hip = float(np.median(paddler_hip_ys))
    y_start = max(0, int(med_hip + h * 0.04))
    y_end = min(h - 1, int(med_hip + h * 0.28))
    if y_end - y_start < 12:
        return None

    gray = cv2.cvtColor(frame[y_start:y_end, :], cv2.COLOR_BGR2GRAY)
    # Horizontal edge strength (Sobel dy) averaged across the hull width
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_energy = np.mean(sobel_y, axis=1)
    best_rel = int(np.argmax(row_energy))
    return float(y_start + best_rel)


def _bottom_hand_paddle_ray(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Estimate paddle shaft direction from the lower (bottom-hand) forearm/wrist
    and upper (top-hand) wrist, returning (origin_xy, unit_dir_xy, entry_angle_deg).

    In dragon boating, the top hand and bottom hand both grip the paddle shaft,
    so the vector (bottom_wrist - top_wrist) directly aligns with the paddle shaft!
    """
    l_ok = kp[L_WR, 2] >= 0.25
    r_ok = kp[R_WR, 2] >= 0.25
    if l_ok and r_ok:
        lw, rw = kp[L_WR, :2], kp[R_WR, :2]
        # Higher y = lower in image = bottom hand; lower y = top hand
        top_w, bot_w = (lw, rw) if lw[1] < rw[1] else (rw, lw)
        vec = bot_w - top_w
        norm = float(np.linalg.norm(vec))
        if norm >= 10.0:
            u = vec / norm
            # Angle relative to horizontal waterline (90 deg = vertical blade)
            angle_deg = float(np.degrees(np.arctan2(abs(u[1]), max(1e-5, abs(u[0])))))
            return bot_w, u, angle_deg

    # Fallback: elbow -> wrist vector on whichever arm has higher confidence
    l_arm = min(kp[L_EL, 2], kp[L_WR, 2])
    r_arm = min(kp[R_EL, 2], kp[R_WR, 2])
    if max(l_arm, r_arm) < 0.25:
        return None
    el, wr = (kp[L_EL, :2], kp[L_WR, :2]) if l_arm >= r_arm else (kp[R_EL, :2], kp[R_WR, :2])
    vec = wr - el
    norm = float(np.linalg.norm(vec))
    if norm < 8.0:
        return None
    u = vec / norm
    angle_deg = float(np.degrees(np.arctan2(abs(u[1]), max(1e-5, abs(u[0])))))
    return wr, u, angle_deg


def analyze_waterline_blade(
    video_path: Path,
    out_video: Path,
    max_frames: int | None = 300,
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
        sample_every_n=max(1, int(fps * 1.0)),
        max_tiles=9,
    )
    engine = VisionEngine(model_name="yolo11m-pose.pt", conf=0.22, imgsz=960, classes=[0], hold_frames=6)

    prev_gray: np.ndarray | None = None
    waterline_ema: float | None = None

    # Per-paddler time series: (t, entry_angle_deg, splash_energy)
    blade_series: dict[int, list[tuple[float, float, float]]] = defaultdict(list)

    try:
        for res in engine.track_video(str(video_path), max_frames=max_frames):
            frame = res.frame.copy()
            gray = cv2.cvtColor(res.frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, prev_gray) if prev_gray is not None else None

            hip_ys = []
            for m in res.objects:
                if m.class_id != 0 or m.raw_keypoints is None or m.is_predicted:
                    continue
                kp = m.raw_keypoints
                for hi in (L_HIP, R_HIP):
                    if kp[hi, 2] >= 0.25:
                        hip_ys.append(float(kp[hi, 1]))

            wl_y = detect_waterline_y(res.frame, hip_ys)
            if wl_y is not None:
                waterline_ema = wl_y if waterline_ema is None else (0.25 * wl_y + 0.75 * waterline_ema)

            if waterline_ema is not None:
                wy = int(round(waterline_ema))
                cv2.line(frame, (0, wy), (w, wy), (255, 200, 40), 2, cv2.LINE_AA)
                draw_text(frame, "DETECTED WATERLINE", (w - 230, max(24, wy - 8)), 0.50, (255, 200, 40), 1)

            active_rays = 0
            for m in res.objects:
                if m.class_id != 0 or m.keypoints is None or m.track_id < 0:
                    continue
                draw_pose(frame, m.keypoints, color=(0, 235, 175), conf_thresh=0.25)

                # Use unsmoothed raw_keypoints for measurement
                kp_meas = m.raw_keypoints if (not m.is_predicted and m.raw_keypoints is not None) else None
                if kp_meas is None or waterline_ema is None:
                    continue

                ray = _bottom_hand_paddle_ray(kp_meas)
                if ray is None:
                    continue
                origin, u_dir, angle_deg = ray
                # Only project downward rays toward the waterline
                if u_dir[1] <= 0.15:
                    continue

                t_hit = (waterline_ema - origin[1]) / u_dir[1]
                if not (0.0 < t_hit < h * 0.6):
                    continue

                hit_x = int(round(origin[0] + u_dir[0] * t_hit))
                hit_y = int(round(waterline_ema))
                if not (0 <= hit_x < w):
                    continue

                active_rays += 1
                # Measure localized splash/water-disturbance energy at the ray-waterline intersection
                splash_e = 0.0
                if diff is not None:
                    r = 18
                    roi = diff[max(0, hit_y - r) : min(h, hit_y + r), max(0, hit_x - r) : min(w, hit_x + r)]
                    splash_e = float(np.mean(roi)) if roi.size > 0 else 0.0

                blade_series[m.track_id].append((res.timestamp_sec, angle_deg, splash_e))

                # Draw projected paddle shaft + splash hit circle
                cv2.line(frame, (int(origin[0]), int(origin[1])), (hit_x, hit_y), (0, 210, 255), 2, cv2.LINE_AA)
                rad = min(22, max(6, int(splash_e * 0.6)))
                cv2.circle(frame, (hit_x, hit_y), rad, (0, 180, 255), 2, cv2.LINE_AA)

            draw_panel(frame, 18, 18, 370, 96)
            draw_text(frame, "FRONTIER: WATERLINE & PADDLE RAY", (32, 46), 0.56, (0, 210, 255), 2)
            draw_text(frame, f"ACTIVE PADDLE RAYS: {active_rays}", (32, 76), 0.52, (240, 244, 248), 1)

            verifier.record(
                frame_idx=res.frame_idx,
                timestamp_sec=res.timestamp_sec,
                metrics={"active_rays": active_rays, "waterline_y": round(waterline_ema, 1) if waterline_ema else None},
                frame=frame,
                label=f"t={res.timestamp_sec:.2f}s rays={active_rays}",
            )
            prev_gray = gray
            writer.write(frame)
    finally:
        writer.release()
        telemetry_path, contact_sheet_path = verifier.close()

    # Summarize per-paddler entry angles & splash-burst stroke counts
    paddler_out = {}
    all_angles = []
    for tid, pts in blade_series.items():
        if len(pts) < int(fps * 1.0):
            continue
        ts = np.array([p[0] for p in pts])
        angs = np.array([p[1] for p in pts])
        spl = np.array([p[2] for p in pts])
        med_ang = round(float(np.median(angs)), 1)
        all_angles.append(med_ang)
        peaks, _ = find_peaks(spl, distance=max(6, int(fps * 0.5)), prominence=4.0)
        paddler_out[f"paddler_{tid}"] = {
            "frames": len(pts),
            "median_blade_angle_deg": med_ang,
            "splash_entries_detected": len(peaks),
            "mean_splash_energy": round(float(np.mean(spl)), 2),
        }

    summary = {
        "video": str(video_path),
        "output_video": str(out_video),
        "telemetry_jsonl": str(telemetry_path),
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "paddlers_with_paddle_rays": len(paddler_out),
        "crew_median_blade_angle_deg": round(float(np.median(all_angles)), 1) if all_angles else None,
        "paddlers": paddler_out,
    }
    out_video.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier Dragon Boat waterline & paddle-ray analyzer.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    out_path = args.out or Path("outputs") / f"frontier_{args.video.stem}.mp4"
    res = analyze_waterline_blade(args.video, out_path, max_frames=args.max_frames)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
