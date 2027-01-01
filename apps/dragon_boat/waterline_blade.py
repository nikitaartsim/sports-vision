"""Dragon Boat Waterline, Catch-Frame Signed Shaft Angle & Open-Water Splash Control.

Implements the 5-Expert Board's verified geometry:
1. Sloped RANSAC Waterline: samples open-water HSV color from the bottom strip of
   the frame, finds the hull-to-water transition per column, and fits a sloped
   line y = m*x + b via RANSAC (eliminates gunwale false locks & handles tilt).
2. Catch-Only Signed Shaft Angle: uses strictly two-hand grip rays
   (top_wrist -> bottom_wrist), frame-indexed with NaN gaps, and measures signed
   angle relative to the boat/waterline axis ONLY at detected catch frames.
3. Open-Water Negative Control: compares localized blade-entry motion against an
   open-water control ROI to test whether splash signal beats camera shake/wake.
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

L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12


def fit_sloped_waterline(
    frame: np.ndarray,
    paddler_hip_ys: list[float],
    n_cols: int = 40,
) -> tuple[float, float] | None:
    """Fit a sloped waterline y = m*x + b via RANSAC on the true water boundary.

    Samples open-water Lab/HSV color from the bottom 12% of the frame, then scans
    upward from the bottom of each column to find the first non-water (hull) pixel.
    """
    if not paddler_hip_ys:
        return None
    h, w = frame.shape[:2]
    med_hip = float(np.median(paddler_hip_ys))

    # Open-water reference color from bottom 12% of frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    water_band = lab[int(h * 0.88) : h, :]
    w_mean = np.mean(water_band.reshape(-1, 3), axis=0)
    w_std = np.maximum(np.std(water_band.reshape(-1, 3), axis=0), 6.0)

    # Search band: from just below median hip down to 85% of frame height
    y_top = max(0, int(med_hip + h * 0.06))
    y_bot = min(h - 1, int(h * 0.86))
    if y_bot - y_top < 20:
        return None

    xs_pts: list[float] = []
    ys_pts: list[float] = []
    col_xs = np.linspace(int(w * 0.08), int(w * 0.92), n_cols, dtype=int)

    for cx in col_xs:
        col = lab[y_top:y_bot, cx, :]
        dist = np.linalg.norm((col - w_mean) / w_std, axis=1)
        is_water = dist < 2.6
        # Scan upward from bottom of band: first sustained non-water run is the hull bottom!
        non_water_run = 0
        found_y = None
        for idx in range(len(is_water) - 1, -1, -1):
            if not is_water[idx]:
                non_water_run += 1
                if non_water_run >= 4:
                    found_y = y_top + idx + 4
                    break
            else:
                non_water_run = 0
        if found_y is not None:
            xs_pts.append(float(cx))
            ys_pts.append(float(found_y))

    if len(xs_pts) < 6:
        return None

    xs = np.array(xs_pts, dtype=np.float64)
    ys = np.array(ys_pts, dtype=np.float64)

    # Lightweight deterministic RANSAC for sloped line y = m*x + b
    rng = np.random.default_rng(0)
    best_inliers = np.zeros(len(xs), dtype=bool)
    for _ in range(80):
        i, j = rng.choice(len(xs), size=2, replace=False)
        if abs(xs[j] - xs[i]) < 20.0:
            continue
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        if abs(m) > 0.15:  # reject unrealistic >8.5 deg camera roll
            continue
        b = ys[i] - m * xs[i]
        inliers = np.abs(ys - (m * xs + b)) <= 8.0
        if int(np.sum(inliers)) > int(np.sum(best_inliers)):
            best_inliers = inliers

    if int(np.sum(best_inliers)) < 5:
        return None
    m_fit, b_fit = np.polyfit(xs[best_inliers], ys[best_inliers], 1)
    return float(m_fit), float(b_fit)


def _two_hand_paddle_ray(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Strictly two-hand grip ray (top_wrist -> bottom_wrist). No forearm fallback."""
    if kp[L_WR, 2] < 0.25 or kp[R_WR, 2] < 0.25:
        return None
    lw, rw = kp[L_WR, :2], kp[R_WR, :2]
    top_w, bot_w = (lw, rw) if lw[1] < rw[1] else (rw, lw)
    vec = bot_w - top_w
    norm = float(np.linalg.norm(vec))
    if norm < 12.0 or vec[1] <= 4.0:
        return None
    return bot_w, vec / norm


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
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    n_run = min(total_frames, max_frames) if max_frames else total_frames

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
    wl_m: float | None = None
    wl_b: float | None = None

    # Frame-indexed per-paddler records: dict[tid][frame_idx] = (signed_angle_deg, bot_wrist_x, splash_e)
    paddler_frames: dict[int, dict[int, tuple[float, float, float]]] = defaultdict(dict)
    control_splash: list[float] = []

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

            fit = fit_sloped_waterline(res.frame, hip_ys)
            if fit is not None:
                m_new, b_new = fit
                if wl_m is None:
                    wl_m, wl_b = m_new, b_new
                else:
                    wl_m = 0.25 * m_new + 0.75 * wl_m
                    wl_b = 0.25 * b_new + 0.75 * wl_b

            if wl_m is not None and wl_b is not None:
                y0, y1 = int(round(wl_b)), int(round(wl_m * (w - 1) + wl_b))
                cv2.line(frame, (0, y0), (w - 1, y1), (0, 220, 255), 2, cv2.LINE_AA)
                draw_text(frame, "WATERLINE (RANSAC)", (w - 230, max(24, y1 - 8)), 0.48, (0, 220, 255), 1)

                # Open-water negative control ROI (50px below waterline at frame center)
                if diff is not None:
                    cy_ctrl = min(h - 20, int(round(wl_m * (w * 0.5) + wl_b)) + 50)
                    cx_ctrl = w // 2
                    r = 18
                    c_roi = diff[max(0, cy_ctrl - r) : min(h, cy_ctrl + r), max(0, cx_ctrl - r) : min(w, cx_ctrl + r)]
                    if c_roi.size > 0:
                        control_splash.append(float(np.mean(c_roi)))

            active_rays = 0
            for m in res.objects:
                if m.class_id != 0 or m.keypoints is None or m.track_id < 0:
                    continue
                draw_pose(frame, m.keypoints, color=(0, 235, 175), conf_thresh=0.25)

                kp_meas = m.raw_keypoints if (not m.is_predicted and m.raw_keypoints is not None) else None
                if kp_meas is None or wl_m is None or wl_b is None:
                    continue

                ray = _two_hand_paddle_ray(kp_meas)
                if ray is None:
                    continue
                origin, u_dir = ray

                # Intersect ray (origin + t * u_dir) with sloped waterline y = wl_m * x + wl_b
                denom = u_dir[1] - wl_m * u_dir[0]
                if denom <= 0.15:
                    continue
                t_hit = (wl_m * origin[0] + wl_b - origin[1]) / denom
                if not (0.0 < t_hit < h * 0.6):
                    continue

                hit_x = int(round(origin[0] + u_dir[0] * t_hit))
                hit_y = int(round(origin[1] + u_dir[1] * t_hit))
                if not (0 <= hit_x < w and 0 <= hit_y < h):
                    continue

                # Signed shaft angle relative to the sloped waterline normal
                # 0 deg = vertical, positive = angled forward (+x), negative = angled back (-x)
                wl_angle = float(np.degrees(np.arctan(wl_m)))
                ray_from_vert = float(np.degrees(np.arctan2(u_dir[0], u_dir[1])))
                signed_angle = ray_from_vert - wl_angle

                splash_e = 0.0
                if diff is not None:
                    r = 18
                    roi = diff[max(0, hit_y - r) : min(h, hit_y + r), max(0, hit_x - r) : min(w, hit_x + r)]
                    splash_e = float(np.mean(roi)) if roi.size > 0 else 0.0

                paddler_frames[m.track_id][res.frame_idx] = (signed_angle, float(origin[0]), splash_e)
                active_rays += 1

                cv2.line(frame, (int(origin[0]), int(origin[1])), (hit_x, hit_y), (0, 210, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, (hit_x, hit_y), 8, (0, 180, 255), 2, cv2.LINE_AA)

            draw_panel(frame, 18, 18, 380, 92)
            draw_text(frame, "DRAGON BOAT: WATERLINE & CATCH RAY", (32, 46), 0.54, (0, 220, 255), 2)
            draw_text(frame, f"TWO-HAND RAYS: {active_rays}", (32, 74), 0.50, (240, 244, 248), 1)

            verifier.record(
                frame_idx=res.frame_idx,
                timestamp_sec=res.timestamp_sec,
                metrics={
                    "active_rays": active_rays,
                    "wl_y_mid": round(wl_m * (w * 0.5) + wl_b, 1) if (wl_m is not None and wl_b is not None) else None,
                    "wl_slope_deg": round(float(np.degrees(np.arctan(wl_m))), 2) if wl_m is not None else None,
                },
                frame=frame,
                label=f"t={res.timestamp_sec:.2f}s rays={active_rays}",
            )
            prev_gray = gray
            writer.write(frame)
    finally:
        writer.release()
        telemetry_path, contact_sheet_path = verifier.close()

    # Open-water negative control baseline
    ctrl_mean = round(float(np.mean(control_splash)), 2) if control_splash else 0.0
    ctrl_peaks, _ = find_peaks(np.array(control_splash), distance=max(6, int(fps * 0.5)), prominence=4.0)

    # Frame-indexed catch-only signed shaft angle (NaN on missing frames!)
    paddler_out = {}
    catch_angles_all = []
    for tid, fdict in paddler_frames.items():
        if len(fdict) < int(fps * 1.5):
            continue
        f_min, f_max = min(fdict), max(fdict)
        grid_len = f_max - f_min + 1
        ang_arr = np.full(grid_len, np.nan)
        wx_arr = np.full(grid_len, np.nan)
        spl_arr = np.full(grid_len, np.nan)
        for fi, (ang, wx, spl) in fdict.items():
            idx = fi - f_min
            ang_arr[idx] = ang
            wx_arr[idx] = wx
            spl_arr[idx] = spl

        # Detect catch frames from extreme forward wrist reach (only where valid, no bridging long gaps)
        valid_mask = ~np.isnan(wx_arr)
        wx_clean = np.where(valid_mask, wx_arr, np.nanmedian(wx_arr))
        peaks, _ = find_peaks(-wx_clean, distance=max(8, int(fps * 0.55)), prominence=12.0)
        valid_peaks = [p for p in peaks if valid_mask[p]]
        catch_angs = [float(ang_arr[p]) for p in valid_peaks if not np.isnan(ang_arr[p])]

        med_catch_ang = round(float(np.median(catch_angs)), 1) if catch_angs else None
        if med_catch_ang is not None and len(catch_angs) >= 3:
            catch_angles_all.append(med_catch_ang)

        mean_spl = round(float(np.nanmean(spl_arr)), 2)
        paddler_out[f"paddler_{tid}"] = {
            "frames_with_two_hand_ray": len(fdict),
            "catches_detected": len(catch_angs),
            "median_catch_shaft_angle_deg": med_catch_ang,
            "mean_splash_energy": mean_spl,
            "splash_vs_open_water_ratio": round(mean_spl / max(0.1, ctrl_mean), 2),
        }

    summary = {
        "video": str(video_path),
        "output_video": str(out_video),
        "telemetry_jsonl": str(telemetry_path),
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "open_water_control_mean_energy": ctrl_mean,
        "open_water_control_false_peaks": len(ctrl_peaks),
        "paddlers_with_two_hand_rays": len(paddler_out),
        "crew_median_catch_angle_deg": round(float(np.median(catch_angles_all)), 1) if catch_angles_all else None,
        "paddlers": paddler_out,
    }
    out_video.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dragon Boat sloped-RANSAC waterline & catch-only shaft angle analyzer.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    out_path = args.out or Path("outputs") / f"frontier_{args.video.stem}.mp4"
    res = analyze_waterline_blade(args.video, out_path, max_frames=args.max_frames)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
