"""Dragon Boat Paddler Pose, Biomechanics, Crew Sync & Actionable Coaching Analyzer.

Extracts non-obvious coaching metrics from standard video using YOLO11-Pose:
1. Drive-to-Recovery Ratio (D:R) — catches blade-dragging ("mushing") vs rushed recovery.
2. Torso Hinge-to-Arm Sequencing (peak hinge velocity & kinetic lag ms) — catches "arm-paddling".
3. Seat-to-Seat Wave Propagation Delay (ms/seat bow-to-stern) — catches "caterpillar" ripple.
4. Vertical Head-Bob & Boat-Pitch Stability — separates individual bouncing from boat porpoising.
5. Stroke-Rate & Reach Fade (first-third vs last-third) — catches hidden fatigue ("chopping").
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from core.hud import draw_panel, draw_pose, draw_text
from core.tracker import VisionEngine
from core.verify import VerificationRecorder

# COCO-17 keypoint indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12


def _extract_side_metrics(
    kp: np.ndarray, side: str
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None, float]:
    """Return (reach_norm, signed_lean_deg, head_hip_dy_norm, hip_y, wrist_drop_norm, shoulder_rot_norm, min_conf)."""
    if side == "L":
        sh_i, wr_i, hip_i = LEFT_SHOULDER, LEFT_WRIST, LEFT_HIP
    else:
        sh_i, wr_i, hip_i = RIGHT_SHOULDER, RIGHT_WRIST, RIGHT_HIP

    conf = float(min(kp[sh_i, 2], kp[wr_i, 2], kp[hip_i, 2]))
    if conf < 0.25:
        return None, None, None, None, None, None, conf

    sh, wr, hip = kp[sh_i, :2], kp[wr_i, :2], kp[hip_i, :2]
    torso_len = float(np.linalg.norm(sh - hip))
    if torso_len < 6.0:
        return None, None, None, None, None, None, conf

    reach = float((wr[0] - hip[0]) / torso_len)
    vec = sh - hip
    lean_deg = float(np.degrees(np.arctan2(vec[0], max(1e-5, abs(vec[1])))))
    head_dy = float((kp[NOSE, 1] - hip[1]) / torso_len) if kp[NOSE, 2] >= 0.25 else None
    # Paddle immersion depth proxy: how far below the hip the bottom wrist plunges (+y is down)
    wrist_drop_norm = float((wr[1] - hip[1]) / torso_len)
    # Torso rotation proxy: projected horizontal shoulder separation normalized by torso length
    if kp[LEFT_SHOULDER, 2] >= 0.25 and kp[RIGHT_SHOULDER, 2] >= 0.25:
        sh_rot = float(abs(kp[LEFT_SHOULDER, 0] - kp[RIGHT_SHOULDER, 0]) / torso_len)
    else:
        sh_rot = None
    return reach, lean_deg, head_dy, float(hip[1]), wrist_drop_norm, sh_rot, conf


def _autocorr_spm(sig: np.ndarray, fps: float, min_spm: float = 35.0, max_spm: float = 115.0) -> float | None:
    """Estimate fundamental stroke rate (SPM) via normalized autocorrelation.
    More robust than bare peak-counting when 1-2 strokes are briefly occluded.
    """
    x = np.asarray(sig, dtype=np.float64) - float(np.mean(sig))
    denom = float(np.dot(x, x))
    if denom < 1e-9 or len(x) < int(fps * 2.0):
        return None
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :] / denom
    min_lag = max(2, int(round(fps * 60.0 / max_spm)))
    max_lag = min(len(ac) - 1, int(round(fps * 60.0 / min_spm)))
    if max_lag <= min_lag:
        return None
    sub = ac[min_lag : max_lag + 1]
    ac_peaks, _ = find_peaks(sub, prominence=0.05)
    if len(ac_peaks) == 0:
        return None
    best_i = int(ac_peaks[int(np.argmax(sub[ac_peaks]))])
    if float(sub[best_i]) < 0.25:
        return None
    lag = min_lag + best_i
    return round(60.0 * fps / lag, 1)


def analyze_dragon_boat(
    video_path: Path,
    out_video: Path,
    race_weight: float = 1.0,
    direction: str = "auto",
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
        sample_every_n=max(1, int(fps * 1.0)),
        max_tiles=9,
    )
    engine = VisionEngine(model_name="yolo11m-pose.pt", conf=0.20, imgsz=960, classes=[0], hold_frames=8)

    # Per track_id, store (t, reach, lean, head_dy, hip_y, conf, cx) per side
    side_data: dict[int, dict[str, list[tuple[float, float, float, float | None, float, float, float]]]] = defaultdict(
        lambda: {"L": [], "R": []}
    )
    frame_crew_hip_y: list[float] = []
    frame_torso_lens: list[float] = []

    try:
        for res in engine.track_video(str(video_path), max_frames=max_frames):
            frame = res.frame.copy()
            active_paddlers = 0
            cur_hip_ys: list[float] = []

            valid_objs = [o for o in res.objects if o.keypoints is not None and o.track_id >= 0]
            drummer_ids: set[int] = set()
            if len(valid_objs) >= 4:
                y1s = np.array([o.bbox[1] for o in valid_objs], dtype=np.float32)
                hs = np.array([o.bbox[3] - o.bbox[1] for o in valid_objs], dtype=np.float32)
                med_y1 = float(np.median(y1s))
                med_h = float(np.median(hs))
                for o in valid_objs:
                    if o.bbox[1] < med_y1 - 0.45 * med_h:
                        drummer_ids.add(o.track_id)

            for obj in valid_objs:
                if obj.track_id in drummer_ids:
                    x1, y1 = int(obj.bbox[0]), int(obj.bbox[1])
                    draw_text(frame, "DRUMMER", (x1, max(18, y1 - 6)), 0.42, (160, 170, 185), 1)
                    continue

                cx = (obj.bbox[0] + obj.bbox[2]) / 2.0
                lr, ll, lhdy, lhy, ldrop, lrot, lc = _extract_side_metrics(obj.keypoints, "L")
                rr, rl, rhdy, rhy, rdrop, rrot, rc = _extract_side_metrics(obj.keypoints, "R")

                # Exclude held-over (predicted) frames from measurement arrays; use only for HUD display
                if not obj.is_predicted:
                    if lr is not None and ll is not None and lhy is not None:
                        side_data[obj.track_id]["L"].append((res.timestamp_sec, lr, ll, lhdy, lhy, lc, cx, ldrop, lrot))
                    if rr is not None and rl is not None and rhy is not None:
                        side_data[obj.track_id]["R"].append((res.timestamp_sec, rr, rl, rhdy, rhy, rc, cx, rdrop, rrot))

                if lr is not None or rr is not None:
                    active_paddlers += 1
                    hy = lhy if (lc >= rc and lhy is not None) else rhy
                    if hy is not None:
                        cur_hip_ys.append(hy)
                    # Estimate torso length for boat-pitch normalization
                    kp = obj.keypoints
                    if kp[LEFT_SHOULDER, 2] >= 0.25 and kp[LEFT_HIP, 2] >= 0.25:
                        frame_torso_lens.append(float(np.linalg.norm(kp[LEFT_SHOULDER, :2] - kp[LEFT_HIP, :2])))

                    col = (0, 230, 180) if not obj.is_predicted else (0, 180, 140)
                    draw_pose(frame, obj.keypoints, color=col, conf_thresh=0.25)
                    lean_disp = ll if (lc >= rc and ll is not None) else (rl or 0.0)
                    x1, y1 = int(obj.bbox[0]), int(obj.bbox[1])
                    draw_text(
                        frame,
                        f"P#{obj.track_id} {lean_disp:+.0f}deg",
                        (x1, max(18, y1 - 6)),
                        0.45,
                        (255, 230, 120),
                        1,
                    )

            if len(cur_hip_ys) >= 3:
                frame_crew_hip_y.append(float(np.median(cur_hip_ys)))

            draw_panel(frame, 18, 18, 345, 118)
            draw_text(frame, "DRAGON BOAT BIOMECHANICS", (32, 44), 0.56, (0, 230, 180), 2)
            draw_text(frame, f"ACTIVE PADDLERS: {active_paddlers}", (32, 72), 0.52, (240, 244, 248), 1)
            draw_text(frame, f"RACE IMPORTANCE WEIGHT: {race_weight:.2f}x", (32, 98), 0.50, (255, 210, 100), 1)

            verifier.record(
                frame_idx=res.frame_idx,
                timestamp_sec=res.timestamp_sec,
                metrics={"active_paddlers": active_paddlers},
                frame=frame,
                label=f"t={res.timestamp_sec:.2f}s paddlers={active_paddlers}",
            )
            writer.write(frame)
    finally:
        writer.release()
        telemetry_path, contact_sheet_path = verifier.close()

    # Determine reach sign
    all_leans = [pt[2] for sides in side_data.values() for pts in sides.values() for pt in pts]
    if direction == "L->R":
        sign = 1.0
    elif direction == "R->L":
        sign = -1.0
    else:
        sign = 1.0 if (not all_leans or float(np.median(all_leans)) >= 0) else -1.0

    # Boat-pitch stability index (whole-boat vertical heave normalized by torso length)
    boat_pitch_norm = None
    if len(frame_crew_hip_y) >= 15 and frame_torso_lens:
        med_torso = float(np.median(frame_torso_lens))
        if med_torso > 5.0:
            boat_pitch_norm = round(float(np.ptp(frame_crew_hip_y) / med_torso), 3)

    paddler_metrics: dict[str, dict] = {}
    paddler_seat_x: dict[int, float] = {}
    catch_events: list[tuple[float, int]] = []
    spm_values: list[float] = []
    dr_values: list[float] = []
    lag_values: list[float] = []
    air_time_values: list[float] = []
    air_pct_values: list[float] = []
    depth_values: list[float] = []
    hinge_range_values: list[float] = []
    rot_range_values: list[float] = []
    min_frames = max(20, int(fps * 1.0))

    for tid, sides in side_data.items():
        l_pts, r_pts = sides["L"], sides["R"]
        best_side = "L" if (len(l_pts), np.mean([p[5] for p in l_pts]) if l_pts else 0) >= (
            len(r_pts), np.mean([p[5] for p in r_pts]) if r_pts else 0
        ) else "R"
        pts = sides[best_side]
        if len(pts) < min_frames:
            continue

        ts = np.array([p[0] for p in pts], dtype=np.float64)
        vals = np.array([p[1] * sign for p in pts], dtype=np.float64)
        leans = np.array([p[2] * sign for p in pts], dtype=np.float64)
        head_dys = [p[3] for p in pts if p[3] is not None]
        drops = [p[7] for p in pts if p[7] is not None]
        rots = [p[8] for p in pts if p[8] is not None]
        paddler_seat_x[tid] = float(np.median([p[6] for p in pts])) * sign

        t_grid = np.arange(ts[0], ts[-1], 1.0 / fps)
        if len(t_grid) < min_frames:
            continue
        u_vals = np.interp(t_grid, ts, vals)
        u_leans = np.interp(t_grid, ts, leans)
        win = min(11, len(u_vals) if len(u_vals) % 2 == 1 else len(u_vals) - 1)
        if win >= 5:
            smooth = savgol_filter(u_vals, win, 2)
            v_wrist = savgol_filter(u_vals, win, 2, deriv=1, delta=1.0 / fps)
            omega_torso = savgol_filter(u_leans, win, 2, deriv=1, delta=1.0 / fps)
        else:
            smooth = u_vals
            v_wrist = np.gradient(u_vals, 1.0 / fps)
            omega_torso = np.gradient(u_leans, 1.0 / fps)

        min_dist = max(6, int(round(fps * 0.54)))
        peaks, _ = find_peaks(smooth, distance=min_dist, prominence=0.14)
        catch_times = t_grid[peaks].tolist()

        for ct in catch_times:
            catch_events.append((ct, tid))

        # 1. Drive-to-Recovery Ratio, Air Time & 2. Torso-to-Arm Kinetic Sequencing
        dr_list: list[float] = []
        air_sec_list: list[float] = []
        air_pct_list: list[float] = []
        hinge_vels: list[float] = []
        kin_lags: list[float] = []
        stroke_reaches: list[float] = []

        for i in range(len(peaks) - 1):
            p1, p2 = int(peaks[i]), int(peaks[i + 1])
            if p2 - p1 < 4:
                continue
            seg = smooth[p1 : p2 + 1]
            exit_rel = int(np.argmin(seg))
            if 1 <= exit_rel <= (p2 - p1 - 1):
                t_drive = exit_rel / fps
                t_recov = (p2 - p1 - exit_rel) / fps
                t_cycle = t_drive + t_recov
                if t_recov > 0:
                    dr_list.append(t_drive / t_recov)
                    air_sec_list.append(t_recov)
                    air_pct_list.append(100.0 * t_recov / t_cycle)
                stroke_reaches.append(float(seg[0] - seg[exit_rel]))

                # Kinetic lag: peak wrist pull speed minus peak torso hinge-back speed
                drive_omega = -omega_torso[p1 : p1 + exit_rel + 1]
                drive_vw = -v_wrist[p1 : p1 + exit_rel + 1]
                if len(drive_omega) >= 2:
                    hinge_vels.append(float(np.max(drive_omega)))
                    lag_ms = (int(np.argmax(drive_vw)) - int(np.argmax(drive_omega))) * (1000.0 / fps)
                    kin_lags.append(float(lag_ms))

        dr_ratio = round(float(np.median(dr_list)), 2) if dr_list else None
        if dr_ratio is not None:
            dr_values.append(dr_ratio)
        peak_hinge = round(float(np.median(hinge_vels)), 1) if hinge_vels else None
        kin_lag = round(float(np.median(kin_lags)), 1) if kin_lags else None
        if kin_lag is not None:
            lag_values.append(kin_lag)

        # 5. Fatigue / Fade Index (when >= 4 strokes)
        reach_fade_pct = None
        if len(stroke_reaches) >= 4:
            k = max(1, len(stroke_reaches) // 3)
            r1 = float(np.median(stroke_reaches[:k]))
            r3 = float(np.median(stroke_reaches[-k:]))
            if r1 > 1e-4:
                reach_fade_pct = round(100.0 * (r3 - r1) / r1, 1)

        spm = _autocorr_spm(smooth, fps)
        if spm is None and len(catch_times) >= 2:
            avg_period = float(np.mean(np.diff(catch_times)))
            if avg_period > 0:
                spm = round(60.0 / avg_period, 1)
        if spm is not None:
            spm_values.append(spm)

        head_bob = round(float(np.std(head_dys)), 3) if len(head_dys) >= 10 else None
        air_time_sec = round(float(np.median(air_sec_list)), 3) if air_sec_list else None
        air_time_pct = round(float(np.median(air_pct_list)), 1) if air_pct_list else None
        if air_time_sec is not None:
            air_time_values.append(air_time_sec)
        if air_time_pct is not None:
            air_pct_values.append(air_time_pct)

        # Honest physical name: wrist height vs hip (not true blade immersion without waterline)
        wrist_height_vs_hip = round(float(np.percentile(drops, 90)), 3) if len(drops) >= 10 else None
        if wrist_height_vs_hip is not None:
            depth_values.append(wrist_height_vs_hip)

        # Amount of hinge (deg) & torso rotation swing (normalized shoulder projection range)
        hinge_range = round(float(np.percentile(leans, 95) - np.percentile(leans, 5)), 1)
        hinge_range_values.append(hinge_range)
        rot_range = round(float(np.percentile(rots, 95) - np.percentile(rots, 5)), 3) if len(rots) >= 10 else None
        if rot_range is not None:
            rot_range_values.append(rot_range)

        # Require >= 5 strokes before emitting per-paddler timing reliability
        has_sufficient_strokes = len(catch_times) >= 5

        paddler_metrics[f"paddler_{tid}"] = {
            "locked_side": best_side,
            "frames_tracked": len(pts),
            "strokes_detected": len(catch_times),
            "sufficient_sample": has_sufficient_strokes,
            "stroke_rate_spm": spm if has_sufficient_strokes else None,
            "air_time_sec": air_time_sec if has_sufficient_strokes else None,
            "air_time_pct": air_time_pct if has_sufficient_strokes else None,
            "wrist_height_vs_hip": wrist_height_vs_hip,
            "hinge_range_deg": hinge_range,
            "rotation_range_norm": rot_range,
            "drive_recovery_ratio": dr_ratio if has_sufficient_strokes else None,
            "peak_hinge_vel_deg_s": peak_hinge if has_sufficient_strokes else None,
            "kinetic_lag_ms": kin_lag if has_sufficient_strokes else None,
            "head_bob_norm": head_bob,
            "reach_fade_pct": reach_fade_pct,
            "avg_forward_lean_deg": round(float(np.mean(leans)), 1),
            "reach_range": round(float(np.ptp(smooth)), 3),
            "avg_catch_offset_ms": None,
        }

    # Build one `qualified` set (>= 5 catches) and compute ALL crew metrics & callouts strictly from it
    qualified_items = [(k, m) for k, m in paddler_metrics.items() if m["sufficient_sample"]]
    qualified_tids = {int(k.split("_")[1]) for k, _ in qualified_items}
    n_qualified = len(qualified_items)

    q_spms = [m["stroke_rate_spm"] for _, m in qualified_items if m["stroke_rate_spm"] is not None]
    q_drs = [m["drive_recovery_ratio"] for _, m in qualified_items if m["drive_recovery_ratio"] is not None]
    q_lags = [m["kinetic_lag_ms"] for _, m in qualified_items if m["kinetic_lag_ms"] is not None]
    q_airs = [m["air_time_sec"] for _, m in qualified_items if m["air_time_sec"] is not None]
    q_air_pcts = [m["air_time_pct"] for _, m in qualified_items if m["air_time_pct"] is not None]
    q_wrists = [m["wrist_height_vs_hip"] for _, m in qualified_items if m["wrist_height_vs_hip"] is not None]
    q_hinges = [m["hinge_range_deg"] for _, m in qualified_items if m["hinge_range_deg"] is not None]
    q_rots = [m["rotation_range_norm"] for _, m in qualified_items if m["rotation_range_norm"] is not None]
    q_reaches = [m["reach_range"] for _, m in qualified_items]

    spm_spread_ok = False
    if len(q_spms) >= 4:
        med_spm = float(np.median(q_spms))
        if med_spm > 0 and ((max(q_spms) - min(q_spms)) / med_spm) <= 0.15:
            spm_spread_ok = True

    crew_timing_valid = (n_qualified >= 4) and spm_spread_ok
    crew_avg_spm = round(float(np.median(q_spms)), 1) if crew_timing_valid else None

    # Recompute sync clusters strictly from qualified paddlers
    q_catch_events = [ev for ev in catch_events if ev[1] in qualified_tids]
    est_period = (60.0 / crew_avg_spm) if crew_avg_spm else 0.85
    cluster_window = min(0.32, 0.38 * est_period)

    sync_spreads_ms: list[float] = []
    per_paddler_offsets_ms: dict[int, list[float]] = defaultdict(list)

    if crew_timing_valid and len(q_catch_events) >= 4:
        q_catch_events.sort(key=lambda x: x[0])
        clusters: list[list[tuple[float, int]]] = []
        cur = [q_catch_events[0]]
        for ev in q_catch_events[1:]:
            anchor_t = cur[0][0]
            if (ev[0] - anchor_t) <= cluster_window and all(ev[1] != x[1] for x in cur):
                cur.append(ev)
            else:
                clusters.append(cur)
                cur = [ev]
        clusters.append(cur)

        for cl in clusters:
            if len(cl) >= 2:
                times = np.array([x[0] for x in cl], dtype=np.float64)
                med_t = float(np.median(times))
                sync_spreads_ms.append(float(np.std(times) * 1000.0))
                for t_val, tid in cl:
                    per_paddler_offsets_ms[tid].append((t_val - med_t) * 1000.0)

    # Seat-to-Seat Wave Propagation Delay (strictly from qualified paddlers)
    ordered_tids = sorted(
        [tid for tid in per_paddler_offsets_ms if tid in paddler_seat_x],
        key=lambda t: paddler_seat_x[t],
        reverse=True,
    )
    wave_delay_ms_per_seat = None
    if crew_timing_valid and len(ordered_tids) >= 4:
        ranks = np.arange(len(ordered_tids), dtype=np.float64)
        offs = np.array([float(np.mean(per_paddler_offsets_ms[t])) for t in ordered_tids], dtype=np.float64)
        var_k = float(np.var(ranks))
        if var_k > 0:
            slope = float(np.cov(ranks, offs, bias=True)[0, 1] / var_k)
            wave_delay_ms_per_seat = round(slope, 1)

    # Actionable coaching callouts (strictly from qualified paddlers)
    coaching_notes: list[str] = []
    med_reach = float(np.median(q_reaches)) if q_reaches else 0.0

    if not crew_timing_valid:
        reason = (
            f"only {n_qualified}/4 paddlers reached >=5 catches"
            if n_qualified < 4
            else f"qualified paddler SPMs disagree by >15% ({min(q_spms)}-{max(q_spms)} SPM; likely non-side view or peak-detection error)"
        )
        coaching_notes = [f"REFUSED CREW TIMING: {reason}."]
    else:
        if wave_delay_ms_per_seat is not None and abs(wave_delay_ms_per_seat) >= 12.0:
            coaching_notes.append(f"CREW WAVE SLOPE: {wave_delay_ms_per_seat:+.1f} ms/rank bow-to-stern")
        for key, m in qualified_items:
            tid = int(key.split("_")[1])
            if tid in per_paddler_offsets_ms:
                avg_off = round(float(np.mean(per_paddler_offsets_ms[tid])), 1)
                m["avg_catch_offset_ms"] = avg_off
                if abs(avg_off) >= 40.0:
                    timing_word = "LATE" if avg_off > 0 else "EARLY"
                    coaching_notes.append(f"{key}: catching {abs(avg_off):.0f}ms {timing_word} vs crew median")
            if m["drive_recovery_ratio"] is not None:
                if m["drive_recovery_ratio"] > 0.65:
                    coaching_notes.append(f"{key}: high D:R ({m['drive_recovery_ratio']})")
                elif m["drive_recovery_ratio"] < 0.35:
                    coaching_notes.append(f"{key}: low D:R ({m['drive_recovery_ratio']})")
            if m["kinetic_lag_ms"] is not None and m["kinetic_lag_ms"] < -15.0:
                coaching_notes.append(f"{key}: negative kinetic lag ({m['kinetic_lag_ms']}ms)")
            if med_reach > 0 and m["reach_range"] < med_reach * 0.72:
                coaching_notes.append(
                    f"{key}: low reach ({m['reach_range']:.2f} vs qualified median {med_reach:.2f} torso lengths)"
                )

    summary = {
        "video": str(video_path),
        "output_video": str(out_video),
        "telemetry_jsonl": str(telemetry_path),
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path else None,
        "race_importance_weight": race_weight,
        "paddlers_analyzed": len(paddler_metrics),
        "paddlers_with_5plus_strokes": n_qualified,
        "crew_timing_valid": crew_timing_valid,
        "crew_avg_spm": crew_avg_spm,
        "crew_air_time_sec": round(float(np.median(q_airs)), 3) if (crew_timing_valid and q_airs) else None,
        "crew_air_time_pct": round(float(np.median(q_air_pcts)), 1) if (crew_timing_valid and q_air_pcts) else None,
        "crew_wrist_height_vs_hip": round(float(np.median(q_wrists)), 3) if (crew_timing_valid and q_wrists) else None,
        "crew_hinge_range_deg": round(float(np.median(q_hinges)), 1) if (crew_timing_valid and q_hinges) else None,
        "crew_rotation_range_norm": round(float(np.median(q_rots)), 3) if (crew_timing_valid and q_rots) else None,
        "crew_sync_spread_ms": round(float(np.mean(sync_spreads_ms)), 1) if (crew_timing_valid and sync_spreads_ms) else None,
        "crew_drive_recovery_ratio": round(float(np.median(q_drs)), 2) if (crew_timing_valid and q_drs) else None,
        "crew_kinetic_lag_ms": round(float(np.median(q_lags)), 1) if (crew_timing_valid and q_lags) else None,
        "wave_delay_ms_per_seat": wave_delay_ms_per_seat,
        "boat_pitch_norm": boat_pitch_norm if crew_timing_valid else None,
        "coaching_callouts": coaching_notes,
        "paddlers": paddler_metrics,
    }
    out_video.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a Dragon Boat video for biomechanics & crew sync.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--race-weight", type=float, default=1.0)
    parser.add_argument("--direction", choices=["auto", "L->R", "R->L"], default="auto")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    out_path = args.out or Path("outputs") / f"dragon_{args.video.stem}_hud.mp4"
    summary = analyze_dragon_boat(
        args.video,
        out_path,
        race_weight=args.race_weight,
        direction=args.direction,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
