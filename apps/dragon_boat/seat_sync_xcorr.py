"""Camera-pan-invariant, seat-locked Dragon Boat biomechanics via cross-correlation.

Solves ByteTrack ID fragmentation and camera-pan drift by:
1. Using strictly body-relative coordinates (torso lean angle & wrist-to-hip reach),
   which are 100% invariant to camera pan and boat translation.
2. Clustering near-side (largest unoccluded) paddlers into stable bow-to-stern
   physical seat slots (Seat 1 .. Seat K) per frame.
3. Computing normalized cross-correlation (with parabolic sub-frame interpolation)
   of each seat's torso-lean & reach waveform against the Stroke Seat (Seat 1)
   over the full clip, reporting both timing lag (ms) and correlation confidence (r).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from core.tracker import VisionEngine

L_SH, R_SH = 5, 6
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12


def _extract_body_relative(kp: np.ndarray) -> tuple[float, float] | None:
    """Return (torso_lean_deg, wrist_reach_norm) using higher-conf side. 100% pan-invariant."""
    l_c = min(kp[L_SH, 2], kp[L_HIP, 2], kp[L_WR, 2])
    r_c = min(kp[R_SH, 2], kp[R_HIP, 2], kp[R_WR, 2])
    if max(l_c, r_c) < 0.30:
        return None
    if l_c >= r_c:
        sh, hip, wr = kp[L_SH, :2], kp[L_HIP, :2], kp[L_WR, :2]
    else:
        sh, hip, wr = kp[R_SH, :2], kp[R_HIP, :2], kp[R_WR, :2]
    torso = float(np.linalg.norm(sh - hip))
    if torso < 12.0:
        return None
    # Positive lean = leaning left (bow is on left in Oh0Excav2yw)
    lean = float(np.degrees(np.arctan2(hip[0] - sh[0], max(1e-5, hip[1] - sh[1]))))
    reach = float((hip[0] - wr[0]) / torso)
    return lean, reach


def _xcorr_lag_ms(ref: np.ndarray, sig: np.ndarray, fps: float, max_lag_sec: float = 0.35) -> tuple[float, float]:
    """Compute sub-frame lag (ms, positive = sig is LATE vs ref) and Pearson r."""
    mask = ~np.isnan(ref) & ~np.isnan(sig)
    if int(np.sum(mask)) < int(fps * 3.0):
        return float("nan"), 0.0
    a = np.where(mask, ref - np.nanmean(ref), 0.0)
    b = np.where(mask, sig - np.nanmean(sig), 0.0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return float("nan"), 0.0

    max_l = int(round(max_lag_sec * fps))
    best_r = -1.0
    best_lag = 0
    rs = []
    lags = list(range(-max_l, max_l + 1))
    for lag in lags:
        if lag >= 0:
            x, y = a[: len(a) - lag] if lag > 0 else a, b[lag:]
        else:
            x, y = a[-lag:], b[: len(b) + lag]
        r = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        rs.append(r)
        if r > best_r:
            best_r = r
            best_lag = lag

    # Parabolic sub-frame refinement around best_lag
    idx = lags.index(best_lag)
    sub_lag = float(best_lag)
    if 0 < idx < len(rs) - 1:
        y0, y1, y2 = rs[idx - 1], rs[idx], rs[idx + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            sub_lag += (y0 - y2) / denom

    return round(sub_lag * 1000.0 / fps, 1), round(best_r, 3)


def run_seat_sync(video_path: Path, n_seats: int = 5, max_frames: int = 600) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    engine = VisionEngine(model_name="yolo11m-pose.pt", conf=0.25, imgsz=960, classes=[0], hold_frames=0)

    # Collect near-side paddlers per frame: (cx, bbox_area, lean, reach)
    per_frame: list[list[tuple[float, float, float, float]]] = []
    for res in engine.track_video(str(video_path), max_frames=max_frames):
        row = []
        for m in res.objects:
            if m.class_id != 0 or m.raw_keypoints is None:
                continue
            br = _extract_body_relative(m.raw_keypoints)
            if br is None:
                continue
            x1, y1, x2, y2 = m.raw_bbox or m.bbox
            area = (x2 - x1) * (y2 - y1)
            row.append(((x1 + x2) / 2.0, area, br[0], br[1]))
        # Keep top `n_seats` largest (unoccluded near-side) paddlers, ordered left-to-right (bow -> stern)
        if len(row) >= n_seats:
            row.sort(key=lambda r: r[1], reverse=True)
            near = sorted(row[:n_seats], key=lambda r: r[0])
            per_frame.append(near)
        else:
            per_frame.append([])

    T = len(per_frame)
    leans = np.full((n_seats, T), np.nan)
    reaches = np.full((n_seats, T), np.nan)
    for t, near in enumerate(per_frame):
        if len(near) == n_seats:
            for s in range(n_seats):
                leans[s, t] = near[s][2]
                reaches[s, t] = near[s][3]

    # Estimate crew SPM from Seat 1's autocorrelation
    s0 = leans[0].copy()
    valid0 = ~np.isnan(s0)
    s0_fill = np.interp(np.arange(T), np.where(valid0)[0], s0[valid0]) if np.sum(valid0) > 30 else np.zeros(T)
    s0_sm = savgol_filter(s0_fill, 11, 2)
    ac = np.correlate(s0_sm - np.mean(s0_sm), s0_sm - np.mean(s0_sm), mode="full")[T - 1 :]
    ac /= (ac[0] + 1e-9)
    min_l, max_l = int(fps * 60 / 100), int(fps * 60 / 35)
    pks, _ = find_peaks(ac[min_l:max_l], prominence=0.05)
    crew_spm = round(60.0 * fps / (min_l + int(pks[np.argmax(ac[min_l:max_l][pks])])), 1) if len(pks) else None

    seats_out = {}
    for s in range(n_seats):
        lag_ms, r_val = _xcorr_lag_ms(leans[0], leans[s], fps) if s > 0 else (0.0, 1.0)
        v_lean = leans[s][~np.isnan(leans[s])]
        v_reach = reaches[s][~np.isnan(reaches[s])]
        seats_out[f"seat_{s + 1}"] = {
            "valid_frames": int(len(v_lean)),
            "lag_vs_seat1_ms": lag_ms,
            "xcorr_r": r_val,
            "hinge_range_deg": round(float(np.percentile(v_lean, 95) - np.percentile(v_lean, 5)), 1) if len(v_lean) > 20 else None,
            "reach_range_torso": round(float(np.percentile(v_reach, 95) - np.percentile(v_reach, 5)), 2) if len(v_reach) > 20 else None,
        }

    out = {
        "video": str(video_path),
        "fps": round(fps, 2),
        "frames_processed": T,
        "frames_with_all_seats": int(sum(1 for r in per_frame if len(r) == n_seats)),
        "crew_spm_autocorr": crew_spm,
        "seats": seats_out,
    }
    Path("outputs/dragon_seat_xcorr.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_seat_sync(Path("data/dragon_boat/Oh0Excav2yw.mp4"))
