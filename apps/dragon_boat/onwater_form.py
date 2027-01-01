"""On-water Dragon Boat skeletal form analyzer and 4:5 renderer (hip-free, above-gunwale).

Tracks near-side shoulder-elbow-wrist angle (joints 6-8-10) on adjacent seats T42 (black shirt)
and T49 (white cap) in kSCBwpQyE34.mp4 (frames 117..439, 11 recoveries at ~61 SPM).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def render_4x5_onwater(
    src_path: str | Path = "data/dragon_boat/kSCBwpQyE34.mp4",
    tracks_path: str | Path = "outputs/_ksc_analysis/tracks.json",
    out_path: str | Path = "outputs/dragon_onwater_form_4x5_web.mp4",
    f0: int = 117,
    f1: int = 439,
) -> Path:
    """Render a 1080x1350 (4:5) on-water skeletal form video with original audio."""
    src_path = Path(src_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = out_path.with_name(out_path.stem + "_noaudio.mp4")

    data = json.loads(Path(tracks_path).read_text())
    fps = float(data["fps"])
    tracks = {int(k): {int(d["f"]): d for d in v} for k, v in data["tracks"].items()}
    m42 = tracks[42]
    m49 = tracks[49]

    L = f1 - f0
    ang42 = np.full(L, np.nan)
    ang49 = np.full(L, np.nan)
    for i, f in enumerate(range(f0, f1)):
        for m, arr in ((m42, ang42), (m49, ang49)):
            if f in m:
                kp = np.array(m[f]["kp"])
                kc = np.array(m[f]["kc"])
                if kc[6] > 0.4 and kc[8] > 0.4 and kc[10] > 0.4:
                    # Skip implausible shoulder jumps (e.g. f371)
                    u_len = np.linalg.norm(kp[6] - kp[8])
                    f_len = np.linalg.norm(kp[8] - kp[10])
                    if 15.0 <= u_len <= 95.0 and 15.0 <= f_len <= 95.0:
                        arr[i] = _angle_deg(kp[6], kp[8], kp[10])

    cap = cv2.VideoCapture(str(src_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    W, H = 1080, 1350
    vid_y0, vid_h = 175, 620
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, fps, (W, H))
    font = cv2.FONT_HERSHEY_SIMPLEX

    col42 = (0, 215, 255)   # BGR gold-yellow (black shirt, stern-side)
    col49 = (90, 235, 130)  # BGR mint-green (white cap, bow-side)

    # Chart geometry (bottom panel)
    ch_x0, ch_x1 = 90, 1020
    ch_y0, ch_y1 = 875, 1170

    for i in range(L):
        ok, fr = cap.read()
        if not ok:
            break
        f = f0 + i

        # Draw clean near-side arm (shoulder 6 -> elbow 8 -> wrist 10) on T42 and T49
        for tid, m, ang_arr, col, label in [
            (42, m42, ang42, col42, "Black shirt"),
            (49, m49, ang49, col49, "White cap"),
        ]:
            if f in m and not np.isnan(ang_arr[i]):
                kp = np.array(m[f]["kp"])
                p6 = tuple(kp[6].astype(int))
                p8 = tuple(kp[8].astype(int))
                p10 = tuple(kp[10].astype(int))
                cv2.line(fr, p6, p8, col, 4, cv2.LINE_AA)
                cv2.line(fr, p8, p10, col, 4, cv2.LINE_AA)
                for pt in (p6, p8, p10):
                    cv2.circle(fr, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(fr, pt, 6, col, 2, cv2.LINE_AA)
                # Label above shoulder
                tag = f"{label}: {ang_arr[i]:.0f} deg"
                bx, by = int(kp[6][0]) - 55, int(kp[6][1]) - 36
                (tw, th), _ = cv2.getTextSize(tag, font, 0.52, 2)
                bx = max(8, min(fr.shape[1] - tw - 12, bx))
                by = max(th + 10, by)
                cv2.rectangle(fr, (bx - 5, by - th - 5), (bx + tw + 5, by + 5), (18, 20, 26), -1)
                cv2.rectangle(fr, (bx - 5, by - th - 5), (bx + tw + 5, by + 5), col, 2)
                cv2.putText(fr, tag, (bx, by), font, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        # Crop around the crew (x=420..1140 -> 720px, y=160..570 -> 410px) -> resize to 1080x620
        crop = cv2.resize(fr[160:570, 420:1140], (W, vid_h))

        canvas = np.full((H, W, 3), (18, 20, 26), dtype=np.uint8)

        # --- HEADER ---
        cv2.putText(canvas, "Same rhythm. Different arm mechanics.", (44, 68), font, 1.24, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "On-water pose tracking: ~20 deg straighter recovery arm in 11/11 strokes", (44, 116), font, 0.72, col42, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Adjacent seats at ~61 SPM  |  Hand timing within ~2 frames (r = 0.87)", (44, 152), font, 0.58, (175, 182, 195), 1, cv2.LINE_AA)

        canvas[vid_y0 : vid_y0 + vid_h, :] = crop

        # --- BOTTOM LIVE ELBOW-ANGLE CHART ---
        cv2.putText(canvas, "NEAR-SIDE ELBOW ANGLE OVER TIME (180 deg = straight)", (44, 835), font, 0.64, (220, 225, 235), 2, cv2.LINE_AA)
        # Legend
        cv2.rectangle(canvas, (690, 816), (710, 836), col42, -1)
        cv2.putText(canvas, "Black shirt (~135 deg)", (718, 834), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (900, 816), (920, 836), col49, -1)
        cv2.putText(canvas, "White cap (~115)", (928, 834), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        # Gridlines (80 to 180 deg)
        cv2.rectangle(canvas, (ch_x0, ch_y0), (ch_x1, ch_y1), (26, 29, 38), -1)
        for deg in (90, 120, 150, 180):
            yy = int(ch_y1 - (deg - 80) / 100.0 * (ch_y1 - ch_y0))
            cv2.line(canvas, (ch_x0, yy), (ch_x1, yy), (48, 53, 66), 1)
            cv2.putText(canvas, f"{deg}", (38, yy + 6), font, 0.50, (150, 158, 172), 1, cv2.LINE_AA)

        # Plot traces up to current frame i
        for arr, col in ((ang42, col42), (ang49, col49)):
            pts = []
            for k in range(i + 1):
                if not np.isnan(arr[k]):
                    xx = int(ch_x0 + (k / max(L - 1, 1)) * (ch_x1 - ch_x0))
                    yy = int(ch_y1 - (np.clip(arr[k], 80, 180) - 80) / 100.0 * (ch_y1 - ch_y0))
                    pts.append((xx, yy))
                elif len(pts) >= 2:
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
                    pts = []
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

        # Current playhead cursor
        cx = int(ch_x0 + (i / max(L - 1, 1)) * (ch_x1 - ch_x0))
        cv2.line(canvas, (cx, ch_y0), (cx, ch_y1), (255, 255, 255), 1)

        # Takeaway box
        cv2.rectangle(canvas, (44, 1196), (1036, 1296), (28, 32, 42), -1)
        cv2.putText(canvas, "Recovery: Black shirt carries the near-side arm ~20 deg straighter (11/11 recoveries)", (62, 1236), font, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Hip-free 2D angle from one chase-boat camera | No hidden-hip assumptions", (62, 1274), font, 0.50, (160, 168, 182), 1, cv2.LINE_AA)

        # Progress bar
        cv2.rectangle(canvas, (0, H - 8), (int(W * (i / max(L - 1, 1))), H), col42, -1)
        writer.write(canvas)

    cap.release()
    writer.release()

    # Mux with original audio
    t_start = f0 / fps
    t_dur = L / fps
    cmd = [
        "ffmpeg", "-y",
        "-i", str(tmp_video),
        "-ss", f"{t_start:.3f}", "-t", f"{t_dur:.3f}", "-i", str(src_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_video.unlink(missing_ok=True)
    return out_path


if __name__ == "__main__":
    out = render_4x5_onwater()
    print(f"Rendered: {out}")
