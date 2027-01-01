"""Full-body skeletal fatigue analyzer and 4:5 split-screen renderer for Dragon Boat erg tests.

Compares Early (0:16-0:32, video 24-40s) vs Late (1:28-1:56, video 96-124s) of a 2-minute
Dragon Boat paddle erg test (6oCzT8qp3wA.mp4, 483.1 m) using unoccluded 2D full-body pose
keypoints (left shoulder, hip, knee, elbow, wrist).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def draw_skeleton_and_angle(
    frame: np.ndarray,
    kp: np.ndarray,
    kc: np.ndarray,
    accent: tuple[int, int, int],
) -> None:
    """Draw clean near-side skeleton (left torso, arm, leg) and vertical torso-lean reference."""
    # Near-side (left) skeleton segments: torso (5-11), arm (5-7-9), leg (11-13-15)
    edges = [(5, 11), (5, 7), (7, 9), (11, 13), (13, 15)]
    for a, b in edges:
        if kc[a] > 0.35 and kc[b] > 0.35:
            p1 = tuple(kp[a].astype(int))
            p2 = tuple(kp[b].astype(int))
            cv2.line(frame, p1, p2, accent, 4, cv2.LINE_AA)
    for j in (5, 7, 9, 11, 13):
        if kc[j] > 0.35:
            cv2.circle(frame, tuple(kp[j].astype(int)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(kp[j].astype(int)), 6, accent, 2, cv2.LINE_AA)

    # Vertical reference line from left hip + live torso lean angle
    if kc[5] > 0.35 and kc[11] > 0.35:
        sh = kp[5]
        hip = kp[11]
        dx = float(hip[0] - sh[0])
        dy = float(hip[1] - sh[1])
        angle = float(np.degrees(np.arctan2(dx, dy)))
        # Dashed-style vertical line straight up from hip
        hx, hy = int(hip[0]), int(hip[1])
        top_y = max(10, int(hy - np.linalg.norm(sh - hip) * 1.1))
        cv2.line(frame, (hx, hy), (hx, top_y), (210, 215, 225), 2, cv2.LINE_AA)
        # Angle badge near shoulder
        label = f"{angle:+.0f} deg"
        bx, by = int(sh[0]) + 14, int(sh[1]) - 10
        cv2.rectangle(frame, (bx - 4, by - 22), (bx + 96, by + 6), (18, 20, 26), -1)
        cv2.rectangle(frame, (bx - 4, by - 22), (bx + 96, by + 6), accent, 2)
        cv2.putText(frame, label, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)


def render_4x5_fatigue(
    src_path: str | Path = "data/dragon_boat/6oCzT8qp3wA.mp4",
    pose_path: str | Path = "outputs/_erg_elijah/elijah_pose.json",
    out_path: str | Path = "outputs/dragon_erg_fatigue_4x5_web.mp4",
    early_start_s: float = 25.0,
    late_start_s: float = 102.0,
    duration_s: float = 12.0,
) -> Path:
    """Render a 1080x1350 (4:5) Early vs Late skeletal fatigue comparison with original audio."""
    src_path = Path(src_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = out_path.with_name(out_path.stem + "_noaudio.mp4")

    pose_data = json.loads(Path(pose_path).read_text())
    pose_by_f = {int(r["f"]): (np.array(r["kp"]), np.array(r["kc"])) for r in pose_data["rows"]}
    pose_fs = np.array(sorted(pose_by_f.keys()))

    def nearest_pose(f_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        pos = int(np.searchsorted(pose_fs, f_idx))
        cands = []
        if pos < len(pose_fs):
            cands.append(pose_fs[pos])
        if pos > 0:
            cands.append(pose_fs[pos - 1])
        best = min(cands, key=lambda x: abs(int(x) - f_idx))
        if abs(int(best) - f_idx) <= 4:
            return pose_by_f[int(best)]
        return None

    cap1 = cv2.VideoCapture(str(src_path))
    cap2 = cv2.VideoCapture(str(src_path))
    raw_fps = cap1.get(cv2.CAP_PROP_FPS) or 59.94
    out_fps = raw_fps / 2.0  # 29.97 fps
    n_out = int(duration_s * out_fps)

    f1_start = int(early_start_s * raw_fps)
    f2_start = int(late_start_s * raw_fps)
    cap1.set(cv2.CAP_PROP_POS_FRAMES, f1_start)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, f2_start)

    W, H = 1080, 1350
    panel_h = 375  # two stacked 1080x375 video panels -> 750px total
    vid1_y0 = 160
    vid2_y0 = vid1_y0 + panel_h + 14

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, out_fps, (W, H))
    font = cv2.FONT_HERSHEY_SIMPLEX

    col_early = (235, 180, 70)   # BGR sky-blue
    col_late = (80, 110, 255)    # BGR coral-red

    for i in range(n_out):
        # Advance 2 raw frames per output frame (sequential read = super fast!)
        ok1, fr1 = cap1.read()
        cap1.grab()
        ok2, fr2 = cap2.read()
        cap2.grab()
        if not ok1 or not ok2:
            break

        f1_cur = f1_start + i * 2
        f2_cur = f2_start + i * 2

        p1 = nearest_pose(f1_cur)
        if p1 is not None:
            draw_skeleton_and_angle(fr1, p1[0], p1[1], col_early)
        p2 = nearest_pose(f2_cur)
        if p2 is not None:
            draw_skeleton_and_angle(fr2, p2[0], p2[1], col_late)

        # Crop tightly around the erg + athlete (x=180..1080 -> 900px, y=40..560 -> 520px)
        # Keep top-left PiP? Better: crop x=0..1080, y=0..560 so the live erg monitor stays visible!
        c1 = cv2.resize(fr1[0:560, 0:1120], (W, panel_h))
        c2 = cv2.resize(fr2[0:560, 0:1120], (W, panel_h))

        # Overlay clean top-right badges on each panel
        for panel, title, stat, col in [
            (c1, "EARLY (0:16 - 0:32)", "1:59 /500m  |  44 SPM", col_early),
            (c2, "LATE  (1:28 - 1:56)", "2:08 /500m  |  51 SPM", col_late),
        ]:
            cv2.rectangle(panel, (W - 370, 12), (W - 14, 82), (18, 20, 26), -1)
            cv2.rectangle(panel, (W - 370, 12), (W - 14, 82), col, 2)
            cv2.putText(panel, title, (W - 354, 40), font, 0.68, col, 2, cv2.LINE_AA)
            cv2.putText(panel, stat, (W - 354, 70), font, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        canvas = np.full((H, W, 3), (18, 20, 26), dtype=np.uint8)

        # --- HEADER ---
        cv2.putText(canvas, "He paddled faster - and got slower", (44, 66), font, 1.32, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, "Skeleton tracking shows his torso collapsing forward under fatigue", (44, 112), font, 0.78, (80, 110, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "2-min Dragon Boat erg test (483.1 m, avg 2:04.2)  |  Live erg monitor top-left", (44, 146), font, 0.56, (175, 182, 195), 1, cv2.LINE_AA)

        canvas[vid1_y0 : vid1_y0 + panel_h, :] = c1
        canvas[vid2_y0 : vid2_y0 + panel_h, :] = c2

        # --- BOTTOM COMPARISON TABLE ---
        ty = vid2_y0 + panel_h + 26
        cv2.putText(canvas, "METRIC", (48, ty + 20), font, 0.60, (175, 182, 195), 2, cv2.LINE_AA)
        cv2.putText(canvas, "EARLY (0:16-0:32)", (400, ty + 20), font, 0.60, col_early, 2, cv2.LINE_AA)
        cv2.putText(canvas, "LATE (1:28-1:56)", (665, ty + 20), font, 0.60, col_late, 2, cv2.LINE_AA)
        cv2.putText(canvas, "SHIFT", (920, ty + 20), font, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (44, ty + 32), (1036, ty + 32), (55, 60, 72), 1)

        rows_data = [
            ("500m Split Pace", "~1:59", "~2:08", "+9s slower", col_late),
            ("Stroke Rate", "~44 SPM", "~51 SPM", "+7 faster", col_early),
            ("Catch Forward Lean", "~27 deg", "~33 deg", "+5 deg deeper", col_late),
            ("Exit Lay-Back", "~12 deg", "~6 deg", "half recovery", col_late),
        ]
        for idx_r, (m_name, v_early, v_late, v_shift, s_col) in enumerate(rows_data):
            ry = ty + 74 + idx_r * 66
            if idx_r % 2 == 0:
                cv2.rectangle(canvas, (38, ry - 32), (1042, ry + 22), (26, 29, 38), -1)
            cv2.putText(canvas, m_name, (48, ry), font, 0.72, (240, 244, 250), 2, cv2.LINE_AA)
            cv2.putText(canvas, v_early, (420, ry), font, 0.76, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, v_late, (685, ry), font, 0.76, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, v_shift, (880, ry), font, 0.66, s_col, 2, cv2.LINE_AA)

        # Footnote
        cv2.putText(
            canvas,
            "Unfiltered 2D pose (left shoulder-hip) | Oblique camera angles, not 3D flexion",
            (48, H - 24),
            font,
            0.48,
            (150, 158, 172),
            1,
            cv2.LINE_AA,
        )

        # Progress bar
        prog = i / max(n_out - 1, 1)
        cv2.rectangle(canvas, (0, H - 8), (int(W * prog), H), col_late, -1)

        writer.write(canvas)

    cap1.release()
    cap2.release()
    writer.release()

    # Mux with original audio from the late window
    cmd = [
        "ffmpeg", "-y",
        "-i", str(tmp_video),
        "-ss", f"{late_start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(src_path),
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
    out = render_4x5_fatigue()
    print(f"Rendered: {out}")
