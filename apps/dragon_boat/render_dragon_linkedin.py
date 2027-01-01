"""Render 4:5 (1080x1350) Dragon Boat LinkedIn Prototype Video:
Clean YOLO11m-Pose crew tracking + live Empty-Water Negative Control counter.

Shows why you always run a negative control in sports CV: pointing the naive
frame-diff splash detector at empty water fires 13 false 'blade entries' in 10s.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from core.hud import draw_panel, draw_pose, draw_text
from core.tracker import VisionEngine


def render_dragon_linkedin(
    video_path: Path = Path("data/dragon_boat/Oh0Excav2yw.mp4"),
    out_path: Path = Path("outputs/dragon_linkedin_4x5.mp4"),
    max_frames: int = 300,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_src = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    canvas_w, canvas_h = 1080, 1350
    vid_w = 1080
    vid_h = int(round(vid_w * (h_src / w_src)))  # 810 for 4:3
    vid_y0 = 235

    # Open-water negative control box (bottom-center empty water)
    cx_ctrl, cy_ctrl = w_src // 2, int(h_src * 0.84)
    r_ctrl = 22

    engine = VisionEngine(model_name="yolo11m-pose.pt", conf=0.22, imgsz=960, classes=[0], hold_frames=6)

    frames_buf: list[np.ndarray] = []
    ctrl_energy: list[float] = []
    prev_gray = None

    for res in engine.track_video(str(video_path), max_frames=max_frames):
        gray = cv2.cvtColor(res.frame, cv2.COLOR_BGR2GRAY)
        e = 0.0
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            roi = diff[cy_ctrl - r_ctrl : cy_ctrl + r_ctrl, cx_ctrl - r_ctrl : cx_ctrl + r_ctrl]
            e = float(np.mean(roi)) if roi.size > 0 else 0.0
        ctrl_energy.append(e)
        prev_gray = gray

        fr = res.frame.copy()
        for m in res.objects:
            if m.class_id == 0 and m.keypoints is not None:
                draw_pose(fr, m.keypoints, color=(0, 235, 175), conf_thresh=0.28)
        frames_buf.append(fr)

    # Detect false peaks on empty water using the exact same threshold as the naive splash detector
    peaks, _ = find_peaks(np.array(ctrl_energy), distance=max(6, int(fps * 0.5)), prominence=4.0)
    peak_set = set(peaks.tolist())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    scale_x = vid_w / w_src
    scale_y = vid_h / h_src
    bx1 = int((cx_ctrl - r_ctrl) * scale_x)
    by1 = int((cy_ctrl - r_ctrl) * scale_y)
    bx2 = int((cx_ctrl + r_ctrl) * scale_x)
    by2 = int((cy_ctrl + r_ctrl) * scale_y)

    false_count = 0
    flash_frames = 0

    try:
        for idx, fr in enumerate(frames_buf):
            if idx in peak_set:
                false_count += 1
                flash_frames = 6

            canvas = np.full((canvas_h, canvas_w, 3), (12, 15, 22), dtype=np.uint8)
            draw_text(canvas, "Why you always run a", (48, 86), 1.55, (255, 255, 255), 4)
            draw_text(canvas, "negative control in CV.", (48, 154), 1.55, (0, 220, 255), 4)
            draw_text(canvas, "Dragon Boat prototype  |  YOLO11-Pose + empty-water test", (48, 206), 0.72, (165, 180, 200), 2)

            v_res = cv2.resize(fr, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
            # Draw empty-water control box on the video
            box_col = (60, 80, 255) if flash_frames > 0 else (255, 195, 40)
            cv2.rectangle(v_res, (bx1, by1), (bx2, by2), box_col, 4 if flash_frames > 0 else 3)
            draw_text(v_res, "EMPTY WATER CONTROL", (max(12, bx1 - 95), max(28, by1 - 12)), 0.68, box_col, 2)
            if flash_frames > 0:
                draw_text(v_res, "FALSE 'ENTRY'!", (bx2 + 12, (by1 + by2) // 2 + 8), 0.72, (80, 100, 255), 2)
                flash_frames -= 1

            canvas[vid_y0 : vid_y0 + vid_h, 0:vid_w] = v_res

            # Bottom counter panel
            py = vid_y0 + vid_h + 22
            draw_panel(canvas, 44, py, 992, 240, alpha=0.94, bg_color=(18, 22, 32), border_color=(255, 185, 40))
            draw_text(canvas, "NAIVE SPLASH DETECTOR ON EMPTY WATER:", (76, py + 58), 0.85, (200, 212, 228), 2)
            draw_text(canvas, f"{false_count} FALSE 'PADDLE ENTRIES' IN {idx / fps:.1f}s", (76, py + 135), 1.32, (255, 195, 50), 3)
            draw_text(canvas, "Result: dropped splash metric. Next: fixed tripod + hand-labeled catches.", (76, py + 200), 0.68, (155, 170, 190), 2)
            writer.write(canvas)
    finally:
        writer.release()

    return {"output": str(out_path), "false_peaks_on_empty_water": len(peaks), "duration_sec": round(len(frames_buf) / fps, 2)}


if __name__ == "__main__":
    print(render_dragon_linkedin())
