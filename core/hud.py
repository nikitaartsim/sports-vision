"""Broadcast-style OpenCV HUD rendering helpers."""

from __future__ import annotations

import cv2
import numpy as np

# COCO 17-keypoint upper-body & full-body skeleton connections
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # shoulders & arms
    (5, 11), (6, 12), (11, 12),               # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
]


def draw_panel(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    alpha: float = 0.72,
    bg_color: tuple[int, int, int] = (18, 20, 26),
    border_color: tuple[int, int, int] = (70, 80, 95),
) -> None:
    """Draw a sleek translucent HUD panel."""
    h_img, w_img = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)


def draw_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.6,
    color: tuple[int, int, int] = (240, 244, 248),
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_pose(
    frame: np.ndarray,
    keypoints: np.ndarray,
    color: tuple[int, int, int] = (0, 230, 180),
    conf_thresh: float = 0.35,
) -> None:
    """Draw COCO-17 pose skeleton."""
    for a, b in SKELETON_EDGES:
        if keypoints[a, 2] >= conf_thresh and keypoints[b, 2] >= conf_thresh:
            pt1 = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pt2 = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)
    for i in range(5, len(keypoints)):
        if keypoints[i, 2] >= conf_thresh:
            pt = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_progress_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    fill_color: tuple[int, int, int] = (0, 210, 255),
) -> None:
    ratio = max(0.0, min(1.0, ratio))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (55, 62, 74), -1)
    fill_w = int(w * ratio)
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), fill_color, -1)
