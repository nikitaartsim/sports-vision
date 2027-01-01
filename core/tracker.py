"""Shared YOLO11 + ByteTrack detection and pose-estimation engine
with temporal EMA smoothing and missed-frame track persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # EMA-smoothed for HUD display
    keypoints: np.ndarray | None = None      # EMA-smoothed for HUD display
    raw_bbox: tuple[float, float, float, float] | None = None  # Unsmoothed for measurement
    raw_keypoints: np.ndarray | None = None                    # Unsmoothed for measurement
    is_predicted: bool = False  # True when held over during brief occlusion


@dataclass
class FrameResult:
    frame_idx: int
    timestamp_sec: float
    frame: np.ndarray
    objects: list[TrackedObject]


class _TrackState:
    def __init__(self, obj: TrackedObject, frame_idx: int) -> None:
        self.obj = obj
        self.last_seen = frame_idx

    def update(self, new_obj: TrackedObject, frame_idx: int, alpha: float) -> TrackedObject:
        old_b = np.array(self.obj.bbox, dtype=np.float32)
        new_b = np.array(new_obj.bbox, dtype=np.float32)
        sm_b = alpha * new_b + (1.0 - alpha) * old_b

        sm_kp = new_obj.keypoints
        if new_obj.keypoints is not None and self.obj.keypoints is not None:
            kp = self.obj.keypoints.copy()
            for i in range(len(kp)):
                if new_obj.keypoints[i, 2] >= 0.20:
                    if kp[i, 2] >= 0.20:
                        kp[i, 0] = alpha * new_obj.keypoints[i, 0] + (1.0 - alpha) * kp[i, 0]
                        kp[i, 1] = alpha * new_obj.keypoints[i, 1] + (1.0 - alpha) * kp[i, 1]
                    else:
                        kp[i, 0] = new_obj.keypoints[i, 0]
                        kp[i, 1] = new_obj.keypoints[i, 1]
                    kp[i, 2] = max(float(new_obj.keypoints[i, 2]), float(kp[i, 2]) * 0.85)
                else:
                    # Gently decay confidence on occluded joints instead of snapping off
                    kp[i, 2] *= 0.82
            sm_kp = kp

        self.obj = TrackedObject(
            track_id=new_obj.track_id,
            class_id=new_obj.class_id,
            class_name=new_obj.class_name,
            confidence=new_obj.confidence,
            bbox=(float(sm_b[0]), float(sm_b[1]), float(sm_b[2]), float(sm_b[3])),
            keypoints=sm_kp,
            raw_bbox=new_obj.bbox,
            raw_keypoints=new_obj.keypoints.copy() if new_obj.keypoints is not None else None,
            is_predicted=False,
        )
        self.last_seen = frame_idx
        return self.obj


class VisionEngine:
    """Wrapper around Ultralytics YOLO11 detection/pose with ByteTrack + smoothing."""

    def __init__(
        self,
        model_name: str = "yolo11m.pt",
        conf: float = 0.20,
        imgsz: int = 960,
        classes: list[int] | None = None,
        device: str | None = None,
        hold_frames: int = 8,
        ema_alpha: float = 0.55,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = conf
        self.imgsz = imgsz
        self.classes = classes
        self.device = device
        self.hold_frames = hold_frames
        self.ema_alpha = ema_alpha
        self._tracks: dict[int, _TrackState] = {}

    def reset_tracker(self) -> None:
        """Reset ByteTrack Kalman states and persistence buffer (call on shot cuts)."""
        self._tracks.clear()
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for trk in predictor.trackers:
                trk.reset()

    def track_video(
        self,
        video_path: str,
        max_frames: int | None = None,
    ) -> Iterator[FrameResult]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=self.conf,
                    imgsz=self.imgsz,
                    classes=self.classes,
                    device=self.device,
                    verbose=False,
                )
                seen_ids: set[int] = set()
                objs: list[TrackedObject] = []

                if results:
                    r = results[0]
                    names = r.names or {}
                    boxes = r.boxes
                    kpts = getattr(r, "keypoints", None)
                    kpts_data = kpts.data.cpu().numpy() if (kpts is not None and kpts.data is not None) else None

                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy().astype(int)
                        ids = (
                            boxes.id.cpu().numpy().astype(int)
                            if boxes.id is not None
                            else np.full(len(boxes), -1, dtype=int)
                        )
                        for i in range(len(boxes)):
                            tid = int(ids[i])
                            kp = kpts_data[i] if (kpts_data is not None and i < len(kpts_data)) else None
                            raw_obj = TrackedObject(
                                track_id=tid,
                                class_id=int(clss[i]),
                                class_name=str(names.get(int(clss[i]), clss[i])),
                                confidence=float(confs[i]),
                                bbox=(
                                    float(xyxy[i][0]),
                                    float(xyxy[i][1]),
                                    float(xyxy[i][2]),
                                    float(xyxy[i][3]),
                                ),
                                keypoints=kp,
                                raw_bbox=(
                                    float(xyxy[i][0]),
                                    float(xyxy[i][1]),
                                    float(xyxy[i][2]),
                                    float(xyxy[i][3]),
                                ),
                                raw_keypoints=kp.copy() if kp is not None else None,
                            )
                            if tid >= 0:
                                seen_ids.add(tid)
                                if tid in self._tracks:
                                    objs.append(self._tracks[tid].update(raw_obj, frame_idx, self.ema_alpha))
                                else:
                                    self._tracks[tid] = _TrackState(raw_obj, frame_idx)
                                    objs.append(raw_obj)
                            else:
                                objs.append(raw_obj)

                # Hold over recently seen tracks during brief occlusions
                stale_ids = []
                for tid, st in self._tracks.items():
                    if tid in seen_ids:
                        continue
                    age = frame_idx - st.last_seen
                    if age <= self.hold_frames:
                        held = TrackedObject(
                            track_id=st.obj.track_id,
                            class_id=st.obj.class_id,
                            class_name=st.obj.class_name,
                            confidence=st.obj.confidence * 0.9,
                            bbox=st.obj.bbox,
                            keypoints=st.obj.keypoints,
                            is_predicted=True,
                        )
                        objs.append(held)
                    else:
                        stale_ids.append(tid)
                for tid in stale_ids:
                    del self._tracks[tid]

                yield FrameResult(
                    frame_idx=frame_idx,
                    timestamp_sec=frame_idx / fps,
                    frame=frame,
                    objects=objs,
                )
                frame_idx += 1
        finally:
            cap.release()
