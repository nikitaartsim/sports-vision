"""Lightweight per-frame telemetry logger and keyframe contact-sheet generator.

Enables both automated assertions (via `<out>.telemetry.jsonl`) and instant
1-image visual verification (via `<out>.contact_sheet.jpg`) with zero extra
video decoding.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class VerificationRecorder:
    """Records per-frame JSONL telemetry and captures keyframes for a contact sheet."""

    def __init__(
        self,
        out_prefix: Path,
        sample_every_n: int = 15,
        max_tiles: int = 9,
        tile_size: tuple[int, int] = (480, 270),
    ) -> None:
        self.telemetry_path = Path(f"{out_prefix}.telemetry.jsonl")
        self.contact_sheet_path = Path(f"{out_prefix}.contact_sheet.jpg")
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.telemetry_path.open("w", encoding="utf-8")
        self.sample_every_n = max(1, sample_every_n)
        self.max_tiles = max_tiles
        self.tile_size = tile_size
        self._tiles: list[np.ndarray] = []

    def record(
        self,
        frame_idx: int,
        timestamp_sec: float,
        metrics: dict,
        frame: np.ndarray | None = None,
        force_capture: bool = False,
        label: str | None = None,
    ) -> None:
        entry = {"f": frame_idx, "t": round(timestamp_sec, 3), **metrics}
        self._fp.write(json.dumps(entry) + "\n")

        if frame is not None and len(self._tiles) < self.max_tiles:
            if force_capture or (frame_idx % self.sample_every_n == 0):
                tile = cv2.resize(frame, self.tile_size, interpolation=cv2.INTER_AREA)
                stamp = label or f"f={frame_idx} t={timestamp_sec:.2f}s"
                cv2.rectangle(tile, (0, 0), (min(self.tile_size[0], len(stamp) * 10 + 16), 26), (12, 14, 20), -1)
                cv2.putText(
                    tile,
                    stamp,
                    (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 230, 255),
                    1,
                    cv2.LINE_AA,
                )
                self._tiles.append(tile)

    def close(self) -> tuple[Path, Path | None]:
        self._fp.close()
        if not self._tiles:
            return self.telemetry_path, None

        cols = 3
        rows = int(np.ceil(len(self._tiles) / cols))
        tw, th = self.tile_size
        sheet = np.full((rows * th, cols * tw, 3), (18, 20, 26), dtype=np.uint8)
        for idx, tile in enumerate(self._tiles):
            r, c = divmod(idx, cols)
            sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile

        cv2.imwrite(str(self.contact_sheet_path), sheet)
        return self.telemetry_path, self.contact_sheet_path
