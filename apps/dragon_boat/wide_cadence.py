"""Wide-shot / Drone Dragon Boat Cadence (SPM) via Optical-Flow FFT with peak validity checks.

Rejects edge-bin artifacts and weak spectral peaks (returning cadence_spm=None)
instead of emitting invalid rankings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def estimate_cadence_from_signal(
    sig: np.ndarray,
    fps: float,
    min_spm: float = 45.0,
    max_spm: float = 126.0,
    min_peak_to_median: float = 8.0,
) -> dict:
    """Pure FFT cadence estimator with band-edge & SNR gating (unit-testable)."""
    sig = np.asarray(sig, dtype=np.float64)
    sig = sig - np.mean(sig)
    windowed = sig * np.hanning(len(sig))

    freqs = np.fft.rfftfreq(len(windowed), d=1.0 / fps)
    psd = np.abs(np.fft.rfft(windowed)) ** 2

    mask = (freqs >= min_spm / 60.0) & (freqs <= max_spm / 60.0)
    band_freqs = freqs[mask]
    band_psd = psd[mask]

    peak_idx = int(np.argmax(band_psd))
    peak_power = float(band_psd[peak_idx])
    med_power = float(np.median(band_psd)) or 1e-12
    peak_to_median = round(peak_power / med_power, 2)

    is_edge_bin = peak_idx == 0 or peak_idx == (len(band_psd) - 1)
    is_valid_peak = (not is_edge_bin) and (peak_to_median >= min_peak_to_median)

    cadence_spm = round(float(band_freqs[peak_idx]) * 60.0, 1) if is_valid_peak else None
    reject_reason = None
    if is_edge_bin:
        reject_reason = "spectral_peak_on_band_edge"
    elif peak_to_median < min_peak_to_median:
        reject_reason = f"weak_peak_to_median ({peak_to_median:.2f} < {min_peak_to_median})"

    return {
        "cadence_spm": cadence_spm,
        "peak_to_median_ratio": peak_to_median,
        "valid_peak": is_valid_peak,
        "reject_reason": reject_reason,
    }


def analyze_wide_lane(video_path: Path, min_spm: float = 45.0, max_spm: float = 126.0) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    prev_gray = None
    vy_signed: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (320, 96))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                vy_net = flow[..., 1] - float(np.median(flow[..., 1]))
                vy_signed.append(float(np.mean(vy_net)))
            prev_gray = gray
    finally:
        cap.release()

    if len(vy_signed) < int(fps * 2):
        raise ValueError(f"Clip too short for FFT cadence analysis ({len(vy_signed)} frames).")

    est = estimate_cadence_from_signal(np.array(vy_signed), fps, min_spm=min_spm, max_spm=max_spm)
    return {
        "video": str(video_path),
        "fps": round(fps, 2),
        "frames": len(vy_signed),
        **est,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wide-shot Dragon Boat FFT cadence extractor (with validity gating).")
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()

    results = [analyze_wide_lane(v) for v in args.videos]
    print("\n=== WIDE-SHOT CADENCE CHECK ===")
    for r in results:
        status = f"SPM={r['cadence_spm']}" if r["valid_peak"] else f"REJECTED ({r['reject_reason']})"
        print(f"  {Path(r['video']).stem:24s} | {status} | peak/med={r['peak_to_median_ratio']:.2f}")
    out_file = Path("outputs/blind_wide_ranking.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
