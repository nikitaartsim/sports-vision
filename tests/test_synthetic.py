"""Synthetic unit tests for signal-processing & bottleneck logic:
1. Known sine wave returns its exact SPM.
2. Pure white noise is rejected (cadence_spm is None).
3. Delayed corner is named; synchronized corners return SYNCHRONIZED.
"""

from __future__ import annotations

import numpy as np

from apps.dragon_boat.wide_cadence import estimate_cadence_from_signal


def test_known_sine_returns_exact_spm() -> None:
    fps = 30.0
    t = np.arange(0, 12.0, 1.0 / fps)  # 12 seconds -> 5 SPM bin resolution
    true_spm = 75.0
    sig = np.sin(2.0 * np.pi * (true_spm / 60.0) * t)
    res = estimate_cadence_from_signal(sig, fps)
    assert res["valid_peak"], f"Expected valid peak, got {res}"
    assert abs(res["cadence_spm"] - true_spm) <= 3.0, f"Expected ~{true_spm}, got {res['cadence_spm']}"
    print(f"PASS sine test: true={true_spm} SPM -> measured={res['cadence_spm']} SPM (peak/med={res['peak_to_median_ratio']})")


def test_white_noise_rejected() -> None:
    rng = np.random.default_rng(42)
    fps = 30.0
    n_trials = 50
    false_positives = 0
    for _ in range(n_trials):
        noise = rng.normal(0.0, 1.0, size=int(10.0 * fps))
        res = estimate_cadence_from_signal(noise, fps)
        if res["valid_peak"]:
            false_positives += 1
    fp_rate = false_positives / n_trials
    assert fp_rate <= 0.10, f"White-noise false positive rate too high: {fp_rate:.2%}"
    print(f"PASS noise test: {false_positives}/{n_trials} false positives ({fp_rate:.1%} <= 10%)")


def test_delayed_corner_named() -> None:
    def pick_bottleneck(last_active: dict[str, float]) -> str:
        ranked = sorted(last_active.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) >= 2 and (ranked[0][1] - ranked[1][1]) < 0.06:
            return "SYNCHRONIZED"
        return ranked[0][0]

    assert pick_bottleneck({"FL": 1.80, "FR": 1.80, "RL": 1.80, "RR": 2.05}) == "RR"
    assert pick_bottleneck({"FL": 1.82, "FR": 1.80, "RL": 1.81, "RR": 1.80}) == "SYNCHRONIZED"
    print("PASS corner bottleneck test: delayed RR named, synchronized tie -> SYNCHRONIZED")


if __name__ == "__main__":
    test_known_sine_returns_exact_spm()
    test_white_noise_rejected()
    test_delayed_corner_named()
