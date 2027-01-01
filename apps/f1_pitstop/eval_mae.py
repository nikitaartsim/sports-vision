"""Evaluate F1 pit-stop timing MAE against ground-truth official DHL stop times."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    gt = json.loads(Path("data/f1/ground_truth.json").read_text(encoding="utf-8"))
    errors = []
    for row in gt:
        jp = Path(row["json_path"])
        if not jp.exists():
            continue
        pred = json.loads(jp.read_text(encoding="utf-8")).get("estimated_stop_sec")
        if pred is None:
            continue
        err = abs(pred - row["official_stop_sec"])
        errors.append(err)
        print(
            f"{row['team']:16s} | {row['race']:34s} | official={row['official_stop_sec']:.2f}s "
            f"| pred={pred:.2f}s | abs_err={err * 1000:.0f}ms"
        )
    if errors:
        print(f"\nMAE across {len(errors)} labeled stop(s): {np.mean(errors) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
