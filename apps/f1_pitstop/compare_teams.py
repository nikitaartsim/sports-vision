"""Broadcast-style 3-way side-by-side F1 pit-stop comparison (McLaren vs Red Bull vs Ferrari).

Fixes mixed-FPS drift by mapping each output timestamp `t_rel` to each source
clip's exact frame index (`round((stop_t + t_rel) * v_fps)`), and preserves
aspect ratio via letterbox-to-fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from core.hud import draw_panel, draw_text

TEAM_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "mclaren": (0, 128, 255),     # Papaya orange
    "red bull": (30, 195, 255),   # Racing yellow accent
    "ferrari": (30, 30, 235),     # Rosso Corsa
}


def _team_color(name: str) -> tuple[int, int, int]:
    key = name.lower()
    for k, col in TEAM_COLORS_BGR.items():
        if k in key:
            return col
    return (0, 210, 255)


def _fit_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize preserving aspect ratio with dark letterboxing."""
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((target_h, target_w, 3), (12, 14, 18), dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def build_side_by_side(
    team_specs: list[tuple[str, Path, Path]],
    out_path: Path,
    lead_in_sec: float = 0.6,
    duration_sec: float = 4.0,
    fps: float = 30.0,
) -> Path:
    """Composite 3 analyzed pit-stop videos side-by-side, synced at car-stop."""
    if len(team_specs) != 3:
        raise ValueError("Provide exactly 3 (team_name, video_path, json_path) tuples.")

    canvas_w, canvas_h = 1920, 1080
    header_h = 110
    footer_h = 175
    pane_w = canvas_w // 3
    pane_h = canvas_h - header_h - footer_h

    sources = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    try:
        for name, vpath, jpath in team_specs:
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open {vpath}")
            v_fps = cap.get(cv2.CAP_PROP_FPS) or fps
            stop_t = meta.get("stop_start_sec")
            if stop_t is None:
                stop_t = 0.0
            sources.append(
                {
                    "name": name,
                    "cap": cap,
                    "v_fps": v_fps,
                    "stop_t": float(stop_t),
                    "meta": meta,
                    "cur_idx": -1,
                    "last_frame": None,
                }
            )

        total_frames = int(duration_sec * fps)
        for f_idx in range(total_frames):
            t_rel = (f_idx / fps) - lead_in_sec
            canvas = np.full((canvas_h, canvas_w, 3), (14, 16, 22), dtype=np.uint8)

            # Top broadcast banner
            draw_panel(canvas, 0, 0, canvas_w, header_h, alpha=0.92, bg_color=(18, 22, 30))
            draw_text(
                canvas,
                "F1 PIT CREW STRATEGY & BOTTLENECK COMPARISON  |  SYNCED AT CAR STOP (0.00s)",
                (36, 48),
                0.85,
                (245, 248, 252),
                2,
            )
            draw_text(canvas, f"SYNC CLOCK: {t_rel:+.2f}s", (36, 86), 0.72, (0, 220, 255), 2)

            for idx, src in enumerate(sources):
                x0 = idx * pane_w
                t_src = src["stop_t"] + t_rel
                frame = src["last_frame"]

                if t_src >= 0.0:
                    target_f = int(round(t_src * src["v_fps"]))
                    if target_f != src["cur_idx"]:
                        if target_f < src["cur_idx"] or target_f > src["cur_idx"] + 5:
                            src["cap"].set(cv2.CAP_PROP_POS_FRAMES, target_f)
                            src["cur_idx"] = target_f - 1
                        while src["cur_idx"] < target_f:
                            ok, fr = src["cap"].read()
                            if not ok:
                                break
                            src["cur_idx"] += 1
                            src["last_frame"] = fr
                        frame = src["last_frame"]

                if frame is not None:
                    fitted = _fit_letterbox(frame, pane_w - 8, pane_h)
                    canvas[header_h : header_h + pane_h, x0 + 4 : x0 + pane_w - 4] = fitted

                col = _team_color(src["name"])
                cv2.rectangle(canvas, (x0 + 4, header_h), (x0 + pane_w - 4, header_h + 6), col, -1)

                meta = src["meta"]
                fy = header_h + pane_h + 8
                draw_panel(canvas, x0 + 8, fy, pane_w - 16, footer_h - 16, alpha=0.90, border_color=col)
                draw_text(canvas, src["name"].upper(), (x0 + 24, fy + 34), 0.78, col, 2)

                stop_dur = meta.get("estimated_stop_sec")
                stop_txt = f"Est. Stop: {stop_dur:.2f}s" if stop_dur is not None else "Est. Stop: N/A"
                draw_text(canvas, stop_txt, (x0 + 24, fy + 68), 0.62, (240, 244, 248), 1)

                bottleneck = meta.get("bottleneck_corner") or meta.get("highest_activity_corner") or "N/A"
                draw_text(canvas, f"Bottleneck Corner: {bottleneck}", (x0 + 24, fy + 100), 0.56, (255, 215, 110), 1)

                corners = meta.get("corner_activity_mean") or {}
                c_str = "  ".join(f"{k}:{v:.1f}" for k, v in corners.items())
                draw_text(canvas, c_str, (x0 + 24, fy + 132), 0.48, (185, 198, 212), 1)

            writer.write(canvas)
    finally:
        for src in sources:
            src["cap"].release()
        writer.release()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-way side-by-side F1 pit crew comparison video.")
    parser.add_argument("--mclaren", type=Path, required=True, help="Analyzed McLaren HUD MP4")
    parser.add_argument("--redbull", type=Path, required=True, help="Analyzed Red Bull HUD MP4")
    parser.add_argument("--ferrari", type=Path, required=True, help="Analyzed Ferrari HUD MP4")
    parser.add_argument("--out", type=Path, default=Path("outputs/f1_top3_side_by_side.mp4"))
    args = parser.parse_args()

    specs = [
        ("McLaren", args.mclaren, args.mclaren.with_suffix(".json")),
        ("Red Bull", args.redbull, args.redbull.with_suffix(".json")),
        ("Ferrari", args.ferrari, args.ferrari.with_suffix(".json")),
    ]
    out = build_side_by_side(specs, args.out)
    print(f"Rendered 3-way side-by-side comparison to {out}")


if __name__ == "__main__":
    main()
