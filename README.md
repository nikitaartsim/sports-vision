# Sports Vision Analyzer

A modular computer-vision platform for extracting verifiable biomechanics and event-timing telemetry from sports video (**YOLO11-Pose + ByteTrack + Template Tracking + OpenCV HUDs**).

## Architecture
- **`core/`** — Shared engine:
  - `tracker.py` — YOLO11 detection/pose + ByteTrack with **decoupled raw measurements (`raw_bbox`, `raw_keypoints`)** and EMA-smoothed HUD display tracks (`bbox`, `keypoints`), plus shot-cut resets.
  - `verify.py` — Zero-extra-decode `VerificationRecorder` emitting per-frame `.telemetry.jsonl` + 9-tile `.contact_sheet.jpg`.
  - `video_sourcer.py` — Automated YouTube discovery & section-trimmed downloading via `yt-dlp` + `ffmpeg`.
  - `hud.py` — Broadcast-style OpenCV HUD primitives.
- **`apps/f1_pitstop/`** — Overhead F1 pit-stop timing, template-verified wheel-seated phase splits (`verify_rb_vs_ferrari.py`), shoulder-relative crew path efficiency (`crew_path_analysis.py`), and 4:5 mobile-first LinkedIn renderers.
- **`apps/dragon_boat/`** — Side-profile paddler pose biomechanics (`analyze.py`: autocorrelation SPM, Drive-to-Recovery ratio, torso-to-arm kinetic lag, crew sync spread with strict `>=5` strokes & `15%` SPM agreement gating), wide-shot FFT cadence (`wide_cadence.py`), and **within-race median/MAD weighting** (`weighting.py`) that cancels out wind drag, current, and water depth.
- **`tools/`** — Unified Markdown coaching/telemetry report generator (`generate_report.py`).

## Verified Benchmarks (RTX 3060 6GB)
| Benchmark | Result | Verification |
| :--- | :--- | :--- |
| **F1 Template Stop Timing (Interlagos, 25fps)** | Red Bull `1.80s` vs `1.82s` official (`0.02s` err); Ferrari `1.96s` vs `1.97s` official (`0.01s` err) | `verify_rb_vs_ferrari.py` (floor patch `<= 1px`) |
| **F1 Wheels-On Phase Split (2 comparable wheels)** | Red Bull `1.08s` vs Ferrari `1.24s` (`+0.16s` gap already present on those two wheels) | `apps/f1_pitstop/verify_rb_vs_ferrari.py` |
| **Synthetic Unit Tests** | `75.0 SPM` sine exact; `4.0%` white-noise FP rate; delayed corner named | `python -m tests.test_synthetic` |

## Quick Start
Requires **Python 3.11+** and **FFmpeg** on `PATH`.
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
python -m tests.test_synthetic
python -m tests.test_weighting

# Verify Red Bull 1.82s vs Ferrari 1.97s phase split
python apps/f1_pitstop/verify_rb_vs_ferrari.py

# Run shoulder-relative crew path efficiency comparison
python -m apps.f1_pitstop.crew_path_analysis

# Analyze a side-profile Dragon Boat clip & generate Markdown report
python -m apps.dragon_boat.analyze --video data/dragon_boat/<clip>.mp4
python -m tools.generate_report --json outputs/dragon_<clip>_hud.json
```

## Known Limitations & Roadmap
- F1 wheel-seated template patches are currently per-clip; next milestone is training a lightweight **car + wheel + jack detector** and benchmarking MAE across `N >= 10` unseen stops.
- Dragon Boat biomechanics require a continuous (`>= 10s`) side-profile shot; non-side or short clips are automatically refused (`crew_timing_valid: false`).
- Note: Ultralytics YOLO is AGPL-3.0; commercial deployment requires a commercial license or Apache-2.0 ONNX/RTMPose swap.
