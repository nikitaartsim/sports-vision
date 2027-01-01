"""Red Bull 1.82s vs Ferrari 1.97s, 4:5. Real speed with pit-stop sound, then the half-speed proof.

Run from the repo root:  .\\.venv\\Scripts\\python.exe apps\\f1_pitstop\\render_comparison.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.hud import SKELETON_EDGES  # noqa: E402
from core.tracker import VisionEngine  # noqa: E402
from PIL import ImageFont


def font(size: int, bold: bool = True):
    candidates = ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf") if bold else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()
from verify_rb_vs_ferrari import FERRARI, RB, measure  # noqa: E402

OUT = ROOT / "outputs/f1_rb_vs_ferrari_web.mp4"
FPS, W, H = 25, 1080, 1350
PANE_H = 354
BG, WHITE, GREY, DIM = (12, 14, 20), (255, 255, 255), (170, 180, 196), (38, 44, 58)
BLUE, RED, YELLOW = (57, 135, 229), (230, 103, 103), (255, 212, 0)  # RGB; blue/red pass the CVD validator on BG

# "on"/"go" are frames after the car stops. "wheels" are source-pixel centres of the two wheels visible in both clips.
# shortcut: crop, wheel positions and timings are hand-set for these two clips.
TEAMS = (
    dict(name="RED BULL", official="1.82s", color=BLUE, cfg=RB, stop=84, go=45, on=27, crop_y=72, pane_y=164, label=(786, 294), ring=46,
         wheels=((390, 210), (1500, 570)), cut=46),
    dict(name="FERRARI", official="1.97s", color=RED, cfg=FERRARI, stop=66, go=49, on=31, crop_y=82, pane_y=522, label=(318, 358), ring=34,
         wheels=((255, 127), (1205, 465)), cut=None),
)
FIRST, LAST = -6, 56
X0, X1, T_MAX = 196, 956, 2.0
# Sound comes from the Red Bull clip only, in step with its pane.
SOUND = ROOT / f"data/f1/{RB['video']}.mp4"
RATE = 44100
SPF = RATE // FPS  # audio samples per video frame


def check_timings() -> None:
    """Refuse to render numbers the template tracking does not reproduce."""
    for t in TEAMS:
        stop, go, seated = measure(t["cfg"])
        two = max(seated[n][0] for n in ("far front", "near rear")) - stop
        assert (stop, go - stop, two) == (t["stop"], t["go"], t["on"]), (t["name"], stop, go - stop, two)


def panes(t: dict) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Cropped 1080x360 frames plus their skeletons in pane pixels, indexed by frames after the stop."""
    engine = VisionEngine(model_name=str(ROOT / "yolo11m-pose.pt"), conf=0.22, imgsz=960, classes=[0], hold_frames=4)
    out = {}
    for res in engine.track_video(str(ROOT / f"data/f1/{t['cfg']['video']}.mp4"), max_frames=t["stop"] + LAST + 1):
        if res.frame_idx == t["cut"]:  # shot change: drop the old shot's tracks
            engine.reset_tracker()
            continue
        rel = res.frame_idx - t["stop"]
        if rel < FIRST:
            continue
        sw = res.frame.shape[1]
        scale = W / sw
        crop_h = round(PANE_H / scale)
        pane = cv2.resize(res.frame[t["crop_y"]:t["crop_y"] + crop_h], (W, PANE_H), interpolation=cv2.INTER_AREA)
        skels = []
        for o in res.objects:
            if o.keypoints is not None:
                k = o.keypoints.copy()
                k[:, 0] *= scale
                k[:, 1] = (k[:, 1] - t["crop_y"]) * scale
                skels.append(k)
        out[rel] = (pane, skels)
    assert len(out) == LAST - FIRST + 1, f"{t['name']}: clip too short"
    assert sum(len(s) for _, s in out.values()) > 4 * len(out), f"{t['name']}: too few skeletons"
    return out


def draw_pane(t: dict, data, rel: int) -> Image.Image:
    pane, skels = data[rel]
    img = pane.copy()
    for k in skels:
        for a, b in SKELETON_EDGES:
            if k[a, 2] >= 0.3 and k[b, 2] >= 0.3:
                p, q = (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1]))
                cv2.line(img, p, q, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.line(img, p, q, (180, 255, 90), 2, cv2.LINE_AA)
    if t["on"] <= rel < t["go"]:
        scale = W / (1920 if t["cfg"] is RB else 1280)
        for x, y in t["wheels"]:
            c = (round(x * scale), round((y - t["crop_y"]) * scale))
            cv2.circle(img, c, t["ring"], (0, 0, 0), 10, cv2.LINE_AA)
            cv2.circle(img, c, t["ring"], YELLOW[::-1], 5, cv2.LINE_AA)
    out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(out)
    state = "GONE" if rel >= t["go"] else "2 WHEELS ON" if rel >= t["on"] else "CHANGING" if rel >= 0 else "ARRIVING"
    # The name plates sit on top of each broadcast timer, which the crop would otherwise cut in half.
    x, plate = t["label"]
    d.rectangle((x, 0, x + plate, 56), fill=BG)
    d.rectangle((x, 0, x + 10, 56), fill=t["color"])
    d.text((x + plate // 2 + 5, 28), f"{t['name']}  {t['official']}", font=font(32), fill=WHITE, anchor="mm")
    sw = d.textlength(state, font=font(26))
    on = t["on"] <= rel < t["go"]
    d.rectangle((0, PANE_H - 46, sw + 36, PANE_H), fill=YELLOW if on else BG)
    d.text((18, PANE_H - 23), state, font=font(26), fill=BG if on else WHITE, anchor="lm")
    return out


def tx(sec: float) -> int:
    return round(X0 + (X1 - X0) * sec / T_MAX)


def draw_chart(d: ImageDraw.ImageDraw, rel: int, full: bool) -> None:
    """Phase timeline per team. `full` shows the finished answer; otherwise bars fill with the video."""
    now = T_MAX if full else max(0, rel) / FPS
    d.text((24, 920), "SECONDS AFTER THE CAR STOPS", font=font(24), fill=GREY, anchor="lm")
    d.rectangle((648, 910, 668, 930), fill=WHITE)
    d.text((676, 920), "until 2 wheels on", font=font(22), fill=GREY, anchor="lm")
    d.rectangle((884, 910, 904, 930), outline=WHITE, width=3)
    d.text((912, 920), "until release", font=font(22), fill=GREY, anchor="lm")

    lanes = (990, 1150)
    for sec in (0, 0.5, 1.0, 1.5, 2.0):
        d.line((tx(sec), 965, tx(sec), 1220), fill=DIM, width=1)
        d.text((tx(sec), 1240), f"{sec:g}s", font=font(22), fill=GREY, anchor="mm")
    for t, y in zip(TEAMS, lanes):
        on, go = t["on"] / FPS, t["go"] / FPS
        d.text((24, y + 26), t["name"], font=font(30), fill=WHITE, anchor="lm")
        d.rectangle((24, y + 48, 150, y + 54), fill=t["color"])
        d.rectangle((X0, y, tx(go), y + 52), outline=DIM, width=2)
        if now > 0:
            d.rectangle((X0, y, tx(min(now, on)), y + 52), fill=t["color"])
        if now > on:
            d.rectangle((tx(on) + 3, y, tx(min(now, go)), y + 52), outline=t["color"], width=4)
        if now >= on:
            d.text((tx(on) - 12, y + 26), f"{on:.2f}", font=font(34), fill=BG, anchor="rm")
        if now >= go:
            d.text(((tx(on) + tx(go)) // 2, y + 26), f"{go - on:.2f}", font=font(28), fill=WHITE, anchor="mm")
            d.text((tx(go) + 14, y + 26), t["official"], font=font(32), fill=WHITE, anchor="lm")

    rb, fe = TEAMS
    # The two gaps: between the lanes, same width, so "it never changed" is visible without reading.
    for key, note, at in (("on", "gap is already here", 31), ("go", "same at exit", fe["go"])):
        if not (full or rel >= at):
            continue
        a, b = tx(rb[key] / FPS), tx(fe[key] / FPS)
        d.rectangle((a, 1050, b, 1142), fill=(70, 60, 10))
        for x, y0 in ((a, 1042), (b, 1042)):
            for yy in range(y0, 1150, 12):
                d.line((x, yy, x, yy + 6), fill=YELLOW, width=3)
        d.rectangle(((a + b) // 2 - 48, 1060, (a + b) // 2 + 48, 1096), fill=BG)
        d.text(((a + b) // 2, 1077), f"+{(fe[key] - rb[key]) / FPS:.2f}s", font=font(28), fill=YELLOW, anchor="mm")
        right = a - 28
        d.text((right - 34, 1118), note, font=font(27), fill=YELLOW, anchor="rm")
        d.line((right - 24, 1118, a - 8, 1118), fill=YELLOW, width=5)
        d.polygon(((a - 2, 1118), (a - 18, 1108), (a - 18, 1128)), fill=YELLOW)

    if not full and 0 <= rel <= fe["go"]:
        d.line((tx(now), 960, tx(now), 1220), fill=WHITE, width=3)

    d.text((24, 1290), "Splits from 25 fps TV footage (±0.04s); 1.82s and 1.97s are official times.", font=font(22),
           fill=GREY, anchor="lm")
    d.text((24, 1322), "Compares the two wheels clearly visible in both clips. One stop per team.", font=font(22),
           fill=GREY, anchor="lm")


def frame(data, rel: int, full: bool = False) -> bytes:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 48), "Ferrari was already behind", font=font(64), fill=WHITE, anchor="lm")
    line2 = "on the two wheels we can compare."
    f2 = font(50)
    assert d.textlength(line2, font=f2) <= W - 48, "Headline line 2 clips!"
    d.text((24, 118), line2, font=f2, fill=YELLOW, anchor="lm")
    for t, frames in zip(TEAMS, data):
        img.paste(draw_pane(t, frames, rel), (0, t["pane_y"]))
    draw_chart(d, rel, full)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR).tobytes()


def soundtrack(segments: list[tuple[int, int, int]]) -> str:
    """ffmpeg filter for (source frame, source frames, output frames); 0 source frames means silence.

    Fewer source frames than output frames plays at half speed, then stays silent for the rest.
    """
    chains = []
    for i, (start, src, out) in enumerate(segments):
        if not src:
            chains.append(f"anullsrc=r={RATE}:cl=stereo,atrim=end_sample={out * SPF}[a{i}]")
            continue
        slow = out >= 2 * src
        n = (2 * src if slow else src) * SPF
        fade = RATE // 100  # 10 ms at both edges, so no cut can click
        chains.append(
            f"[1:a]aresample={RATE},atrim=start_sample={start * SPF}:end_sample={(start + src) * SPF},asetpts=PTS-STARTPTS,"
            + ("atempo=0.5," if slow else "")
            + f"apad=whole_len={n},atrim=end_sample={n},afade=t=in:ns={fade},afade=t=out:ss={n - fade}:ns={fade},"
            + f"apad=whole_len={out * SPF},atrim=end_sample={out * SPF}[a{i}]"
        )
    return ";".join(chains) + ";" + "".join(f"[a{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=0:a=1[a]"


def main() -> None:
    check_timings()
    data = [panes(t) for t in TEAMS]
    rb_on, fe_on = TEAMS[0]["on"], TEAMS[1]["on"]

    # Moving from frame 1: one real-speed pass, then half speed, pausing as each car gets its wheels.
    pauses = {rb_on: 25, fe_on: 45}  # total output frames for that source frame
    shots = [(rel, 1, False) for rel in range(FIRST, LAST + 1)]
    shots += [(rel, pauses.get(rel, 2), False) for rel in range(FIRST, LAST + 1)]
    shots.append((fe_on, 80, True))

    # Audio follows the same timeline: real speed, half speed split at each pause, silent end card.
    stop, length = TEAMS[0]["stop"], LAST - FIRST + 1
    segments = [(stop + FIRST, length, length)]
    a = FIRST
    for b in (rb_on, fe_on, LAST):
        n = b - a + 1
        segments.append((stop + a, n, 2 * n + pauses.get(b, 2) - 2))
        a = b + 1
    segments.append((0, 0, 80))
    expected = sum(n for _, n, _ in shots)
    assert sum(out for *_, out in segments) == expected, "audio and video timelines differ"

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-",
         "-i", str(SOUND), "-filter_complex", soundtrack(segments), "-map", "0:v", "-map", "[a]",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(OUT)],
        stdin=subprocess.PIPE,
    )
    for rel, n, full in shots:
        buf = frame(data, rel, full)
        for _ in range(n):
            ff.stdin.write(buf)
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")

    v, au = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(OUT)]))["streams"]
    assert (v["codec_name"], v["width"], v["height"], int(v["nb_frames"])) == ("h264", W, H, expected)
    assert au["codec_name"] == "aac" and abs(float(au["duration"]) - expected / FPS) < 0.05, au
    print(f"OK {OUT} {expected / FPS:.2f}s")


if __name__ == "__main__":
    main()
