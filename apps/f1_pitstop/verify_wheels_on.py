"""Proof that the visible new wheels are on well before the 1.82s Red Bull stop ends.

Run from the repo root:  .\\.venv\\Scripts\\python.exe apps\\f1_pitstop\\verify_wheels_on.py
"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/f1/wsCriICZ-nA.mp4"
OUT = ROOT / "outputs/f1_wheels_on_proof.jpg"
FPS = 25

# shortcut: patches and frame numbers are hand-set for this one clip and camera; a second stop needs its own.
CAR = (100, 1230, 372, 200, 55)  # ref frame, x, y, w, h: "HONDA" lettering
FLOOR = (100, 750, 1020, 320, 55)  # control: must not move
WHEELS = {  # tyre patch cut from the fitted wheel at frame 115
    "far front": (115, 315, 175, 150, 70),
    "near front": (115, 225, 590, 70, 110),
    "near rear": (115, 1470, 500, 60, 140),
}


def track(frames, patch, first, last, pad=90):
    ref, x, y, w, h = patch
    tpl = frames[ref][y:y + h, x:x + w]
    out = {}
    for i in range(first, last):
        x0, y0 = max(0, x - pad * 3), max(0, y - pad)
        res = cv2.matchTemplate(frames[i][y0:y + h + pad, x0:x + w + pad * 3], tpl, cv2.TM_CCOEFF_NORMED)
        px, py = cv2.minMaxLoc(res)[3]
        out[i] = (x0 + px - x, y0 + py - y)
    return out


def main() -> None:
    cap = cv2.VideoCapture(str(SRC))
    color = [cap.read()[1] for _ in range(140)]
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in color]

    car = track(frames, CAR, 75, 135)
    floor = track(frames, FLOOR, 75, 135)
    assert max(abs(v) for xy in floor.values() for v in xy) <= 1, "camera moved; car track is not valid"
    stop = next(i for i in range(76, 135) if abs(car[i][0] - car[i - 1][0]) < 2)
    go = next(i for i in range(101, 135) if car[i - 1][0] - car[i][0] > 5)

    seated = {}
    for name, patch in WHEELS.items():
        t = track(frames, patch, 102, 122)
        seated[name] = next(i for i in range(102, 118) if all(max(map(abs, t[j])) <= 4 for j in range(i, 118)))  # arrives and stays

    last_on = max(seated.values())
    share = (go - last_on) / (go - stop)
    for name, i in seated.items():
        print(f"{name:11s} wheel in final position: frame {i}  +{(i - stop) / FPS:.2f}s")
    print(f"car stops frame {stop}, leaves frame {go}: {(go - stop) / FPS:.2f}s")
    print(f"stop remaining after the last visible wheel is on: {(go - last_on) / FPS:.2f}s = {share:.0%}")
    assert abs((go - stop) / FPS - 1.82) <= 0.08, "stop/go detection disagrees with the official 1.82s"
    assert 0.28 <= share <= 0.42, "headline 'about a third' no longer holds"

    tiles = []
    for i, label in ((stop, "CAR STOPS"), (last_on, "3 VISIBLE WHEELS ON"), (go, "CAR LEAVES")):
        f = color[i].copy()
        cv2.rectangle(f, (0, 930), (1920, 1080), (0, 0, 0), -1)
        cv2.putText(f, f"+{(i - stop) / FPS:.2f}s  {label}", (40, 1040), 0, 3, (255, 255, 255), 7, cv2.LINE_AA)
        tiles.append(cv2.resize(f, (960, 540)))
    cv2.imwrite(str(OUT), np.hstack(tiles))
    print(f"OK {OUT}")


if __name__ == "__main__":
    main()
