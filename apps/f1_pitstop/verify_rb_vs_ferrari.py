"""Red Bull 1.82s (Brazil 2019) vs Ferrari 1.97s (Brazil 2018): where is the gap?

Same template tracking as verify_wheels_on.py; pixel limits scaled by 2/3 for the 720p Ferrari file.
Run from the repo root:  .\\.venv\\Scripts\\python.exe apps\\f1_pitstop\\verify_rb_vs_ferrari.py
"""

import cv2

from verify_wheels_on import CAR, FLOOR, FPS, ROOT, WHEELS, track

# shortcut: patches, reference frames and windows are hand-set per clip; a third stop needs its own.
# window end = last frame before the jacks move the car (RB 118, Ferrari 108).
RB = dict(
    video="wsCriICZ-nA", px=1.0, car=CAR, floor=FLOOR, car_range=(75, 135),
    wheels={n: (p, 102, 118) for n, p in WHEELS.items()},
)
FERRARI = dict(
    video="OAd_t4wibM0", px=2 / 3, car=(100, 920, 320, 170, 80), floor=(90, 800, 560, 80, 40), car_range=(56, 124),
    wheels={
        "far front": ((100, 185, 105, 140, 45), 90, 108),  # tyre lettering, clear of the mechanic's helmet
        "near front": ((112, 150, 420, 110, 35), 90, 112),  # top edge; ref is after jack drop, so window runs to 112
        "near rear": ((112, 1140, 420, 130, 90), 90, 108),
    },
)


def measure(c):
    cap = cv2.VideoCapture(str(ROOT / f"data/f1/{c['video']}.mp4"))
    frames = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in range(140)]
    k = c["px"]
    a, b = c["car_range"]
    car = track(frames, c["car"], a, b)
    floor = track(frames, c["floor"], a, b, pad=round(90 * k))
    assert max(abs(v) for xy in floor.values() for v in xy) <= 1, "camera moved"
    stop = next(i for i in range(a + 1, b) if abs(car[i][0] - car[i - 1][0]) < 2 * k)
    go = next(i for i in range(stop + 20, b) if car[i - 1][0] - car[i][0] > 5 * k)
    seated = {}
    for name, (patch, first, end) in c["wheels"].items():
        t = track(frames, patch, first, end, pad=round(90 * k))
        # 4 px at both resolutions would let the Ferrari wheel count earlier; both limits are printed.
        seated[name] = tuple(
            next(i for i in range(first, end) if all(max(map(abs, t[j])) <= lim for j in range(i, end)))
            for lim in (4, 4 * k)
        )
    return stop, go, seated


def main() -> None:
    res = {}
    for name, c in (("Red Bull", RB), ("Ferrari", FERRARI)):
        stop, go, seated = res[name] = measure(c)
        print(f"{name}: stop {stop}, leave {go}, total {(go - stop) / FPS:.2f}s")
        for wheel, (loose, strict) in seated.items():
            print(f"  {wheel:11s} frames {loose}-{strict}  +{(loose - stop) / FPS:.2f} to +{(strict - stop) / FPS:.2f}s")

    (rs, rg, rw), (fs, fg, fw) = res["Red Bull"], res["Ferrari"]
    assert abs((rg - rs) / FPS - 1.82) <= 0.08 and abs((fg - fs) / FPS - 1.97) <= 0.08, "disagrees with official time"
    rb_last = max(v[1] for v in rw.values()) - rs
    # Near front is hidden by a mechanic, so only the two clear wheels give Ferrari's lower bound.
    f_low = max(fw[n][0] for n in ("far front", "near rear")) - fs
    f_high = max(v[1] for v in fw.values()) - fs
    print(f"stop -> third visible wheel: RB {rb_last / FPS:.2f}s, Ferrari {f_low / FPS:.2f} to {f_high / FPS:.2f}s")
    print(f"third wheel -> leave:        RB {(rg - rs - rb_last) / FPS:.2f}s, "
          f"Ferrari {(fg - fs - f_high) / FPS:.2f} to {(fg - fs - f_low) / FPS:.2f}s")
    assert f_low > rb_last, "'Ferrari already behind at wheels-on' no longer holds"


if __name__ == "__main__":
    main()
