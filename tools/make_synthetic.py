"""Genera un mini-dataset sintético con el formato de nombres de UCF101 (v_<Clase>_gXX_cYY.avi)
para verificar que todo el flujo corre sin necesidad de descargar los 7 GB.

    python tools/make_synthetic.py --out synthetic_ucf --classes 6 --groups 14 --clips 3
    python run.py all --data synthetic_ucf --smoke --out outputs_smoke
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MOTIONS = ["MoveRight", "MoveLeft", "MoveUp", "MoveDown", "Circle", "Zoom", "Diagonal", "Blink"]


def render(motion, n, w, h, rng):
    bg = rng.integers(0, 120, 3).tolist()
    color = rng.integers(120, 255, 3).tolist()
    r = int(rng.integers(8, 16))
    cx, cy = rng.integers(r + 10, w - r - 10), rng.integers(r + 10, h - r - 10)
    frames = []
    for t in range(n):
        f = np.full((h, w, 3), bg, np.uint8)
        f += rng.integers(0, 20, (h, w, 3), dtype=np.uint8)
        a = t / (n - 1)
        x, y, rr = cx, cy, r
        if motion == "MoveRight": x = int(10 + a * (w - 20))
        elif motion == "MoveLeft": x = int(w - 10 - a * (w - 20))
        elif motion == "MoveUp": y = int(h - 10 - a * (h - 20))
        elif motion == "MoveDown": y = int(10 + a * (h - 20))
        elif motion == "Circle":
            x, y = int(w / 2 + 35 * np.cos(2 * np.pi * a)), int(h / 2 + 35 * np.sin(2 * np.pi * a))
        elif motion == "Zoom": rr = int(4 + a * 40)
        elif motion == "Diagonal": x, y = int(10 + a * (w - 20)), int(10 + a * (h - 20))
        elif motion == "Blink": rr = r if (t // 3) % 2 == 0 else 2
        cv2.circle(f, (int(x), int(y)), int(rr), color, -1)
        frames.append(f)
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="synthetic_ucf")
    p.add_argument("--classes", type=int, default=6)
    p.add_argument("--groups", type=int, default=14)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--frames", type=int, default=30)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    n = 0
    for c in MOTIONS[: a.classes]:
        d = out / c
        d.mkdir(parents=True, exist_ok=True)
        for g in range(1, a.groups + 1):
            for k in range(1, a.clips + 1):
                path = d / f"v_{c}_g{g:02d}_c{k:02d}.avi"
                vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
                for f in render(c, a.frames, 160, 120, rng):
                    vw.write(f)
                vw.release()
                n += 1
    print(f"{n} videos sintéticos en {out}")


if __name__ == "__main__":
    main()
