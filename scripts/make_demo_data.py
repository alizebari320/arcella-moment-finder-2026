#!/usr/bin/env python3
"""Create small synthetic demo clips (no internet, no external assets).

Each clip is 30 s of six 5-second "scenes" with distinct colours and shapes plus a
burned-in caption, so the demo works even before real footage is indexed.

    python scripts/make_demo_data.py --out data/videos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.media.ingest import write_test_video  # noqa: E402


def scene_frame(bg: tuple[int, int, int], shape: str, fg: tuple[int, int, int], label: str, motion: bool):
    def make(t: float, idx: int) -> np.ndarray:
        frame = np.full((240, 320, 3), bg, dtype=np.uint8)
        # subtle gradient so the encoder sees texture, not a flat colour
        ramp = np.linspace(0, 30, 320, dtype=np.float32)[None, :, None]
        frame = np.clip(frame.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
        cx = 160 + (int(90 * np.sin(t * 1.2)) if motion else 0)
        cy = 120
        if shape == "circle":
            cv2.circle(frame, (cx, cy), 52, fg, -1)
        elif shape == "square":
            cv2.rectangle(frame, (cx - 48, cy - 48), (cx + 48, cy + 48), fg, -1)
        elif shape == "triangle":
            pts = np.array([[cx, cy - 55], [cx - 55, cy + 45], [cx + 55, cy + 45]], np.int32)
            cv2.fillPoly(frame, [pts], fg)
        elif shape == "stripes":
            for x in range(0, 320, 40):
                cv2.rectangle(frame, (x, 0), (x + 20, 240), fg, -1)
        elif shape == "lines":
            for y in range(0, 240, 30):
                cv2.line(frame, (0, y), (320, y), fg, 3)
        cv2.putText(frame, label, (10, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    return make


SCENES = [
    ("red circle", (30, 30, 30), "circle", (0, 0, 220), True),
    ("blue square", (30, 30, 30), "square", (220, 60, 20), True),
    ("green triangle", (25, 35, 25), "triangle", (40, 180, 40), False),
    ("yellow stripes", (25, 25, 35), "stripes", (0, 210, 230), False),
    ("white lines", (20, 20, 20), "lines", (240, 240, 240), True),
    ("dark screen", (5, 5, 5), "circle", (15, 15, 15), False),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/videos")
    ap.add_argument("--seconds-per-scene", type=float, default=5.0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for clip_i in range(2):
        scenes = []
        for name, bg, shape, fg, motion in SCENES:
            scenes.append((args.seconds_per_scene, scene_frame(bg, shape, fg, name, motion)))
        path = out / f"demo_clip_{clip_i + 1}.mp4"
        write_test_video(path, scenes, fps=25, with_audio=False)
        print(f"wrote {path} ({sum(s for s, _ in scenes):.0f}s, {len(SCENES)} scenes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
