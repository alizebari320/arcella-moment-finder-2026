"""Procedural clip-art renderer for the Arcella Kaggle corpus.

Why synthesise at all: the challenge forbids cloud APIs and the machine is offline,
so there is no lawful way to fetch a large natural-video dataset from here. What we
*can* build is a deterministic, fully-controlled corpus where the answer for every
question is known exactly. That is what a model needs at the start of training:
clean labels, no annotation noise, and enough compositional variety to stop
memorisation.

The renderer is pure OpenCV vector drawing — no downloaded assets, no faces.
"""

from __future__ import annotations

import cv2
import numpy as np

from .scenes import COLORS, SceneSpec

W, H = 320, 240

# Background palettes keyed by time of day: (sky_top, sky_bottom, ground) in BGR.
_TIME_SKY = {
    "day": ((235, 200, 140), (255, 240, 200), (110, 150, 95)),
    "morning": ((240, 205, 160), (255, 245, 215), (105, 140, 90)),
    "evening": ((90, 110, 200), (150, 170, 235), (70, 95, 65)),
    "night": ((45, 25, 12), (85, 55, 25), (35, 45, 30)),
}

# Distinct ground/backdrop treatments per place.
_PLACE_HINTS = {
    "road": "asphalt",
    "field": "grass",
    "forest": "trees",
    "beach": "sand",
    "sky": "clouds",
    "room": "wall",
}


def _bgr(color_name: str, rng: np.random.Generator) -> tuple[int, int, int]:
    """Subject colour with small luminance jitter so the encoder sees variety."""
    base = np.asarray(COLORS[color_name], dtype=np.float32)
    jitter = rng.uniform(0.82, 1.18)
    return tuple(int(v) for v in np.clip(base * jitter, 0, 255))


def draw_background(spec: SceneSpec, rng: np.random.Generator) -> np.ndarray:
    """Vertical sky gradient plus a horizon band per place/time."""
    top, bottom, ground = _TIME_SKY[spec.time]
    grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    sky = np.asarray(top, dtype=np.float32)[None, None, :] * (1 - grad) + \
          np.asarray(bottom, dtype=np.float32)[None, None, :] * grad
    frame = np.repeat(sky, W, axis=1).astype(np.uint8)

    horizon = int(H * (0.62 + 0.04 * rng.standard_normal()))
    hint = _PLACE_HINTS.get(spec.place, "grass")

    if hint == "asphalt":
        g = np.asarray(ground, dtype=np.float32)
        frame[horizon:] = g[None, None, :]
        for x in range(0, W, 42):  # dashed centre line
            cv2.line(frame, (x + 8, H - 22), (x + 30, H - 22), (240, 240, 240), 3)
    elif hint == "sand":
        frame[horizon:] = (110, 190, 215)
        cv2.rectangle(frame, (0, horizon - 8), (W, horizon), (70, 120, 190), -1)  # water strip
    elif hint == "grass":
        frame[horizon:] = np.asarray(ground, dtype=np.float32)[None, None, :]
        for _ in range(28):
            x = int(rng.integers(0, W)); y = int(rng.integers(horizon, H))
            cv2.line(frame, (x, y), (x + 2, y - 6), (60, 130, 60), 1)
    elif hint == "trees":
        frame[horizon:] = np.asarray(ground, dtype=np.float32)[None, None, :]
        for i in range(6):
            x = int(rng.integers(10, W - 10)); y = horizon - int(rng.integers(0, 12))
            cv2.line(frame, (x, y + 26), (x, y), (60, 45, 30), 4)
            cv2.circle(frame, (x, y - 10), int(rng.integers(12, 22)), (55, 110, 55), -1)
    elif hint == "clouds":
        frame[horizon:] = (255, 250, 245)
        for _ in range(7):
            cx = int(rng.integers(20, W - 20)); cy = int(rng.integers(10, H - 40))
            cv2.ellipse(frame, (cx, cy), (int(rng.integers(18, 42)), int(rng.integers(8, 16)),),
                        0, 0, 360, 255, -1)
    elif hint == "wall":
        base = int(rng.integers(150, 200))
        frame[:] = (base, base, base)
        cv2.rectangle(frame, (0, horizon), (W, H), (90, 90, 90), -1)  # floor

    if spec.time in ("evening", "night"):
        # a few stars to keep dark scenes from being uniformly flat
        for _ in range(14):
            x = int(rng.integers(0, W)); y = int(rng.integers(0, horizon))
            cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)
    return frame


def _person(img, cx, cy, s, col):
    head_r = max(6, int(7 * s))
    cv2.circle(img, (cx, cy - int(20 * s)), head_r, col, -1)
    cv2.rectangle(img, (cx - int(7 * s), cy - int(13 * s)), (cx + int(7 * s), cy + int(10 * s)), col, -1)
    for dx in (-1, 1):
        cv2.line(img, (cx + dx * int(9 * s), cy - int(8 * s)), (cx + dx * int(16 * s), cy + int(4 * s)), col, 3)
        cv2.line(img, (cx + dx * int(3 * s), cy + int(10 * s)), (cx + dx * int(4 * s), cy + int(28 * s)), col, 3)


def _car(img, cx, cy, s, col, facing=1):
    body_top = cy - int(10 * s)
    cv2.rectangle(img, (cx - int(34 * s), body_top), (cx + int(34 * s), cy + int(12 * s)), col, -1)
    cv2.rectangle(img, (cx - int(20 * s), body_top - int(16 * s)), (cx + int(14 * s), body_top), col, -1)
    cv2.rectangle(img, (cx - int(16 * s), body_top - int(13 * s)), (cx + int(10 * s), body_top - int(2 * s)), (230, 230, 230), -1)
    for dx in (-22, 22):
        cv2.circle(img, (cx + dx * s, cy + int(13 * s)), int(9 * s), (25, 25, 25), -1)
        cv2.circle(img, (cx + dx * s, cy + int(13 * s)), int(4 * s), (180, 180, 180), -1)
    cv2.line(img, (cx + facing * 32 * s, body_top + 2), (cx + facing * 32 * s, cy + 8 * s), (240, 200, 60), 3)


def _bus(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(48 * s), cy - int(42 * s)), (cx + int(48 * s), cy + int(12 * s)), col, -1)
    for i in range(3):
        x = cx - int(34 * s) + i * int(24 * s)
        cv2.rectangle(img, (x, cy - int(36 * s)), (x + int(16 * s), cy - int(16 * s)), (235, 235, 235), -1)
    for dx in (-36, 36):
        cv2.circle(img, (cx + dx * s, cy + int(14 * s)), int(9 * s), (25, 25, 25), -1)


def _truck(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(30 * s), cy - int(8 * s)), (cx + int(30 * s), cy + int(14 * s)), col, -1)
    cv2.rectangle(img, (cx + int(22 * s), cy - int(28 * s)), (cx + int(48 * s), cy - int(6 * s)), col, -1)
    cv2.rectangle(img, (cx + int(30 * s), cy - int(24 * s)), (cx + int(44 * s), cy - int(10 * s)), (235, 235, 235), -1)
    for dx in (-20, 20, 38):
        cv2.circle(img, (cx + dx * s, cy + int(15 * s)), int(8 * s), (25, 25, 25), -1)


def _bike(img, cx, cy, s, col):
    cv2.circle(img, (cx - int(20 * s), cy + int(10 * s)), int(13 * s), col, 3)
    cv2.circle(img, (cx + int(20 * s), cy + int(10 * s)), int(13 * s), col, 3)
    cv2.line(img, (cx - int(20 * s), cy + int(10 * s)), (cx - int(4 * s), cy - int(6 * s)), col, 3)
    cv2.line(img, (cx + int(20 * s), cy + int(10 * s)), (cx - int(4 * s), cy - int(6 * s)), col, 3)
    cv2.line(img, (cx - int(4 * s), cy - int(6 * s)), (cx + int(2 * s), cy - int(6 * s)), col, 3)
    cv2.line(img, (cx + int(2 * s), cy - int(6 * s)), (cx + int(6 * s), cy + int(10 * s)), col, 3)
    cv2.line(img, (cx + int(2 * s), cy - int(6 * s)), (cx + int(10 * s), cy - int(20 * s)), col, 3)
    cv2.line(img, (cx - int(20 * s), cy + int(10 * s)), (cx + int(20 * s), cy + int(10 * s)), col, 3)


def _plane(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(44 * s), int(9 * s)), 0, 0, 360, col, -1)
    cv2.polygon  # noqa: B018 - silence linters, polygons drawn below
    cv2.drawContours(img, [np.array([
        [cx - int(10 * s), cy], [cx + int(16 * s), cy - int(9 * s)],
        [cx + int(38 * s), cy - int(9 * s)], [cx + int(26 * s), cy],
    ], np.int32)], 0, col, -1)
    cv2.drawContours(img, [np.array([
        [cx - int(4 * s), cy], [cx + int(4 * s), cy + int(26 * s)],
        [cx + int(18 * s), cy + int(2 * s)],
    ], np.int32)], 0, (col[0] * 3 // 4, col[1] * 3 // 4, col[2] * 3 // 4), -1)
    cv2.drawContours(img, [np.array([
        [cx - int(4 * s), cy], [cx - int(20 * s), cy + int(18 * s)],
        [cx - int(4 * s), cy + int(8 * s)],
    ], np.int32)], 0, (col[0] * 3 // 4, col[1] * 3 // 4, col[2] * 3 // 4), -1)
    for i in range(2):
        cv2.ellipse(img, (cx - int(52 * s) - i * int(16 * s), cy), (int(6 * s), int(4 * s)), 0, 0, 360, (225, 225, 225), -1)


def _train(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(70 * s), cy - int(24 * s)), (cx + int(70 * s), cy + int(10 * s)), col, -1)
    cv2.rectangle(img, (cx - int(50 * s), cy - int(36 * s)), (cx - int(26 * s), cy - int(24 * s)), col, -1)
    for i in range(4):
        x = cx - int(48 * s) + i * int(24 * s)
        cv2.rectangle(img, (x, cy - int(16 * s)), (x + int(14 * s), cy - int(6 * s)), (235, 235, 235), -1)
    cv2.rectangle(img, (cx - int(74 * s), cy + int(10 * s)), (cx + int(74 * s), cy + int(20 * s)), (35, 35, 35), -1)
    for dx in (-52, -20, 20, 52):
        cv2.circle(img, (cx + dx * s, cy + int(14 * s)), int(6 * s), (25, 25, 25), -1)


def _boat(img, cx, cy, s, col):
    cv2.drawContours(img, [np.array([
        [cx - int(46 * s), cy], [cx + int(46 * s), cy],
        [cx + int(32 * s), cy + int(16 * s)], [cx - int(32 * s), cy + int(16 * s)],
    ], np.int32)], 0, col, -1)
    cv2.line(img, (cx, cy), (cx, cy - int(46 * s)), (240, 240, 240), 3)
    cv2.drawContours(img, [np.array([
        [cx + int(2 * s), cy - int(42 * s)], [cx + int(38 * s), cy - int(6 * s)],
        [cx + int(2 * s), cy - int(6 * s)],
    ], np.int32)], 0, (245, 245, 245), -1)


def _tractor(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(20 * s), cy - int(20 * s)), (cx + int(34 * s), cy + int(10 * s)), col, -1)
    cv2.rectangle(img, (cx - int(8 * s), cy - int(34 * s)), (cx + int(18 * s), cy - int(20 * s)), (235, 235, 235), -1)
    cv2.line(img, (cx - int(24 * s), cy + int(10 * s)), (cx - int(24 * s), cy - int(52 * s)), col, 4)
    for dx in (-30, 30, 34):
        r = 18 if dx == 30 else 8
        cv2.circle(img, (cx + dx * s, cy + int(12 * s)), int(r * s), (25, 25, 25), -1)


def _dog(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(24 * s), int(11 * s)), 0, 0, 360, col, -1)
    cv2.circle(img, (cx - int(26 * s), cy - int(4 * s)), int(9 * s), col, -1)
    cv2.polygon(img, [np.array([[cx - int(32 * s), cy - int(10 * s)],
                                [cx - int(28 * s), cy - int(20 * s)],
                                [cx - int(22 * s), cy - int(10 * s)]], np.int32)], (col[0] // 2, col[1] // 2, col[2] // 2), -1)
    cv2.circle(img, (cx - int(29 * s), cy - int(5 * s)), int(2 * s), (25, 25, 25), -1)
    for dx in (-14, 12):
        cv2.line(img, (cx + dx * s, cy + int(9 * s)), (cx + dx * s, cy + int(22 * s)), col, 4)
    cv2.line(img, (cx + int(24 * s), cy - int(4 * s)), (cx + int(38 * s), cy - int(16 * s)), col, 3)


def _cat(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(22 * s), int(10 * s)), 0, 0, 360, col, -1)
    cv2.circle(img, (cx - int(24 * s), cy - int(5 * s)), int(9 * s), col, -1)
    for dx in (-6, 3):
        cv2.polygon(img, [np.array([[cx - int(31 * s) + dx * s, cy - int(11 * s)],
                                    [cx - int(28 * s) + dx * s, cy - int(21 * s)],
                                    [cx - int(24 * s) + dx * s, cy - int(11 * s)]], np.int32)], col, -1)
    for dx in (-14, 12):
        cv2.line(img, (cx + dx * s, cy + int(8 * s)), (cx + dx * s, cy + int(20 * s)), col, 4)
    cv2.line(img, (cx + int(22 * s), cy - int(4 * s)), (cx + int(40 * s), cy - int(12 * s)), col, 3)


def _horse(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(34 * s), int(14 * s)), 0, 0, 360, col, -1)
    cv2.rectangle(img, (cx - int(40 * s), cy - int(18 * s)), (cx - int(24 * s), cy + int(4 * s)), col, -1)
    cv2.rectangle(img, (cx - int(38 * s), cy - int(26 * s)), (cx - int(28 * s), cy - int(16 * s)), col, -1)
    for dx in (-26, -8, 12, 28):
        cv2.line(img, (cx + dx * s, cy + int(12 * s)), (cx + dx * s, cy + int(30 * s)), col, 4)


def _bird(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(16 * s), int(9 * s)), 0, 0, 360, col, -1)
    cv2.circle(img, (cx + int(12 * s), cy - int(6 * s)), int(6 * s), col, -1)
    cv2.polygon(img, [np.array([[cx + int(18 * s), cy - int(6 * s)],
                                [cx + int(30 * s), cy - int(3 * s)],
                                [cx + int(18 * s), cy]], np.int32)], (230, 160, 40), -1)
    for dy, spread in ((-8, 1), (6, -1)):
        cv2.line(img, (cx - int(4 * s), cy + dy), (cx - int(30 * s), cy + dy - 6 * spread), col, 2)
    if s > 0.9:
        cv2.line(img, (cx - int(2 * s), cy), (cx - int(20 * s), cy + int(14 * s)), col, 3)


def _fish(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(26 * s), int(13 * s)), 0, 0, 360, col, -1)
    cv2.polygon(img, [np.array([[cx + int(24 * s), cy], [cx + int(42 * s), cy - int(12 * s)],
                                [cx + int(42 * s), cy + int(12 * s)]], np.int32)], col, -1)
    cv2.circle(img, (cx - int(14 * s), cy - int(3 * s)), int(3 * s), (255, 255, 255), -1)


def _cow(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (int(32 * s), int(15 * s)), col, -1)
    for _ in range(5):
        x = int(rng_uniform(cx - 24 * s, cx + 24 * s)); y = int(rng_uniform(cy - 10 * s, cy + 8 * s))
        cv2.circle(img, (x, y), int(4 * s), (240, 240, 240), -1)
    cv2.rectangle(img, (cx - int(38 * s), cy - int(20 * s)), (cx - int(24 * s), cy + int(2 * s)), col, -1)
    for dx in (-26, -6, 12, 28):
        cv2.line(img, (cx + dx * s, cy + int(13 * s)), (cx + dx * s, cy + int(30 * s)), col, 4)


def _sheep(img, cx, cy, s, col):
    cv2.circle(img, (cx, cy), int(18 * s), col, -1)
    cv2.circle(img, (cx - int(20 * s), cy + int(2 * s)), int(9 * s), (45, 45, 45), -1)
    for dx in (-10, 12):
        cv2.line(img, (cx + dx * s, cy + int(16 * s)), (cx + dx * s, cy + int(28 * s)), (45, 45, 45), 4)


def _ball(img, cx, cy, s, col):
    cv2.circle(img, (cx, cy), int(16 * s), col, -1)
    r = int(16 * s)
    cv2.line(img, (cx - r, cy), (cx + r, cy), (245, 245, 245), 2)
    cv2.line(img, (cx, cy - r), (cx, cy + r), (245, 245, 245), 2)
    cv2.circle(img, (cx, cy), int(5 * s), (245, 245, 245), 2)


def _book(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(18 * s), cy - int(12 * s)), (cx + int(18 * s), cy + int(12 * s)), col, -1)
    cv2.rectangle(img, (cx - int(18 * s), cy - int(12 * s)), (cx + int(18 * s), cy + int(12 * s)), (245, 245, 245), 2)
    for dy in (-6, 0, 6):
        cv2.line(img, (cx - int(13 * s), cy + dy), (cx + int(13 * s), cy + dy), (245, 245, 245), 1)


def _phone(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(9 * s), cy - int(17 * s)), (cx + int(9 * s), cy + int(17 * s)), col, -1)
    cv2.rectangle(img, (cx - int(6 * s), cy - int(13 * s)), (cx + int(6 * s), cy + int(13 * s)), (235, 235, 245), -1)
    cv2.circle(img, (cx, cy + int(14 * s)), int(2 * s), (200, 200, 200), -1)


def _computer(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(30 * s), cy - int(24 * s)), (cx + int(30 * s), cy + int(4 * s)), col, -1)
    cv2.rectangle(img, (cx - int(26 * s), cy - int(20 * s)), (cx + int(26 * s), cy), (30, 34, 40), -1)
    cv2.rectangle(img, (cx - int(12 * s), cy + int(4 * s)), (cx + int(12 * s), cy + int(14 * s)), (70, 70, 70), -1)
    cv2.rectangle(img, (cx - int(22 * s), cy + int(14 * s)), (cx + int(22 * s), cy + int(18 * s)), (70, 70, 70), -1)


def _camera(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(26 * s), cy - int(14 * s)), (cx + int(26 * s), cy + int(14 * s)), col, -1)
    cv2.circle(img, (cx, cy), int(10 * s), (40, 40, 40), -1)
    cv2.circle(img, (cx, cy), int(5 * s), (140, 160, 180), -1)
    cv2.rectangle(img, (cx + int(6 * s), cy - int(20 * s)), (cx + int(16 * s), cy - int(14 * s)), col, -1)


def _flag(img, cx, cy, s, col):
    cv2.line(img, (cx, cy), (cx, cy - int(50 * s)), (220, 220, 220), 3)
    cv2.rectangle(img, (cx, cy - int(50 * s)), (cx + int(38 * s), cy - int(24 * s)), col, -1)
    cv2.circle(img, (cx + int(12 * s), cy - int(41 * s)), int(5 * s), (245, 245, 245), -1)


def _box(img, cx, cy, s, col):
    a, b = int(30 * s), int(26 * s)
    pts_top = np.array([[cx - a // 2, cy - b], [cx + a // 2, cy - b],
                        [cx + a // 2 + a // 3, cy - b - a // 3], [cx - a // 2 + a // 3, cy - b - a // 3]], np.int32)
    cv2.drawContours(img, [pts_top], 0, (col[0] * 3 // 4, col[1] * 3 // 4, col[2] * 3 // 4), -1)
    cv2.rectangle(img, (cx - a // 2, cy - b), (cx + a // 2, cy + b), col, -1)
    cv2.line(img, (cx - a // 2, cy - b), (cx + a // 2, cy - b), (245, 245, 245), 2)


def _tree(img, cx, cy, s, col):
    cv2.rectangle(img, (cx - int(5 * s), cy), (cx + int(5 * s), cy + int(34 * s)), (60, 45, 30), -1)
    cv2.circle(img, (cx, cy - int(14 * s)), int(22 * s), col, -1)
    cv2.circle(img, (cx - int(15 * s), cy - int(2 * s)), int(15 * s), col, -1)
    cv2.circle(img, (cx + int(15 * s), cy - int(4 * s)), int(16 * s), col, -1)


def _mountain(img, cx, cy, s, col):
    pts = np.array([[cx - int(60 * s), cy + int(20 * s)], [cx, cy - int(40 * s)],
                    [cx + int(60 * s), cy + int(20 * s)]], np.int32)
    cv2.drawContours(img, [pts], 0, col, -1)
    cv2.drawContours(img, [np.array([[cx - int(14 * s), cy - int(24 * s)],
                                     [cx, cy - int(40 * s)],
                                     [cx + int(14 * s), cy - int(24 * s)]], np.int32)], 0, (245, 245, 245), -1)


def _sun(img, cx, cy, s, col):
    for a in range(0, 360, 45):
        rad = np.deg2rad(a)
        cv2.line(img, (int(cx + np.cos(rad) * 20 * s), int(cy + np.sin(rad) * 20 * s)),
                 (int(cx + np.cos(rad) * 34 * s), int(cy + np.sin(rad) * 34 * s)), col, 3)
    cv2.circle(img, (cx, cy), int(14 * s), col, -1)


def _cloud(img, cx, cy, s, col):
    for dx, dy, r in ((-18, 4, 14), (0, -4, 17), (18, 4, 14)):
        cv2.circle(img, (cx + int(dx * s), cy + int(dy * s)), int(r * s), col, -1)


def _flower(img, cx, cy, s, col):
    for a in range(0, 360, 60):
        rad = np.deg2rad(a)
        cv2.circle(img, (int(cx + np.cos(rad) * 9 * s), int(cy + np.sin(rad) * 9 * s)), int(7 * s), col, -1)
    cv2.circle(img, (cx, cy), int(5 * s), (250, 240, 90), -1)
    cv2.line(img, (cx, cy + int(9 * s)), (cx, cy + int(30 * s)), (60, 140, 60), 3)


def rng_uniform(lo: float, hi: float) -> float:
    """Uniform draw backed by numpy's global generator (kept tiny on purpose)."""
    return np.random.uniform(lo, hi)


DRAW = {
    # vehicles
    "car": _car, "bus": _bus, "truck": _truck, "motorcycle": _bike,
    "bicycle": _bike, "airplane": _plane, "train": _train, "boat": _boat,
    "tractor": _tractor,
    # animals
    "dog": _dog, "cat": _cat, "horse": _horse, "bird": _bird,
    "fish": _fish, "cow": _cow, "sheep": _sheep,
    # objects
    "ball": _ball, "book": _book, "phone": _phone, "computer": _computer,
    "camera": _camera, "flag": _flag, "box": _box,
    # nature
    "tree": _tree, "mountain": _mountain, "sun": _sun, "cloud": _cloud,
    "flower": _flower,
}
# human figures reuse the person primitive
for _p in ("person", "man", "woman", "child", "crowd"):
    DRAW[_p] = _person
# aliases so lexicon action/category words never crash the renderer
DRAW.setdefault("crowd", _person)


def render_frame(spec: SceneSpec, t_local: float, rng: np.random.Generator) -> np.ndarray:
    """One 320x240 BGR frame of a scene at local time ``t_local`` (seconds)."""
    frame = draw_background(spec, rng).copy()

    col = _bgr(spec.color, rng)
    scale = float(rng.uniform(0.85, 1.25))

    # Placement: subjects sit on a ground line derived from background + place.
    base_y = int(H * (0.72 + 0.05 * rng.standard_normal()))
    if _PLACE_HINTS.get(spec.place) == "sky":
        base_y = int(H * 0.55)
    base_x = int(W * (0.5 + 0.22 * np.sin(rng.uniform(0, 3.14))))

    # -- motion: one horizontal sweep per scene, direction from seed ----------
    amp = 0.0
    if spec.motion:
        amp = float(rng.uniform(0.10, 0.24))
        phase = float(rng.uniform(0, 6.283))
        speed = float(rng.uniform(0.9, 2.2))
        span = float(spec.end_sec - spec.start_sec)
        if span > 0:
            frac = np.clip(t_local / span, 0.0, 1.0)
            base_x = int(W * (0.5 + amp * np.sin(phase + speed * frac * 6.283)))
        base_y += int(6 * np.sin(phase + speed * (t_local / max(spec.end_sec - spec.start_sec, 1e-6)) * 6.283))

    fn = DRAW.get(spec.subject, _box)
    try:
        fn(frame, base_x, base_y, scale, col)
    except Exception:
        cv2.circle(frame, (base_x, base_y), int(18 * scale), col, -1)

    if spec.secondary:
        c2 = _bgr(spec.second_color or spec.color, rng)
        off = int(rng.integers(60, 90)) * rng.choice([-1, 1])
        s2_y = base_y - int(rng.integers(0, 18))
        s2_x = int(np.clip(base_x + off, 34, W - 34))
        fn2 = DRAW.get(spec.secondary, _box)
        try:
            fn2(frame, s2_x, s2_y, scale * 0.8, c2)
        except Exception:
            cv2.circle(frame, (s2_x, s2_y), int(14 * scale), c2, -1)

    return frame