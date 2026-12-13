"""Measure visible object colors after OpenCV GrabCut foreground separation."""

from threading import Lock

import cv2
import numpy as np

COLORS = ("red", "orange", "yellow", "green", "blue", "brown", "white", "black")
COLOR_PANEL_MIN_FRACTION = 0.15
_GRABCUT_LOCK = Lock()


def foreground_colors(frame: np.ndarray, box: np.ndarray) -> dict[str, float]:
    """Return supported foreground color fractions, including two-tone bodywork.

    Color is evidence of visible painted regions, not a make/model or intrinsic
    paint classification. Neutral glass, lamps and tires may occupy most of a car.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (np.clip(box, 0., 1.) * [width, height, width, height]).astype(int)
    if x2 - x1 < 12 or y2 - y1 < 10:
        return {}
    pad = max(3, round(min(x2 - x1, y2 - y1) * .12))
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    right, bottom = min(width, x2 + pad), min(height, y2 + pad)
    crop = frame[top:bottom, left:right]
    scale = min(1., 160 / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]
    a, b, c, d = np.rint(np.array([x1-left, y1-top, x2-left, y2-top]) * scale).astype(int)
    a, b = max(1, a), max(1, b)
    c, d = min(w-1, c), min(h-1, d)
    if c-a < 6 or d-b < 6:
        return {}
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[b:d, a:c] = cv2.GC_PR_FGD
    # Initialize the middle of the detected object as foreground; the padded
    # surrounding scene is background. The graph cut refines the boundary.
    sx, sy = max(1, (c-a)//5), max(1, (d-b)//5)
    mask[b+sy:d-sy, a+sx:c-sx] = cv2.GC_FGD
    try:
        with _GRABCUT_LOCK:
            cv2.setRNGSeed(2026)
            cv2.grabCut(crop, mask, None, np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return {}
    foreground = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    # Moderately saturated, dark paint is common at dusk. Exclude nearly neutral
    # reflections; hue is unstable for low-chroma pixels.
    chromatic = foreground & (saturation >= 60) & (value >= 30)
    masks = {
        "red": ((hue <= 9) | (hue >= 170)) & chromatic,
        "orange": (hue > 9) & (hue <= 21) & chromatic,
        "yellow": (hue > 21) & (hue < 37) & chromatic,
        "green": (hue >= 37) & (hue < 87) & foreground & (saturation >= 45) & (value >= 30),
        "blue": (hue >= 87) & (hue < 135) & chromatic,
        "brown": (hue >= 3) & (hue <= 29) & chromatic & (value < 145),
        "white": foreground & (saturation < 55) & (value > 160),
        "black": foreground & (value < 60),
    }
    area = max(1, int(foreground.sum()))
    result = {}
    for color, pixels in masks.items():
        fraction = float(pixels.sum()) / area
        if color in {"white", "black"}:
            if fraction >= .40:
                result[color] = round(fraction, 4)
            continue
        # A colored panel must extend inside the box, not just run along an
        # edge where neighboring objects and background are easily included.
        if fraction < COLOR_PANEL_MIN_FRACTION:
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8), connectivity=8)
        largest = int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1
        interior = labels[b+max(1, sy//2):d-max(1, sy//2), a+max(1, sx//2):c-max(1, sx//2)]
        if stats[largest, cv2.CC_STAT_AREA] / area >= .04 and np.count_nonzero(interior == largest) / area >= .02:
            result[color] = round(fraction, 4)
    return result
