"""Short-term box motion from forward/backward OpenCV Lucas–Kanade flow."""

import cv2
import numpy as np


def box_patch(image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    h, w = image.shape
    x1, y1, x2, y2 = np.rint(box * [w, h, w, h]).astype(int)
    crop = image[y1:y2, x1:x2]
    if min(crop.shape) < 8 or crop.std() < 8:
        return None
    return cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)


class BoxFlow:
    def __init__(self, image: np.ndarray, box: np.ndarray) -> None:
        self.reset(image, box)

    def reset(self, image: np.ndarray, box: np.ndarray) -> None:
        self.image, self.box = image, box
        height, width = image.shape
        self.scale = np.array([width, height])
        left, top, right, bottom = np.rint(box * np.tile(self.scale, 2)).astype(int)
        mx, my = max(1, (right - left) // 8), max(1, (bottom - top) // 8)
        crop = image[top + my:bottom - my, left + mx:right - mx]
        self.points = None
        if min(crop.shape) >= 5:
            points = cv2.goodFeaturesToTrack(crop, maxCorners=40, qualityLevel=.015, minDistance=3)
            if points is not None:
                self.points = points + np.float32([left + mx, top + my])

    def advance(self, image: np.ndarray) -> np.ndarray | None:
        if self.points is None or len(self.points) < 4:
            return None
        params = {"winSize": (17, 17), "maxLevel": 2}
        ahead, found, error = cv2.calcOpticalFlowPyrLK(self.image, image, self.points, None, **params)
        if ahead is None:
            return None
        back, returned, _ = cv2.calcOpticalFlowPyrLK(image, self.image, ahead, None, **params)
        if back is None:
            return None
        old, new = self.points[:, 0], ahead[:, 0]
        valid = found[:, 0].astype(bool) & returned[:, 0].astype(bool)
        valid &= np.linalg.norm(back[:, 0] - old, axis=1) < 1.3
        valid &= error[:, 0] < 25
        if valid.sum() < max(4, len(old) * .45):
            return None
        old, new = old[valid], new[valid]
        offset = np.median(new - old, axis=0)
        stable = np.linalg.norm(new - old - offset, axis=1) < 3
        if stable.sum() < max(4, len(old) * .65):
            return None
        shift = np.tile(offset / self.scale, 2)
        candidate = np.clip(self.box + shift, 0., 1.)
        if np.any(candidate[2:] - candidate[:2] < (self.box[2:] - self.box[:2]) * .7):
            return None
        self.image, self.box, self.points = image, candidate, new[stable, None]
        return candidate
