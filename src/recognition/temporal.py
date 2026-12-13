"""Detect localized movement followed by stillness without object or identity models."""

from collections import deque

import cv2
import numpy as np


class StopDetector:
    def __init__(self, fps: float) -> None:
        self.period = 1.0 / fps
        self.previous = None
        self.last_time = None
        self.movement = deque(maxlen=4)
        self.origin = None
        self.last_mask = None
        self.quiet = 0

    def sample(self, time: float, image: np.ndarray) -> tuple[float, float, float] | None:
        small = cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, last_time = self.previous, self.last_time
        self.previous, self.last_time = gray, time
        if previous is None or time - last_time > 2.5 * self.period:
            self.movement.clear()
            self.quiet = 0
            return None

        delta = cv2.absdiff(previous, gray)
        # Widespread changes usually indicate a shot cut or camera movement.
        mask = delta > 20
        changed = float(np.count_nonzero(mask)) / delta.size
        if changed >= 0.24:
            self.movement.clear()
            self.quiet = 0
        elif changed >= 0.007:
            if not self.movement:
                self.origin = previous
            self.last_mask = mask
            self.movement.append((last_time, time, changed))
            self.quiet = 0
        elif self.movement:
            self.quiet += 1
            if self.quiet >= max(2, round(1.5 / self.period)):
                start = self.movement[0][0]
                end = self.movement[-1][1] + self.period
                strength = min(1.0, 0.55 + sum(item[2] for item in self.movement) * 1.8)
                # Moving out of view can also leave a quiet scene. Require some
                # of the last moving region to remain different from its origin.
                retained = (cv2.absdiff(self.origin, gray) > 20) & self.last_mask
                confirmed = len(self.movement) >= 2 and np.count_nonzero(retained) >= 0.004 * delta.size
                self.movement.clear()
                if confirmed:
                    return start, min(time, end), strength
        return None
