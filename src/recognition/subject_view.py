"""Localize and follow a query subject on the original video frames."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..language.lexicon import LexiconBridge, QueryPlan, tokenize
from ..media.ingest import iter_frame_batches
from ..util import get_logger
from .object_colors import foreground_colors
from .rt_detr import MODEL_PATH as REFINER_PATH, RTDETR
from .track_motion import BoxFlow, box_patch
from .vision_encoder import _session_options

log = get_logger("subject")
MODEL_DIR = "yolox-nano"
MODEL_FILE = "yolox_nano.onnx"
INDEX_MODEL_DIR = "yolox-small"
INDEX_MODEL_FILE = "yolox_s.onnx"
TRACK_FPS = 12
TRACK_SECONDS = 4
# COCO labels in the order used by the official YOLOX release. Person queries
# refer to whole bodies; no separate age, gender, or identity head is run.
_CLASSES = {
    "person": 0, "man": 0, "woman": 0, "child": 0, "baby": 0,
    "bicycle": 1, "car": 2, "motorcycle": 3, "airplane": 4, "bus": 5,
    "train": 6, "truck": 7, "boat": 8, "traffic light": 9, "fire hydrant": 10,
    "parking meter": 12, "bench": 13, "bird": 14, "cat": 15, "dog": 16,
    "horse": 17, "sheep": 18, "cow": 19, "elephant": 20,
    "backpack": 24, "umbrella": 25, "handbag": 26, "suitcase": 28,
    "ball": 32, "bottle": 39, "apple": 47,
    "chair": 56, "table": 60, "television": 62, "computer": 63, "phone": 67, "book": 73,
}
_DETERMINERS = frozenset(tokenize("a an the any ئەو ئەم ev ew هذا هذه ذلك"))


@dataclass(frozen=True)
class Subject:
    noun: str
    color: str | None = None
    shirt: bool = False


@dataclass(frozen=True)
class FrameMatch:
    timestamp: float
    box: list[float]
    detector: str = "yolox-nano"


def subject_for_query(plan: QueryPlan, bridge: LexiconBridge) -> Subject | None:
    """Ground concrete subjects; don't silently discard unknown modifiers or relations."""
    if plan.appearance_clothing:
        person, color = plan.appearance_clothing
        return Subject(person, color, shirt=True)
    # Check words the scene parser drops as stopwords too; a relation or
    # qualification is not permission to box just its easiest noun.
    matched = Counter(word for match in plan.matches for word in tokenize(match.term))
    remaining = Counter(tokenize(plan.appearance_subject or plan.text)) - matched
    if remaining.keys() - _DETERMINERS:
        return None
    entries = [bridge.entries[cid] for cid in plan.concept_ids]
    nouns = [entry["en"] for entry in entries if entry["en"] in _CLASSES]
    colors = [entry["en"] for entry in entries if entry["category"] == "color"]
    if len(colors) == 1 and set(plan.concept_ids) == {"shirt", colors[0]}:
        return Subject("person", colors[0], shirt=True)
    if len(nouns) != 1 or len(colors) > 1 or len(entries) != len(nouns) + len(colors):
        return None
    return Subject(nouns[0], colors[0] if colors else None)


def _source_sample(path: Path, timestamp: float) -> tuple[float, np.ndarray] | None:
    # Query timestamps are rounded to milliseconds; allow half a millisecond
    # of rounding while seeking using the same decoder as the indexer.
    batches = iter_frame_batches(path, batch_size=1, max_side=960,
                                 start_sec=max(0., timestamp - .001), max_seconds=.12)
    try:
        batch = next(batches, [])
        return batch[0] if batch else None
    finally:
        batches.close()


def source_frame(path: Path, timestamp: float) -> np.ndarray | None:
    sample = _source_sample(path, timestamp)
    return sample[1] if sample is not None else None


def _intersection(a: np.ndarray, b: np.ndarray) -> float:
    size = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return float(size.prod())


def _area(box: np.ndarray) -> float:
    return float((box[2:] - box[:2]).prod())


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    overlap = _intersection(a, b)
    return overlap / (_area(a) + _area(b) - overlap)


def _follow_box(previous: np.ndarray, candidates: list[tuple[float, np.ndarray]],
                minimum: float = .28) -> np.ndarray | None:
    overlaps = [(_box_iou(previous, box), box) for _, box in candidates]
    overlaps.sort(key=lambda hit: hit[0], reverse=True)
    if not overlaps or overlaps[0][0] < minimum:
        return None
    best_overlap, best = overlaps[0]
    for overlap, alternative in overlaps[1:]:
        if overlap < max(minimum, best_overlap - .14):
            break
        if _box_iou(best, alternative) < .45:
            return None
    return best


def _coordinates(box: np.ndarray) -> list[float]:
    return [round(float(value), 5) for value in box]


def _color_fraction(frame: np.ndarray, box: np.ndarray, color: str) -> float:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (np.clip(box, 0., 1.) * [width, height, width, height]).astype(int)
    crop = frame[y1:y2, x1:x2]
    if not crop.size:
        return 0.
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if color == "white":
        return float(np.mean((sat < 68) & (val > 155)))
    if color == "black":
        return float(np.mean(val < 70))
    if color == "red":
        match = (hue <= 9) | (hue >= 170)
    else:
        lo, hi = {"orange": (9, 22), "yellow": (21, 39), "green": (37, 87),
                  "blue": (87, 135), "brown": (3, 29)}[color]
        match = (hue >= lo) & (hue <= hi)
    lightness = (val >= 45) & (val < 173) if color == "brown" else val >= 55
    return float(np.mean(match & (sat >= 62) & lightness))


def _color_support(frame: np.ndarray, box: np.ndarray, subject: Subject) -> float:
    if not subject.color:
        return 1.
    left, top = box[:2]
    width, height = box[2:] - box[:2]
    region = [.28, .22, .72, .54] if subject.shirt else [.17, .17, .83, .83]
    core = np.tile([left, top], 2) + np.tile([width, height], 2) * region
    fraction = _color_fraction(frame, core, subject.color)
    if subject.shirt:
        # Reject a dominant background color when it extends across the person's
        # torso and neighboring scene. The test is intentionally conservative.
        side_regions = [np.array([left - .28 * width, core[1], left, core[3]]),
                        np.array([box[2], core[1], box[2] + .28 * width, core[3]])]
        side = min(_color_fraction(frame, region, subject.color) for region in side_regions)
        return fraction if fraction >= .48 and fraction >= side + .16 else 0.
    if subject.noun in {"car", "truck", "bus", "motorcycle"}:
        return foreground_colors(frame, box).get(subject.color, 0.)
    return fraction if fraction >= .42 else 0.


class SubjectDetector:
    refiner: RTDETR | None = None

    def __init__(self, model_dir: Path, model_file: str = MODEL_FILE, *, load_refiner: bool = True) -> None:
        import onnxruntime as ort

        self.model_name = "yolox-small" if model_file == INDEX_MODEL_FILE else "yolox-nano"
        self.session = ort.InferenceSession(str(model_dir / model_file),
                                            sess_options=_session_options(intra_threads=2),
                                            providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_height, self.input_width = model_input.shape[-2:]
        grids = []
        strides = []
        for stride in (8, 16, 32):
            x, y = np.meshgrid(np.arange(self.input_width // stride), np.arange(self.input_height // stride))
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.append(np.full((x.size, 1), stride))
        self.grid = np.concatenate(grids)
        self.strides = np.concatenate(strides)
        path = model_dir.parent / REFINER_PATH
        if load_refiner and path.is_file():
            try:
                self.refiner = RTDETR(path)
            except Exception as exc:
                log.warning("Could not load the RT-DETRv2 detector: %s", exc)

    def match_at(self, path: Path, timestamp: float, subject: Subject, *, refine: bool = False) -> FrameMatch | None:
        try:
            sample = _source_sample(path, timestamp)
        except (OSError, RuntimeError, cv2.error) as exc:
            log.debug("Could not decode the subject frame: %s", exc)
            return None
        if sample is None:
            return None
        time_sec, frame = sample
        if refine:
            candidates = self._refined_candidates(frame, subject)
            return FrameMatch(time_sec, _coordinates(candidates[0][1]), "rtdetr-v2") if candidates else None
        box = self.locate(frame, subject, unique=False)
        return FrameMatch(time_sec, box, self.model_name) if box is not None else None

    def earlier_match(self, path: Path, match: FrameMatch, subject: Subject, fps: float,
                      earlier_candidates: Sequence[float] = ()) -> FrameMatch:
        """Check a bounded prefix, then trace back between index samples."""
        if match.timestamp <= 0:
            return match
        period = 1 / fps
        try:
            if self.refiner is not None and match.timestamp >= period:
                # Look for an earlier small subject that Nano may have missed.
                # A recovered sighting bounds the cheaper chronological scan below.
                end = min(match.timestamp, 16.)
                step = max(period, end / 4)
                for timestamp in np.arange(0., end, step):
                    recovered = self.match_at(path, float(timestamp), subject, refine=True)
                    if recovered is None or recovered.timestamp >= match.timestamp:
                        continue
                    match = recovered
                    if timestamp > 0:
                        midpoint = self.match_at(path, float(timestamp - step / 2), subject, refine=True)
                        if midpoint is not None and midpoint.timestamp < match.timestamp:
                            match = midpoint
                    break
            if match.timestamp <= 0:
                return match
            # Verify the beginning in presentation order. Later in long videos,
            # use the ranked spans to choose a few additional frames to check.
            prefix_end = min(match.timestamp, 48., 48 * period)
            batches = iter_frame_batches(path, fps=fps, batch_size=1, max_side=960, max_seconds=prefix_end)
            try:
                for [(time_sec, frame)] in batches:
                    if time_sec >= match.timestamp:
                        break
                    box = self.locate(frame, subject, unique=False)
                    if box is not None:
                        match = FrameMatch(time_sec, box)
                        break
            finally:
                batches.close()
            earlier = [t for t in earlier_candidates if prefix_end < t < match.timestamp]
            for timestamp in earlier[:5]:
                candidate = self.match_at(path, timestamp, subject)
                if candidate is not None and candidate.timestamp < match.timestamp:
                    match = candidate
                    break
            start = max(0., match.timestamp - min(period, 1.5))
            if start == match.timestamp:
                return match
            with_frames = iter_frame_batches(path, fps=TRACK_FPS, batch_size=1, max_side=960,
                                             start_sec=start, max_seconds=match.timestamp - start)
            for [(time_sec, frame)] in reversed(list(with_frames)):
                if time_sec >= match.timestamp or match.timestamp - time_sec < .001:
                    continue
                box = _follow_box(np.asarray(match.box), self._candidates(frame, subject))
                if box is None:
                    break
                match = FrameMatch(time_sec, _coordinates(box))
        except (OSError, RuntimeError, cv2.error) as exc:
            log.debug("Could not check earlier subject frames: %s", exc)
        return match

    def refine_observation(self, path: Path, match: FrameMatch, subject: Subject, fps: float) -> FrameMatch:
        """Trace only the gap before the earliest stored sample, never a scene rank."""
        if match.timestamp <= 0:
            return match
        start = max(0., match.timestamp - min(1.5, 1 / fps))
        batches = iter_frame_batches(path, fps=4, batch_size=1, max_side=960,
                                     start_sec=start, max_seconds=match.timestamp-start)
        try:
            samples = list(batches)
            for [(timestamp, frame)] in reversed(samples):
                if timestamp >= match.timestamp - .001:
                    continue
                box = _follow_box(np.asarray(match.box), self._candidates(frame, subject))
                if box is None:
                    break
                match = FrameMatch(timestamp, _coordinates(box), self.model_name)
        except (OSError, RuntimeError, cv2.error) as exc:
            log.debug("Could not refine indexed observation: %s", exc)
        finally:
            batches.close()
        return match

    def locate(self, frame: np.ndarray, subject: Subject, *, unique: bool = True) -> list[float] | None:
        box = self._initial_box(self._candidates(frame, subject), unique)
        if box is None and unique:
            box = self._initial_box(self._refined_candidates(frame, subject), unique)
        return _coordinates(box) if box is not None else None

    @staticmethod
    def _initial_box(candidates: list[tuple[float, np.ndarray]], unique: bool) -> np.ndarray | None:
        if not candidates:
            return None
        best_score, best = candidates[0]
        if unique:
            for score, alternative in candidates[1:]:
                if score < best_score * .86:
                    break
                if _box_iou(best, alternative) < .45:
                    return None
        return best

    def detections(self, frame: np.ndarray, *, threshold: float = .32) -> list[tuple[int, float, np.ndarray]]:
        """Decode all classes once and apply class-wise IoU non-maximum suppression."""
        height, width = frame.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        resized_width, resized_height = max(1, int(width * scale)), max(1, int(height * scale))
        # Official nano ONNX expects BGR pixels in a top-left letterbox.
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.float32)
        canvas[:resized_height, :resized_width] = cv2.resize(frame, (resized_width, resized_height))
        pixels = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
        output = self.session.run(None, {self.input_name: pixels})[0][0]
        class_scores = output[:, 5:]
        labels = class_scores.argmax(axis=1)
        scores = output[:, 4] * class_scores[np.arange(len(output)), labels]
        indices = np.flatnonzero(scores >= threshold)
        indices = sorted(indices, key=lambda i: scores[i], reverse=True)[:300]
        detections = []
        for i in indices:
            center = (output[i, :2] + self.grid[i]) * self.strides[i]
            half_size = np.exp(output[i, 2:4]) * self.strides[i] / 2
            corners = np.concatenate((center - half_size, center + half_size))
            box = np.clip(corners / [resized_width, resized_height, resized_width, resized_height], 0., 1.)
            if not .00015 < _area(box) < .98 or np.any(box[2:] <= box[:2]):
                continue
            label = int(labels[i])
            if any(label == old_class and _box_iou(box, old_box) > .45
                   for old_class, _, old_box in detections):
                continue
            detections.append((label, float(scores[i]), box))
        return detections

    def _candidates(self, frame: np.ndarray, subject: Subject) -> list[tuple[float, np.ndarray]]:
        detections = [(score, box) for label, score, box in self.detections(frame)
                      if label == _CLASSES[subject.noun]]
        return self._filter_boxes(frame, subject, detections)

    def _refined_candidates(self, frame: np.ndarray, subject: Subject) -> list[tuple[float, np.ndarray]]:
        if self.refiner is None:
            return []
        return self._filter_boxes(frame, subject, self.refiner.detect(frame, _CLASSES[subject.noun]))

    @staticmethod
    def _filter_boxes(frame: np.ndarray, subject: Subject,
                      detections: list[tuple[float, np.ndarray]]) -> list[tuple[float, np.ndarray]]:
        candidates = []
        for score, box in detections:
            if not .00015 < _area(box) < .98 or np.any(box[2:] <= box[:2]):
                continue
            support = _color_support(frame, box, subject)
            if support:
                candidates.append((score * support, box))
        return sorted(candidates, key=lambda hit: hit[0], reverse=True)

    def track(self, path: Path, timestamp: float, subject: Subject, anchor: tuple | None = None) -> dict:
        if anchor is None:
            match = self.match_at(path, timestamp, subject)
            if match is None:
                return {"frames": [], "done": True}
            timestamp, anchor = match.timestamp, match.box
        label = _CLASSES[subject.noun]

        def detect(frame):
            return [(score, box) for class_id, score, box in self.detections(frame, threshold=.15)
                    if class_id == label]

        return follow_track(path, timestamp, anchor, detect)


def follow_track(path: Path, timestamp: float, anchor, detect=None) -> dict:
    """Follow one anchored object, using weak detections only to corroborate motion."""
    last_check = last_confirmed = timestamp
    last_box = np.asarray(anchor)
    flow = None
    template = None
    previous_scene = None
    frames = []
    batches = iter_frame_batches(path, fps=TRACK_FPS, batch_size=1, max_side=640,
                                 start_sec=max(0., timestamp - .001), max_seconds=TRACK_SECONDS + 1.)
    try:
        for [(time_sec, frame)] in batches:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scene = cv2.resize(gray, (24, 16), interpolation=cv2.INTER_AREA)
            if not frames:
                if abs(time_sec - timestamp) > .06:
                    break
                flow = BoxFlow(gray, last_box)
                if detect is None:
                    template = box_patch(gray, last_box)
                frames.append((round(time_sec, 3), _coordinates(last_box)))
                previous_scene = scene
                continue
            if cv2.absdiff(previous_scene, scene).mean() > 38:
                frames.append((round(time_sec, 3), None))
                break
            previous_scene = scene
            moved = flow.advance(gray) if flow is not None else None
            check_due = time_sec - last_check >= .48 or (moved is None and time_sec - last_check >= .13)
            confirmed = None
            if check_due:
                last_check = time_sec
                reference = moved if moved is not None else last_box
                if detect is not None:
                    confirmed = _confirm_track_box(reference, moved is not None, time_sec - last_confirmed, detect(frame))
                elif moved is not None and template is not None:
                    patch = box_patch(gray, moved)
                    if patch is not None and cv2.matchTemplate(template, patch, cv2.TM_CCOEFF_NORMED)[0, 0] >= .72:
                        confirmed = moved
                if confirmed is not None:
                    last_confirmed = time_sec
                    flow = BoxFlow(gray, confirmed)
            box = confirmed if confirmed is not None else moved
            if box is None or time_sec - last_confirmed > .85:
                frames.append((round(time_sec, 3), None))
                flow = None
                if time_sec - last_confirmed > .85:
                    break
                continue
            last_box = box
            frames.append((round(time_sec, 3), _coordinates(box)))
            if time_sec >= timestamp + TRACK_SECONDS - .005 and time_sec - last_confirmed <= .5:
                return {"frames": frames, "done": False}
    finally:
        batches.close()
    return {"frames": frames, "done": True}


def _confirm_track_box(reference, moving, elapsed, candidates):
    # ByteTrack's two-stage principle: low scores can extend an intact track
    # but can't start or revive one without agreeing with motion.
    if not moving and elapsed > .38:
        return None
    strong = [(score, box) for score, box in candidates if score >= .32]
    confirmed = _follow_box(reference, strong, .46 if moving else .62)
    if confirmed is None and moving:
        weak = [(score, box) for score, box in candidates if score < .32]
        confirmed = _follow_box(reference, weak, .66)
    return confirmed


@lru_cache(maxsize=1)
def subject_detector(model_dir: Path) -> SubjectDetector:
    small = model_dir.parent / INDEX_MODEL_DIR
    if (small / INDEX_MODEL_FILE).is_file():
        return SubjectDetector(small, INDEX_MODEL_FILE)
    return SubjectDetector(model_dir)
