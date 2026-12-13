#!/usr/bin/env python3
"""Build procedural stop/pass/park clips and optionally six hours of scale-test footage."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


QUESTIONS = {
    "en": "When did a white car stop in front of the gate?",
    "ar": "متى توقفت سيارة بيضاء أمام البوابة؟",
    "ckb": "کەی ئۆتۆمبێلێکی سپی لە بەردەم دەروازەکە وەستا؟",
    "kmr": "Kengê otomobîleke spî li ber dergehê rawesta?",
    "kmr-x-badini": "کەنگی ئۆتۆمبێلەکا سپی ل بەرامبەر دەرگەهێ راوەستا؟",
}


def draw_scene() -> np.ndarray:
    frame = np.full((90, 160, 3), (62, 94, 92), dtype=np.uint8)
    cv2.rectangle(frame, (0, 51), (159, 89), (49, 46, 45), -1)
    cv2.rectangle(frame, (95, 20), (132, 51), (85, 65, 38), -1)
    for x in range(97, 132, 6):
        cv2.line(frame, (x, 20), (x, 51), (142, 105, 63), 2)
    for x in range(0, 160, 25):
        cv2.line(frame, (x, 78), (x + 12, 78), (183, 173, 147), 1)
    return frame


def draw_car(background: np.ndarray, x: int, body: tuple[int, int, int]) -> np.ndarray:
    frame = background.copy()
    cv2.rectangle(frame, (x, 60), (x + 28, 70), body, -1)
    roof = np.array([(x + 4, 60), (x + 10, 53), (x + 21, 53), (x + 26, 60)])
    cv2.fillConvexPoly(frame, roof, body)
    cv2.fillConvexPoly(frame, roof + (0, 2), (141, 158, 166))
    for wheel in (x + 6, x + 22):
        cv2.circle(frame, (wheel, 70), 3, (23, 23, 23), -1)
    return frame


def write_clip(path: Path, seconds: int, positions: dict[int, int], rest: int | None = None,
               body: tuple[int, int, int] = (236, 237, 239)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 1, (160, 90))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write FFV1 fixture: {path}")
    background = draw_scene()
    paused = background if rest is None else draw_car(background, rest, body)
    try:
        for time in range(seconds):
            x = positions.get(time)
            writer.write(paused if x is None else draw_car(background, x, body))
    finally:
        writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--six-hours", action="store_true")
    parser.add_argument("--hard-negatives", action="store_true", help="add actual stops with the wrong color or position")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    short = args.output / "short"
    short.mkdir(exist_ok=True)
    stop = dict(enumerate((-14, 9, 34, 60, 81, 93), 4))
    stop.update(dict.fromkeys(range(10, 23), 93))
    passing = dict(enumerate((-14, 9, 34, 59, 84, 109, 134, 159), 4))
    write_clip(short / "arrival.avi", 23, stop)
    write_clip(short / "passing.avi", 23, passing)
    write_clip(short / "parked.avi", 23, {}, rest=93)
    if args.hard_negatives:
        write_clip(short / "red-at-gate.avi", 23, stop, body=(24, 46, 244))
        away = {time: x - 50 for time, x in stop.items()}
        write_clip(short / "white-away-from-gate.avi", 23, away)
    labels = [{"query": query, "lang": language, "pair_id": "arrival-stop",
               "video_name": "arrival.avi", "start_sec": 5, "end_sec": 10}
              for language, query in QUESTIONS.items()]
    (args.output / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.six_hours:
        scale = args.output / "scale"
        scale.mkdir(exist_ok=True)
        offset = 21570
        path = scale / "six-hours.avi"
        write_clip(path, 21600, {offset + t: x for t, x in stop.items()})
        scale_labels = [{**row, "video_name": path.name,
                         "start_sec": offset + row["start_sec"], "end_sec": offset + row["end_sec"]}
                        for row in labels]
        (args.output / "scale-labels.json").write_text(json.dumps(scale_labels, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
