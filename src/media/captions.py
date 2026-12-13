"""Read local sidecar captions and embedded text subtitles as timed evidence."""

import html
import re
import subprocess
from pathlib import Path
from typing import Iterator

from ..recognition.audio_indexer import SpeechSegment

_TAG = re.compile(r"<[^>]+>")


def _seconds(value: str) -> float:
    seconds = 0.0
    for part in value.split(":"):
        seconds = 60 * seconds + float(part)
    return seconds


def iter_captions(video: Path, duration: float) -> Iterator[SpeechSegment]:
    for suffix in (".vtt", ".srt"):
        source = video.with_suffix(suffix)
        if source.is_file():
            break
    else:
        source = video

    try:
        process = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
             "-map", "0:s:0", "-c:s", "webvtt", "-f", "webvtt", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        return

    try:
        with process.stdout as lines:
            for line in lines:
                if " --> " not in line:
                    continue
                left, right = line.strip().split(" --> ", 1)
                start, end = _seconds(left), min(_seconds(right.split()[0]), duration)
                parts = []
                for line in lines:
                    if not line.strip():
                        break
                    parts.append(line.strip())
                text = html.unescape(_TAG.sub("", " ".join(parts))).strip()
                if text and start < end:
                    yield SpeechSegment(start, end, text, "und", source="caption")
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
