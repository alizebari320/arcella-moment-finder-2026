"""Prepare browser-compatible local video without changing the indexed source."""

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path


def cache_prefix(source: Path) -> str:
    return hashlib.sha256(str(source).encode()).hexdigest()[:24]


@lru_cache(maxsize=128)
def native_media_type(source: Path, mtime_ns: int, size: int) -> str | None:
    """Check the actual streams (an .mp4 extension does not imply H.264)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_streams",
         "-of", "json", str(source)], capture_output=True, check=True, timeout=30,
    )
    streams = json.loads(probe.stdout)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), {})
    audio = {s["codec_name"] for s in streams if s["codec_type"] == "audio"}
    if (source.suffix.lower() == ".mp4" and video.get("codec_name") == "h264"
            and video.get("pix_fmt") == "yuv420p" and audio <= {"aac"}):
        return "video/mp4"
    if (source.suffix.lower() == ".webm" and video.get("codec_name") in {"vp8", "vp9"}
            and video.get("pix_fmt") == "yuv420p" and audio <= {"opus", "vorbis"}):
        return "video/webm"
    return None


def browser_media(source: Path, cache: Path, compatible: bool) -> tuple[Path, str]:
    stat = source.stat()
    media_type = native_media_type(source, stat.st_mtime_ns, stat.st_size)
    if media_type and (not compatible or media_type == "video/webm"):
        return source, media_type

    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{cache_prefix(source)}-{stat.st_mtime_ns}-{stat.st_size}.webm"
    if not output.exists():
        temp = output.with_suffix(".part")
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
                 "-threads", "2", "-i", str(source), "-map", "0:V:0", "-map", "0:a:0?",
                 "-filter_threads", "1", "-vf",
                 "scale=w='min(1920,iw)':h='min(1080,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-c:v", "libvpx", "-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "5",
                 "-threads", "2", "-b:v", "0", "-crf", "12", "-c:a", "libopus", "-f", "webm", str(temp)],
                stdout=subprocess.DEVNULL, check=True,
            )
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    return output, "video/webm"
