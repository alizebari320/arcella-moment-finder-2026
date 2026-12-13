"""Timestamped speech transcription with faster-whisper (MIT).

Whisper weights are MIT (OpenAI release, CTranslate2 conversion by SYSTRAN). The
model runs **only during offline indexing** — the query path never touches it, so
search stays CPU-only and under the latency budget.

Audio is consumed in 5-minute chunks produced by `src.media.ingest.iter_audio_chunks`
(16 kHz mono, ffmpeg pipe). Each chunk is transcribed, its timestamps are shifted
by the chunk offset, then the chunk is dropped before the next one is read.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from ..media.ingest import iter_audio_chunks
from ..util import get_logger

log = get_logger("audio")


@dataclass
class SpeechSegment:
    start: float
    end: float
    text: str
    lang: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    source: str = "speech"

    def to_dict(self) -> dict:
        return asdict(self)


def _resolve_model_path(model: str, models_dir: Path) -> Path | None:
    """Resolve only complete local artifacts; never hand Whisper a Hub model ID."""
    for candidate in (models_dir / f"faster-whisper-{model}", models_dir / model):
        files = (candidate / name for name in ("model.bin", "config.json", "tokenizer.json"))
        if all(path.is_file() and path.stat().st_size for path in files):
            return candidate
    return None


class WhisperTranscriber:
    """Lazy, chunked Whisper wrapper that never holds a full audio track."""

    def __init__(
        self,
        model: str = "small",
        models_dir: str | Path = "models",
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
        beam_size: int = 1,
        vad_filter: bool = True,
        min_segment_seconds: float = 0.4,
        chunk_seconds: float = 300.0,
        sample_rate: int = 16000,
    ) -> None:
        self.model_name = model
        self.models_dir = Path(models_dir)
        self.requested_device = device
        self.requested_compute = compute_type
        self.language = language
        self.beam_size = int(beam_size)
        self.vad_filter = bool(vad_filter)
        self.min_segment_seconds = float(min_segment_seconds)
        self.chunk_seconds = float(chunk_seconds)
        self.sample_rate = int(sample_rate)
        self._model = None
        self._device = "cpu"
        self._compute_type = "int8"

    # -- availability -----------------------------------------------------
    @staticmethod
    def installed() -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except Exception:
            return False

    @property
    def available(self) -> bool:
        return _resolve_model_path(self.model_name, self.models_dir) is not None and self.installed()

    def _pick_runtime(self) -> tuple[str, str]:
        device = (self.requested_device or "auto").lower()
        compute = (self.requested_compute or "auto").lower()
        if device == "auto":
            device = "cpu"
            try:  # only use CUDA when CTranslate2 actually sees a device
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    device = "cuda"
            except Exception:
                device = "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        return device, compute

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            device, compute = self._pick_runtime()
            path = _resolve_model_path(self.model_name, self.models_dir)
            if path is None:
                raise RuntimeError(f"Missing local faster-whisper weights: {self.model_name}")
            try:
                self._model = WhisperModel(str(path), device=device, compute_type=compute, local_files_only=True)
                self._device, self._compute_type = device, compute
            except Exception as exc:  # CUDA/cuDNN missing -> CPU INT8
                if (device, compute) == ("cpu", "int8"):
                    raise
                log.warning("whisper init failed on %s/%s (%s); retrying on CPU int8", device, compute, exc)
                self._model = WhisperModel(str(path), device="cpu", compute_type="int8", local_files_only=True)
                self._device, self._compute_type = "cpu", "int8"
            log.info("whisper ready: %s on %s/%s", self.model_name, self._device, self._compute_type)
        return self._model

    # -- transcription ----------------------------------------------------
    def transcribe_video(self, path: str | Path, duration: float | None = None) -> Iterator[SpeechSegment]:
        """Yield timestamped segments for one video, chunk by chunk."""
        if not self.installed():
            log.warning("faster-whisper not installed; skipping speech for %s", path)
            return
        model = self.model
        for offset, audio in iter_audio_chunks(
            path,
            sample_rate=self.sample_rate,
            chunk_seconds=self.chunk_seconds,
            total_duration=duration,
        ):
            try:
                segments, info = model.transcribe(
                    audio,
                    language=self.language,
                    beam_size=self.beam_size,
                    vad_filter=self.vad_filter,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                    word_timestamps=False,
                )
                lang = getattr(info, "language", None) or (self.language or "und")
                for seg in segments:
                    text = (seg.text or "").strip()
                    start = float(seg.start) + offset
                    end = float(seg.end) + offset
                    if not text or (end - start) < self.min_segment_seconds:
                        continue
                    yield SpeechSegment(
                        start=round(start, 3),
                        end=round(end, 3),
                        text=text,
                        lang=str(lang),
                        avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    )
            finally:
                del audio
            log.debug("transcribed %.0f-%.0fs of %s", offset, offset + self.chunk_seconds, Path(path).name)

    def info(self) -> dict:
        return {
            "model": f"faster-whisper {self.model_name} (CTranslate2)",
            "license": "MIT",
            "device": self._device,
            "compute_type": self._compute_type,
            "chunk_seconds": self.chunk_seconds,
            "vad": self.vad_filter,
        }
