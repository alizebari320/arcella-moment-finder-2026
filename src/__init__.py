"""Arcella Moment Finder — offline multilingual video moment retrieval.

Modules
-------
ingest            streaming 1-FPS frame + 16 kHz audio chunking (constant RAM)
vision_encoder    SigLIP2 ONNX INT8 image/text tower (Apache-2.0)
audio_indexer     faster-whisper timestamped transcription (MIT), index-time only
text_encoder      bge-m3 ONNX INT8 multilingual embeddings (MIT)
lexicon           CC-BY-4.0 Sorani/Badini/Arabic/English query bridge
indexer           sliding-window clips, concept tags, FAISS + SQLite, memmaps
moment_finder     visual/speech/tag/motion fusion + frame-level span tightening
engine            CPU-enforced, timed search API
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
