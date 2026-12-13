# DATA CARD — Arcella Moment Finder

## Dataset Overview
The production index derives from user-provided local footage, subtitles, and audio. It depends on a small CC-BY-4.0 lexicon for multilingual scene queries. The optional synthetic training corpus is separate from the production index.

## Lexicon (src/resources/lexicon.json)

| Property | Value |
|----------|-------|
| **Format** | JSON |
| **Entries** | Scene, object, and action concepts in English, Arabic, Sorani, Badini, and Kurmanji; see the versioned JSON and the project-authored regional entries in [`src/language/lexicon.py`](../src/language/lexicon.py). |
| **License** | CC-BY-4.0 (see LICENSES.md) |
| **Attribution** | "Arcella moment finder scene lexicon, curated by the Arcella team, licensed CC-BY-4.0" |
| **Content** | Generic concepts only: e.g. `person`, `car`, `running`, `crowd`, `mountain`, `fire`, `playing`, `eating`, `sleeping`. |
| **Exclusions** | No personal names, no identity attributes, no biometric terms, no face‑related vocabulary. |
| **Languages** | English (`en`), Arabic (`ar`), Sorani (`ckb`), Badini (`kmr-x-badini`), Kurmanji (`kmr`) |
| **Creation** | Project-maintained multilingual vocabulary and example phrases. No native-speaker quality review is recorded for the full lexicon. |
| **Version** | 1.3.0 (see lexicon.json `"version"` field) |
| **Model Bridge** | The lexicon maps query terms to concept IDs, which are used for zero‑shot clip tagging via the SigLIP2 text encoder. Concept embeddings are stored in `index/concepts.npy` and `index/concepts.json`. |

## Index Artifacts (generated per video library)

| Artifact | Format | Size (approx.) | Purpose |
|----------|--------|----------------|---------|
| `index.sqlite` | SQLite 3 with WAL | Scales with frames, clips, text, motion events, and optional object observations | Video metadata, timestamps, clip windows, timed text, motion-to-still events, and (when enabled) chronological object tables. |
| `frames.f32` | NumPy memmap | 768 × n_frames rows | SigLIP2 1‑FPS frame embeddings. Written incrementally; never loaded fully into RAM. |
| `clips_vis.f32` | NumPy memmap | 768 × n_clips rows | Mean embedding per 6‑s sliding‑window clip (with motion delta). |
| `speech_emb.f32` | NumPy memmap | 768 dimensions per segment (1024 for legacy bge-m3) | Embeddings of timed captions and Whisper transcripts. |
| `clips.faiss` | FAISS IndexFlatIP binary | n_clips × 768 | Flat inner‑product index for visual‑clip similarity search (CPU only). |
| `speech.faiss` | FAISS binary | Vector per text segment | Timed caption and transcript retrieval on CPU. |
| `meta.json` | JSON | ~1 KB | System configuration: dimensions, fps, window/stride, model provenance, peak RSS. |
| `concepts.npy` | NumPy binary | K × 768 (K = number of lexicon concepts) | Zero‑shot concept vocabulary for clip tag scoring. |
| `concepts.json` | JSON | ~1 KB | Phrase → concept_id mapping for the zero‑shot tagger. |
| `objects`, `object_scans` | SQLite tables | Scales with sampled detections | Optional 1-FPS chronological YOLOX-S boxes and foreground/shirt-color evidence, with scan version and sampling metadata. Matching colors require adjacent overlapping observations. |

## Pre‑processed Audio (index time only)

| Artifact | Format | Notes |
|----------|--------|-------|
| Caption and transcript text | UTF‑8 strings with timestamps | Stored in SQLite for retrieval and result evidence; may reproduce names or personal information present in the source. |
| 16 kHz mono PCM audio chunks | WAV / raw s16le | 5‑minute chunks; each chunk transcribed independently. No full‑audio load. |

## Ethical Safeguards
- **Privacy**: The lexicon contains only generic scene / object / action terms. No personal identifiers, no faces, no biometrics.
- **Scope**: No external video corpus is required. Footage and transcript rights remain with their owners; the model licenses do not grant rights to the input footage.
- **Transparency**: Every data artifact and its provenance is documented in this card and in `LICENSES.md`.
- **Licensing**: The lexicon is CC-BY-4.0. See [LICENSES.md](../LICENSES.md) for separate model and source-data terms.

## Optional synthetic corpus

[`kaggle_out/README.md`](../kaggle_out/README.md) is the corpus card. It describes the 300 procedural CC0-1.0 clips, 1,800 labeled intervals, CC-BY-4.0 lexicon-derived queries, and frozen SigLIP2 embeddings. This corpus has no real archive footage or native-speaker validation. The running engine does not load a corpus-trained adapter.

[`scripts/make_action_fixture.py`](../scripts/make_action_fixture.py) generates original shapes and labels for a car stopping, passing, or already parked, with optional stops in the wrong place and in the wrong color. The generated clips and labels are CC0-1.0 and contain no people. Its optional six-hour variant is mostly static and contains one labeled event. The five question variants are authored for the fixture and are not native-speaker judgments. See [judging protocol](JUDGING.md) for the separate rights-cleared evaluation set.

## File Structure (post‑index)

```
data/index/
├── meta.json            # system config + provenance
├── index.sqlite         # relational metadata
├── frames.f32           # 768 × N  (memmap)
├── clips_vis.f32        # 768 × M  (memmap)
├── speech_emb.f32       # 768 × S (new indexes; memmap)
├── clips.faiss          # FlatIP over clips_vis
├── speech.faiss         # FlatIP over speech_emb
├── concepts.npy         # K × 768
└── concepts.json        # phrase → concept_id mapping
```
