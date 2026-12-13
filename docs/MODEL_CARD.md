# MODEL CARD — Arcella Moment Finder

## Model Overview
Arcella Moment Finder is an offline video moment retrieval system. It ranks five timestamp intervals from indexed footage for queries in Sorani, Badini, Kurmanji, Arabic, and English. The target is under one second per query on the reference laptop CPU; that device and the hidden footage have not been tested.

## Models Used

| Modality | Model | License | HF Hub ID (offline) | Key Properties |
|----------|-------|---------|---------------------|----------------|
| **Visual Encoder** | SigLIP2 (base, patch 16, 224×224) — INT8 ONNX | Apache-2.0 | `onnx-community/siglip2-base-patch16-224-ONNX` | 768-dim L2-normalised embedding. Image tower: vision model int8 ONNX. Text tower: text model int8 ONNX. Shared space, cosine similarity = dot product. |
| **Chronological object indexing** | YOLOX-S — ONNX | Apache-2.0 | `Megvii-BaseDetection/YOLOX`, release `0.1.1rc0` | Optional CPU scan at 1 FPS stores class, box, and foreground-color evidence in SQLite. Adjacent overlapping boxes confirm short-term evidence; missed or brief appearances remain possible. |
| **Subject localization and tracking** | YOLOX-Nano — ONNX | Apache-2.0 | `Megvii-BaseDetection/YOLOX`, release `0.1.1rc0` | Optional CPU detector verifies source frames for supported COCO classes. Playback links detections with local association and forward/backward Lucas–Kanade optical flow in short windows. Small, occluded, or stylized subjects may be missed. |
| **Subject recovery** | RT-DETRv2 R18 — UINT8 ONNX | Apache-2.0 | `onnx-community/rtdetr_v2_r18vd-ONNX` | Optional second CPU detector for a bounded set of difficult frames and short tracking gaps. Arcella uses 416×416 inputs for CPU latency; this configuration has not been evaluated on COCO. |
| **Open-vocabulary object check** | Grounding DINO Tiny — UINT8 ONNX | Apache-2.0 | `onnx-community/grounding-dino-tiny-ONNX` | Optional CPU verification of a small set of selected object phrases on ranked source frames. It is not an archive-wide detector and can exceed the one-second target. |
| **Timed text encoder** | SigLIP2 text tower (ONNX INT8) | Apache-2.0 | Same as the visual encoder | New indexes embed timestamped captions and Whisper segments in the same 768-dimensional space as visual queries. |
| **Legacy text encoder** | bge-m3 (ONNX INT8) | MIT | `onnx-community/bge-m3-ONNX` | Used only when reading or appending an older bge-m3 speech index. |
| **Audio / Speech** | Whisper small (CTranslate2) | MIT | `Systran/faster-whisper-small` | 16 kHz mono transcription. Runs only at index time; query path never calls Whisper. |
| **Audio / Silence** | Silero VAD v6 (ONNX) | MIT | Bundled in `faster-whisper==1.2.1` | Filters silent portions of audio chunks during indexing. |
| **Query Bridge** | Curated CC-BY-4.0 lexicon | CC-BY-4.0 | — | Scene, object and action vocabulary: Sorani, Badini, Kurmanji, Arabic, English. No identity terms. |

## Model Descriptions

### Object observations and playback tracking
YOLOX-S can build a query-independent, one-frame-per-second object index. For supported colors, OpenCV GrabCut estimates visible foreground color; a color is stored as confirmed evidence only when the same color appears on adjacent overlapping detections. This does not establish object identity. During playback, YOLOX-Nano detections and local box association are supplemented by short-term forward/backward Lucas–Kanade optical flow. Tracking is generated in bounded windows and may lose the subject during occlusion, scene changes, or weak visual texture.

### Grounding DINO Tiny
The optional Grounding DINO Tiny UINT8 ONNX model checks selected object phrases on a small shortlist of ranked source frames and verifies the candidate in a nearby frame. It does not scan the whole archive chronologically, so it cannot establish a video's earliest appearance. Its CPU inference can take several seconds.

### SigLIP2 (Significant Language-Image Pre-training 2)
SigLIP2 is a multimodal model that jointly embeds images and text in a shared 768-dimensional space. It was released by Google under the **Apache-2.0** license. The ONNX INT8 export used here is a derivative of the Apache-2.0 checkpoint and is therefore also Apache-2.0. SigLIP2 does not use any NC (Non-Commercial) weights.

### bge-m3
BAAI's bge-m3 is an MIT-licensed multilingual text embedding model. The optional INT8 export is maintained for compatibility with legacy indexes only and is not needed to run new indexes.

### Whisper small (OpenAI → Systran CTranslate2)
The Whisper model transcribes speech to text with timestamps. The original OpenAI Whisper weights and the Systran CTranslate2 distribution are MIT-licensed. Whisper runs offline during indexing; the search path never invokes it.

## Dataset Description
The engine indexes the supplied footage and uses a project-maintained [scene lexicon](../src/resources/lexicon.json) licensed CC-BY-4.0. The separate synthetic corpus is documented in the [data card](DATA_CARD.md); no corpus-trained adapter is loaded by the engine.

## Ethical Safeguards
- **Privacy**: The visual system tags generic scenes, objects, and actions. No face detection or re-identification model is included. Source captions and speech may contain names that the system transcribes verbatim; these are not identity assignments inferred from the footage.
- **Scope**: The system only answers "what and when" in a video — it does not classify emotions, predict behaviours, or make demographic inferences.
- **Transparency**: Every model, dataset, and license is documented in `MODEL_CARD.md` and `DATA_CARD.md`.
- **Licensing**: The model weights use Apache-2.0 or MIT. The Ask the Footage briefing video says open licenses only and rules out non-commercial model weights and paid cloud APIs. See [LICENSES.md](../LICENSES.md) for runtime and distribution dependencies; confirm any further category-specific scope in the candidate dashboard.
- **CPU‑only search**: The query engine forces `CUDA_VISIBLE_DEVICES=""` at import time and asserts that only CPU providers are active. No GPU inference is performed at runtime.

## Limitations
- **Show subject** starts with a source-frame box and links nearby detections during playback. It can abstain on weak or competing detections, and it may miss small, partly hidden, or poorly lit subjects. Shirt colors are checked against pixels in the person's torso and adjacent background; a garment is not separately detected. Person descriptors map to the generic whole-body person class. The tracker does not identify people or verify their age, gender, full actions, or spatial relations. The backward scan is bounded, especially for long footage, and the timecode is the earliest verified sighting among the checked frames.
- The chronological object index samples at 1 FPS and may miss short appearances. Its adjacent-observation evidence is the default fast answer path. Optional source-frame refinement (`search.object_refine: true`) is slower on long compressed videos. Grounding DINO checks only selected ranked frames and is a slower fallback; neither establishes archive-wide first appearance for arbitrary objects.
- The lexicon is not a general translator. Unsupported idioms and inflections, out-of-vocabulary details, and cross-language speech queries can rank poorly. Arabic-script Badini has limited project-authored coverage; the translations and dialect coverage have not been audited by native speakers. Kurdish speech recognition has not been validated.
- Whisper processes audio in five-minute chunks; speech crossing a chunk boundary can be split or missed. Text subtitles are extracted from the source; burned-in text and generated visual captions are outside the current pipeline.
- The stop reranker uses scene-level motion followed by stillness. It can miss a stop when the camera continues moving, or attribute another part of the scene's motion to the queried object. It does not track objects or verify that an object stopped in a specific spatial relation. One-frame-per-second sampling can miss short actions.
- A six-second visual window can mix multiple events. For indexes up to `search.frame_scan_limit`, the engine also scores sampled frames and uses a matching frame to anchor each returned visual interval. Text matches use source caption or Whisper boundaries; these boundaries can be imprecise. See [judging results](JUDGING.md#local-retrieval-results) for both synthetic evaluation sets. Archive, fixed-camera, phone, and drone evaluation with native-speaker questions remains outstanding.
