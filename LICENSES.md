# Arcella — Model, Data, and Runtime Licenses

**Submission status:** The organizer's listed licenses are Apache-2.0, MIT, BSD, CC BY, and CC0. The pinned model checkpoints are Apache-2.0 or MIT; the scene lexicon is CC BY 4.0; Arcella-authored source is Apache-2.0. The app no longer packages the unlicensed Arcella company logo. Dependency-scope compliance is unresolved: the development runtime calls a system FFmpeg build under GPL-3.0-or-later, while the pinned `opencv-python-headless` wheel includes LGPL-2.1 FFmpeg. Neither license is in the listed set. Confirm whether system tools and transitive wheel components are in scope before claiming contest compliance.

**Project source:** Arcella-authored source code is licensed under Apache-2.0; see the root [`LICENSE`](LICENSE). Third-party assets and dependencies keep the separate terms described below and in their upstream notices. This source license does not change the licenses on model weights, the lexicon, software dependencies, or user footage.

## Models and data

| Artifact | License and source | Use |
|---|---|---|
| SigLIP2 base/16 224 | Apache-2.0 base checkpoint. [Google Big Vision](https://github.com/google-research/big_vision); [checkpoint and card](https://huggingface.co/google/siglip2-base-patch16-224); [pinned ONNX INT8 export](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/tree/ba1f3b0843f24bc5417d38e19c37b287d719b2f4). The export card identifies the Apache-2.0 base. | Visual frames, queries, timed captions, and transcribed speech. |
| YOLOX-Nano ONNX | Apache-2.0. [Megvii license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE); [official YOLOX-Nano export, release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0). SHA-256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`. | Optional source-frame subject verification and box overlay. |
| YOLOX-S ONNX | Apache-2.0. [Megvii license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE); [official YOLOX-S export, release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0). SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`. | Chronological object observations and periodic playback verification. |
| Grounding DINO Tiny ONNX | Apache-2.0. [IDEA Research](https://github.com/IDEA-Research/GroundingDINO), [base checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [pinned UINT8 export](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/tree/ff690b0a8050566c290287545bd059350f3e9096). | Optional two-frame verification of selected objects outside the fixed detector. |
| RT-DETRv2 R18 ONNX | Apache-2.0. [Upstream GitHub](https://github.com/lyuwenyu/RT-DETR), [base checkpoint](https://huggingface.co/PekingU/rtdetr_v2_r18vd), [pinned UINT8 export](https://huggingface.co/onnx-community/rtdetr_v2_r18vd-ONNX/tree/936f90b6a476c6da4dfe053fc521af55285976ba). SHA-256 `4b839c46187b77fc620c770de0be6790637b98afde9b386232b0fcf74382eb3c`. | Second detector for difficult source frames and short tracking gaps. |
| Whisper small | MIT. [OpenAI Whisper](https://github.com/openai/whisper); [pinned CTranslate2 conversion](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120). | Offline transcription at ingest. |
| Silero VAD v6 | MIT. [Silero VAD](https://github.com/snakers4/silero-vad); ONNX checkpoint distributed in [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1/faster_whisper/assets). | Filters silence before transcription. |
| bge-m3 | MIT. [BAAI FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding); [checkpoint](https://huggingface.co/BAAI/bge-m3); [pinned ONNX INT8 export](https://huggingface.co/onnx-community/bge-m3-ONNX/tree/25b9af8e87a38eb120cfe87125383677b9cd309e). | Optional compatibility with old indexes. |
| Scene lexicon, regional vocabulary and lexicon-derived queries | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Attribution: “Arcella Moment Finder scene lexicon, curated by the Arcella team, licensed CC-BY-4.0.” | English, Arabic, Sorani, Badini, and Kurmanji query vocabulary. |
| Badini interface glossary entries | MIT. [Badini Language Project](https://github.com/badini-local-project/Badini-Language-Project/tree/99c157e1da63f985329290acad93c851baed4335); [attribution and license](docs/third-party/badini-language-project.txt). | Two local interface terms: “Browser” and “Internet.” |
| Procedural corpus video and frames | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). See [corpus data card](kaggle_out/README.md). | Separate synthetic evaluation and training data. |
| Procedural stop benchmark clips and labels | [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). See [data card](docs/DATA_CARD.md). | Controlled stop-versus-pass and six-hour offline tests. |

[`scripts/download_models.py`](scripts/download_models.py) pins the revisions and verifies the files it provisions. See the [model card](docs/MODEL_CARD.md) and [data card](docs/DATA_CARD.md) for uses and limits. User footage and derived captions and transcripts are subject to the source owner's rights. The deployment does not download upstream training corpora or require a paid API or Kaggle training.

## Alternatives reviewed

- [KLPT](https://github.com/sinaahmadi/klpt) uses CC BY-SA 4.0, and [InterdialectCorpus](https://github.com/KurdishBLARK/InterdialectCorpus) uses CC BY-NC-SA 4.0. Neither is included.
- [KurdishMT](https://github.com/sinaahmadi/KurdishMT) has an Apache-2.0 repository, focuses on Sorani–English, and documents several separately sourced corpora and embeddings. Arcella uses its scene lexicon for all three Kurdish varieties.
- [MoViNet](https://github.com/tensorflow/models/tree/master/official/projects/movinet) offers fixed video action classes with Kinetics-trained checkpoints. The project uses OpenCV frame processing and SigLIP2 windows for temporal ranking, because these action classes would not establish the timing or spatial details of a free-form footage question.

## Branding

The workspace displays “Arcella” as text. It does not package the third-party company logo; no open license for that logo was found.

## Software dependencies

Playback uses OpenCV's [Lucas–Kanade optical flow](https://github.com/opencv/opencv), with two-stage confidence association inspired by [ByteTrack](https://github.com/ifzhang/ByteTrack) (MIT). Arcella implements the association locally and does not bundle ByteTrack code or checkpoints.

**Optional ClearCam connection:** [ClearCam](https://github.com/roryclear/clearcam) is a separate GPL-3.0 application. Arcella reads its local MP4 export endpoint; no ClearCam code, model, or face metadata is bundled or loaded into Arcella.

The main Python projects include ONNX Runtime (MIT), FAISS (Apache-2.0), CTranslate2 and faster-whisper (MIT), Hugging Face tokenizers and Hub client (Apache-2.0), OpenCV (Apache-2.0), NumPy and psutil (BSD), and FastAPI, Uvicorn, python-multipart and PyYAML (MIT).

**Codec dependency:** The project calls system-installed `ffmpeg` and `ffprobe` for media metadata, speech, subtitles, and fallback playback; no FFmpeg executable is bundled in the source tree. The development machine supplies a GPL-3.0-or-later build (`ffmpeg -L`). The pinned `opencv-python-headless==4.10.0.84` wheel also bundles LGPLv2.1 FFmpeg according to its [upstream package license notice](https://pypi.org/project/opencv-python-headless/4.10.0.84/#licensing). Neither GPL-3.0 nor LGPL-2.1 is among the organizer's listed licenses. Whether externally installed system tools and transitive wheel contents are in the competition's licensing scope requires organizer confirmation; treat this as an unresolved submission blocker. Retain upstream model licenses, notices, and data attribution when packaging.
