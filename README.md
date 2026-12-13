# Arcella Moment Finder

Find a moment in your local footage by asking a question in English, Arabic, Kurdish Sorani, Badini, or Kurmanji. The workspace shows one playable timecode when it has enough evidence. Choose the interface language independently; answers use the question's selected or detected language.

## Setup on Linux

Install `uv`, Python 3.12, and local `ffmpeg`/`ffprobe` with VP8 and Opus support. Run the commands below from the directory containing this README. See [LICENSES.md](LICENSES.md) for component provenance and the unresolved contest scope of codec/runtime licenses.

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_models.py --models-dir models --skip-bge
.venv/bin/python scripts/download_models.py --models-dir models --skip-bge --check
.venv/bin/python app.py
```

Dependency installation and model provisioning need internet access once. `--check` verifies the pinned files without the network. Open [Arcella](http://127.0.0.1:8765) and select **Open workspace**. The [Review Preview](http://127.0.0.1:8765/?view=review#workspace) adds evidence excerpts, 0.1-second nudges, and browser-local timestamp corrections.

1. **Add footage:** select or drop videos and wait for the background jobs to finish.
2. **Ask:** enter a question and click **Find**. Choose a language explicitly if automatic detection guesses wrong.
   The workspace gives one best moment and a short answer in the query language. Appearance questions require visual support; if there is insufficient evidence, Arcella leaves out the timecode and shows up to five ranked candidates for review. Supported colored-shirt questions also check torso color against the background. Chronological object answers use adjacent overlapping detections from the one-second object index; this fast path can miss appearances between samples. Set `search.object_refine: true` in `config.yaml` to seek into the source video and refine an indexed match; that option can exceed the one-second search budget on long compressed videos and does not establish archive-wide first appearance.
3. **Jump:** the player opens and pauses at the time shown in the answer. Click that time to play from it, scrub the timeline, or copy the timecode. **Play** in the library opens the full video. The first playback of an incompatible format prepares a seekable local WebM; preparation time depends on the video's length.
    With the subject detectors installed, supported single-subject searches return a box with the answer. **Show subject** is on by default. Arcella prepares successive tracking windows during playback and hides the box when the object leaves or tracking loses it. Person answers report whole-body presence or supported shirt color; they do not infer identity, age, or gender. To install the detectors, run `.venv/bin/python scripts/download_models.py --skip-siglip --skip-bge --skip-whisper` and restart Arcella.
4. **Manage:** **Remove** deletes an uploaded copy from the library and compacts the index. **Clear all** removes the entire indexed library and its managed uploads. Originals indexed from other folders are preserved.

### Search a ClearCam recording

Run [ClearCam](https://github.com/roryclear/clearcam) separately on the same computer. In Arcella, open **Library → Import from ClearCam**, enter the camera name and recording date shown in ClearCam, and select **Import recording**. Arcella copies the MP4 from ClearCam’s local export endpoint on port `8080`, indexes it, and shows it as `ClearCam - <camera> - <date>.mp4`. Timecodes are relative to the exported recording. Removing it in Arcella deletes Arcella’s copy. You can also download the recording in ClearCam and use **Add footage** in Arcella.

### Bulk ingest

For directories of videos, including `.srt` or `.vtt` sidecars named to match the video:

```bash
.venv/bin/python cli.py index --videos /path/to/footage --out data/archive-index
.venv/bin/python cli.py serve --index data/archive-index
.venv/bin/python cli.py search 'When does a white car appear?' --index data/archive-index
```

Existing libraries work with the redesigned workspace and keep their IDs, source paths, and stored evidence. Use a separate directory or stop the web service before a CLI rebuild of the same index. To add temporal evidence to an older library, submit `POST /api/index/rebuild` or do an offline CLI `index --rebuild`.

`POST /api/index/objects` adds or refreshes chronological object and color evidence independently of the visual and speech embeddings. Appearance queries use the stored adjacent-frame evidence by default. `search.object_refine: true` enables slower source-frame seeking/refinement. The optional Grounding DINO model checks selected objects outside the fixed detector on a shortlist of source frames; this takes longer and cannot establish the first appearance across the whole video.

## How it works

| Package | Responsibility |
|---|---|
| [`src/media/`](src/media/) | Decode and sample by presentation time, extract embedded or sidecar subtitles, and prepare seekable local playback. |
| [`src/recognition/`](src/recognition/) | [SigLIP2](https://github.com/google-research/big_vision) embeds frames; [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) finds subject boxes, [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) check selected frames, and [OpenCV](https://github.com/opencv/opencv) follows motion and checks foreground color. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes during ingest. |
| [`src/language/`](src/language/) | Normalize spelling, map scene terms across five languages, and render a localized evidence-based answer. |
| [`src/storage/`](src/storage/) | Store six-second windows, frame and timed-text embeddings, and SQLite timestamps; publish a complete index after each library edit. Removal compacts stored evidence. |
| [`src/search/`](src/search/) | Rank with ONNX Runtime and FAISS on CPU. Return a playable answer only with a supported source-frame detection or a literal caption or speech match. |
| [`src/web/`](src/web/), [`ui/`](ui/) | Local HTTP routes and the browser workspace, with modules for library jobs, playback, subject tracking, localization, and review. |

Temporal motion helps rank video candidates and is insufficient on its own to timestamp a complex action or spatial relationship. English “when/where did … say [phrase]” questions require transcript evidence. Generated visual captions, burned-in subtitle OCR, face detection, and person identification are outside the pipeline.

## Challenge verification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python cli.py benchmark --index data/archive-index --ground-truth labels.json --runs 2
.venv/bin/python scripts/check_ui.py
```

The Chromium regression is `scripts/check_browser.cjs`. Run it against an empty, disposable instance with `ARCELLA_TEST_URL` set to its loopback URL. It needs Playwright, Chromium, `ffmpeg`, `espeak-ng`, and the generated `data/videos/demo_clip_1.mp4` (`.venv/bin/python scripts/make_demo_data.py`). `ARCELLA_TEST_CLEARCAM_PORT` enables the local export-fixture test; set it to the test app's configured `app.clearcam_port`.

The label file is a JSON array of `{query, video_name, start_sec, end_sec, lang?, pair_id?, video_id?}`. Use the exact filename, or the numeric index video ID to distinguish duplicate names. Use a shared `pair_id` for independently reviewed questions targeting the same event. The hit threshold is temporal IoU ≥ 0.5 among the first five results by default. `--baseline` disables action reranking for an A/B test; `--url http://127.0.0.1:8765` measures the live HTTP path instead of the in-process engine. See the [judging protocol](docs/JUDGING.md) for the measurements and replay commands.

On procedural data, the 14 December twelve-video rerun scored **63.9% recall@5** with mean best temporal IoU **0.577** across 288 template-generated labels; warmed-engine p95 was **21 ms**. A separate five-video synthetic stop fixture scored 100% recall@5 on five language variants with action reranking enabled and 0% without it. These controlled results are not real-world accuracy claims. The rights-cleared one-hour Gdańsk walk has been used for unlabelled latency and consistency checks only. See [JUDGING.md](docs/JUDGING.md) for the protocol, native-speaker and reference-device checks, and [LICENSES.md](LICENSES.md) for runtime packaging provenance.

## License

Arcella-authored source code is licensed under Apache-2.0; see [`LICENSE`](LICENSE). The scene lexicon, model weights, dependencies, and user-provided media have separate licenses and attributions listed in [`LICENSES.md`](LICENSES.md). Do not treat the source-code license as a blanket license for those materials.

See the [model card](docs/MODEL_CARD.md), [data card](docs/DATA_CARD.md), [judging protocol](docs/JUDGING.md), and [third-party license inventory](LICENSES.md).
