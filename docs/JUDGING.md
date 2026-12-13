# Arcella judging protocol

**Results status (14 December):** The controlled retrieval figures below document procedural runs, not hidden-footage evaluation. The five-video stop/pass/park fixture with hard negatives ranked its target first for all five team-provided language variants with action reranking enabled (recall@5 100%; mean best temporal IoU 1.000); disabling it gave recall@5 0% and mean best temporal IoU 0.300. YOLOX-S detected no objects in these schematic clips, so this measures scene-level stop-event reranking only. A separate twelve-video procedural run scored 63.9% recall@5 and 0.577 mean best tIoU across 288 labels. The current tree passes 25 unit tests, the disposable Chromium regression, and a responsive browser check from 320 to 1,440 px. These procedural results do not establish real-world accuracy. Native-speaker evaluation and the reference-device scale check remain outstanding.

## Build the native-speaker evaluation set

1. Use rights-cleared footage across archive, fixed-camera, phone and drone sources. Record the source, license, author and attribution in a separate manifest and keep it with the labels. Avoid subjects or questions that require identifying people.
2. Split by original recording before development or tuning. Keep near-duplicates and excerpts from the same recording in the same split. Include close distractors such as a white car passing the gate, a car already parked, and a stop at a different location.
3. Independently label the start and end of each action. Resolve disagreements before scoring. Have native speakers write natural questions about each labeled event independently in English, Arabic, Sorani, Badini and Kurmanji. Use local spelling and both scripts for Badini submissions if your speakers use both.
4. Give all language variants of a moment a common `pair_id`. Use exact `video_name` filenames or numeric index `video_id` values and timestamps in seconds relative to the beginning of each video. `rank` reports the first result meeting the temporal IoU threshold, and `best_iou_rank` reports the result with the best overlap.

Example label (repeat with the same `pair_id` for the other languages):

```json
[{"query":"When did a white car stop in front of the gate?","lang":"en","pair_id":"fixed-001-stop","video_name":"fixed-001.mp4","start_sec":21.0,"end_sec":25.0}]
```

Language codes: `en`, `ar`, `ckb` (Sorani), `kmr-x-badini` (Badini), and `kmr` (Kurmanji). Compare recall@5 and temporal IoU overall and by language, and use the paired Kurdish-minus-English differences. Inspect English-hit/Kurdish-miss pairs before revising vocabulary or ranking. Save separate reports for each footage source if measuring source-specific results.

## Reproduce the controlled A/B test

```bash
.venv/bin/python scripts/make_action_fixture.py /tmp/arcella-fixture --six-hours --hard-negatives
.venv/bin/python cli.py index --videos /tmp/arcella-fixture/short --out /tmp/arcella-fixture/action-index --no-audio
.venv/bin/python cli.py benchmark --index /tmp/arcella-fixture/action-index --ground-truth /tmp/arcella-fixture/labels.json --baseline
.venv/bin/python cli.py benchmark --index /tmp/arcella-fixture/action-index --ground-truth /tmp/arcella-fixture/labels.json
```

The short fixture has one target, a pass, and an already-parked car. `--hard-negatives` adds a red car stopping at the gate and a white car stopping away from it. With both added, the target ranked first at 1.0 temporal IoU for all five language variants. The optional six-hour version is almost entirely stationary and demonstrates index size, offline operation, and search overhead for that distribution. It cannot stand in for six hours of varied footage or a native-speaker benchmark.

### Fresh working-tree A/B rerun (14 December)

The latest local tree was re-indexed from the five short CC0 schematic clips with `--hard-negatives` (115 one-second samples, 35 clips, no speech). Three warmed runs per language completed both variants within the one-second engine budget. With `search.action_rerank` enabled, all five labels hit at rank 1 with mean best tIoU 1.000; p95 search latency was 14.4 ms and reported peak RSS was about 751 MiB. With action reranking disabled, recall@5 was 0%, mean best tIoU 0.300, and p95 latency was 15.8 ms. YOLOX-S detected zero objects in all five clips. This isolates the contribution of generic image-change stop-event reranking on one synthetic event and its four schematic distractors; it is not evidence of general action accuracy.

## Local retrieval results

| Procedural benchmark | Labels | Recall@5 | Mean best temporal IoU |
|---|---:|---:|---:|
| `clip_00000`–`clip_00003`, before frame-anchored ranking | 96 | 79.2% | 0.664 |
| Same four videos and labels, revised engine | 96 | 84.4% | 0.731 |
| `clip_00180`–`clip_00191`, 14 Dec current tree | 288 | 63.9% | 0.577 |
| Five-video stop/pass/park hard-negative fixture, current local tree | 5 | 100% | 1.000 |

The labels use the four template-generated `queries.place` variants per moment in `kaggle_out/annotations/moments.jsonl` (72 moments each in English, Arabic, Sorani, and Kurmanji; no Badini labels). Recall@5 was 68.1% for English and 62.5% for each other language; paired Sorani and Kurmanji differences were −5.6 percentage points. Mean best tIoU was 0.614 for English, 0.571 for Arabic and Sorani, and 0.550 for Kurmanji. These are procedural labels, not native-speaker judgments. The 14 December run indexed 360 one-second samples from twelve 30-second videos in 58.8 seconds (703 MiB peak during indexing); its warmed one-run benchmark had p50 17.0 ms, p95 21.0 ms, maximum 28.4 ms, and 750.6 MiB reported peak RSS. It scored 184 hits among 288 labels. These figures apply to this small procedural corpus and development CPU.

### Rights-cleared Gdańsk smoke check (unlabelled)

The CC BY 3.0 Gdańsk walking-tour index contains 3,601 one-second samples. On 14 December, six English queries were run three times each through the warmed CPU engine. The p50 was 16.4 ms, p95/max 52.9 ms, and peak RSS 750.9 MiB. Model-supported outputs included a green-car candidate at `00:15:05` and a person at `00:00:14`; the bus/crosswalk, elephant, purple-truck, and white-car/gate questions had no verified answer timecode. This was a smoke test with no independent timestamp labels; these outputs do not measure real-footage accuracy or first-appearance recall. Audio transcription was disabled for this index.

## Workspace rebuild checks

- The offline Chromium regression exercised browser upload, caption and Whisper timing, seekable playback, one timestamp and timeline marker, abstention, ranked-candidate review/playback without an unsupported timecode, removal, clear-all, and interrupted ClearCam import and retry. The browser and server ran with only loopback available.
- The 14 December Chromium regression ran on a fresh disposable instance with loopback only: all five interface languages and RTL at 320 px, upload, caption and Whisper timing, range playback, ranked-candidate review, removal, clear-all, and invalid-upload recovery passed without browser errors or external requests. A separate English/Sorani layout matrix from 320 to 1,440 px caught and fixed a desktop upload-zone collapse; the drop zone, filter and result list are at least 270 px wide in the desktop sidebar.
- On 14 December, the read-only live API/UI smoke check passed eight English, Arabic, Sorani, Badini, and Kurmanji searches plus thumbnail and HTTP-range playback checks on the existing one-video demo library. The previously slow bare Badini “red car” phrase now returns five ranked candidates without claiming a verified timecode (14.6 ms engine, 15.9 ms loopback HTTP). This is a small development-library regression check, not hidden-footage evaluation.
- On a disposable copy of an existing one-video library, five questions found the car at `00:00:00` and five corresponding red-car questions returned no timecode. Chromium verified automatic Badini answering with a Sorani interface, playback tracking and its default-on toggle, and browser-local review corrections. The ten API searches took up to 477 ms in the engine; peak server RSS was 773.9 MiB.
- A fresh offline build of the five-video procedural stop fixture ranked the target first for all five questions (100% recall@5, 1.000 mean best temporal IoU). Ten warmed CPU measurements had 14.7 ms p95 latency and 749.8 MiB peak process RSS. This is one labeled moment, with four synthetic distractor videos and no speech.

These are regression checks on the development machine. They do not replace the native-speaker evaluation or reference-device run below.

The 13 December current-tree rerun used the five-video fixture and its five independently worded but team-authored language queries. Every target ranked first with temporal IoU 1.000. Indexing took 35.4 seconds for 115 samples (721.5 MiB peak during indexing); the warmed engine reported 17.7 ms first, 18.9 ms p50, 28.3 ms p95/max, and 751 MiB process peak. YOLOX-S returned zero detections for these 160×90 schematic drawings, so this result does not validate vehicle recognition, object-level stopping, spatial relations, or real-footage quality.

## Small-subject appearance check

A 38-second disposable clip placed the public-domain [NASA photo from scikit-image](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.astronaut) at 64×64 pixels from 4 to 12 seconds, then at 360×360 pixels from 32 seconds onward. On the same index, commit `54d1305` answered the person-appearance question at 32.0 seconds; RT-DETRv2 recovered the first appearance at 4.0 seconds. Both builds withheld a timestamp for the absent red car. With the detector already loaded, the updated person query took 409 ms on the development CPU. This fixture tests a small early subject followed by a larger later view; broader archive recall remains unmeasured.

On the existing one-video development library, the old person-appearance answer was 37.0 seconds. The revised answer was 4.0 seconds in all five languages, with up to 727 ms engine latency across those five offline searches. That earlier sighting is model-supported; this clip does not have a human-labeled first appearance.

## Run the full scale check on the reference device

Provision models and dependencies first. Disable external networking before indexing and searching, leaving localhost available. Use the real six-hour archive and run without `--no-audio` to include transcription. Record CPU model, core count, RAM, input duration and resolution, wall-clock indexing time and peak RSS. Start the service, wait for it to accept requests, and run the HTTP benchmark before opening the UI or issuing other test queries:

```bash
.venv/bin/python cli.py benchmark --url http://127.0.0.1:8765 --ground-truth labels.json --runs 5
```

Report first-request, p95 and maximum HTTP latency along with server peak RSS. The HTTP measurement ends when timestamps arrive; first playback conversion is separate. Verify the footage and labels have commercially usable accepted licenses and keep their cards with the submission. See [LICENSES.md](../LICENSES.md) for the existing media-runtime license question; do not mark the package compliant until that scope is resolved.
