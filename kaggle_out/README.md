# Arcella Agent Training Corpus

Offline corpus for a single agent that does three jobs at once:
**find the moment**, **translate the question**, and **understand Kurdish**.

Everything is derived from the CC-BY-4.0 scene lexicon in
`src/resources/lexicon.json`, so every query token is traceable to a licensed term
and nothing free-form is invented.

## Contents

| path | rows | purpose |
|---|---|---|
| `videos/*.mp4` | 300 | procedural clips, 320x240, 10 fps |
| `frames/<video>/*.jpg` | 9000 | 1 fps sampled frames |
| `frames.csv` | 9000 | frame -> video / scene / time index |
| `embeddings/frames_siglip2.npy` | 9000 | float32 [N,768] frame embeddings |
| `embeddings/queries_siglip2.npy` | 34040 | float32 [M,768] query embeddings |
| `annotations/moments.jsonl` | 1800 | ground-truth interval + 4-language queries |
| `annotations/moment_queries.jsonl` | 34040 | flattened (moment, kind, lang, text) |
| `annotations/translations.jsonl` | 8510 | parallel EN/AR/CKB/KMR rows |
| `annotations/frame_labels.csv` | 9000 | frame-level scene concepts |
| `annotations/concepts.jsonl` | 52 | the closed vocabulary |
| `manifest.json` | — | counts, hashes, generator settings |

Total on disk: **~556 MB** (videos 337 MB, embeddings 131 MB, frames 70 MB,
annotations 19 MB).

Languages: **en** English, **ar** Arabic, **ckb** Kurdish Sorani (Arabic script),
**kmr** Kurdish Badini/Kurmanji (Latin script).

## Measured findings (run these yourself before training)

Two measurements decide how you should use this corpus:

1. **Zero-shot SigLIP2 on clip-art is weak** — the ground-truth frame ranks #1 for
   only ~1.3% of queries, and mean similarity *inside* the true interval (0.080)
   is slightly *below* the best distractor (0.097). This is expected: SigLIP2 was
   trained on natural photographs, and these frames are vector shapes, which fall
   outside its pretraining distribution.
2. **A trained linear head reaches 86.3% subject accuracy** against 3.6% chance
   (1/28 classes) on the same frozen embeddings. So the features are informative —
   they are simply not usable as a raw nearest-neighbour index.

**Conclusion: fine-tune, do not probe.** Train a projector/adapter on top of the
frozen embeddings (what `kaggle_notebook.py`, shipped in this dataset, does), or
fine-tune the tower
itself if you have GPU hours. Do not expect zero-shot cosine search to work here.

## Tasks you can train from this

1. **Moment retrieval** — input a query + frame timeline, output `(start_sec, end_sec)`.
   Use `embeddings/frames_siglip2.npy` + `embeddings/queries_siglip2.npy`: no video
   decoding needed on Kaggle, and the whole corpus fits comfortably in RAM.
2. **Translation** — `translations.jsonl` gives aligned EN/AR/CKB/KMR strings; train
   a seq2seq or contrastive projection between any pair of the four.
3. **Kurdish scene understanding** — `translations.jsonl` restricted to
   `ckb`/`kmr`, plus `frame_labels.csv`, links Kurdish words to visual concepts.

Scene balance: every one of the 28 renderable concepts appears 53-76 times across
the 1800 moments, so no subject is starved.

## Quick start on Kaggle

1. Upload this folder (or `arcella-agent-corpus.zip`) as a Kaggle Dataset.
2. New Notebook → Add Input → select the dataset.
3. Paste `kaggle_notebook.py` into a cell and run — it needs no internet and no
   model download: all features are precomputed `.npy` files.
4. The notebook trains three heads (moment / translation / Kurdish semantics) and
   prints validation IoU. A trained adapter is the expected way to use this data;
   zero-shot cosine search is not.

## Licenses


* Scene lexicon: **CC-BY-4.0**
* Procedural videos and frames: **CC0-1.0** (rendered by our own OpenCV code)
* Embeddings: derivative of **Apache-2.0** SigLIP2

No face detection, no recognition, no identity attributes anywhere in this corpus.
Retrain/redistribute freely (CC0 videos, CC-BY lexicon — keep attribution).
