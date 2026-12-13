#!/usr/bin/env python3
"""Build the offline Kaggle training corpus for the Arcella moment-finder agent.

Output layout (default ``kaggle_out/``)::

    videos/clip_00000.mp4 ...           procedurally rendered, 1 fps, H.264
    frames/<video>/000.jpg ...          same frames as JPEG (vision training)
    frames.csv                          one row per frame: file, video, scene, t
    embeddings/frames_siglip2.npy       float32 [N, 768] L2-normalised
    embeddings/queries_siglip2.npy      float32 [M, 768] L2-normalised
    embeddings/frames_meta.jsonl        row-aligned with frames.csv
    embeddings/queries_meta.jsonl       row-aligned with query embeddings
    annotations/moments.jsonl           per scene: interval + all 4-language queries
    annotations/moment_queries.jsonl    flattened, one row per (moment, kind, lang)
    annotations/translations.jsonl     par queries: same string in 4 languages
    annotations/frame_labels.csv       frame -> concepts (scene-understanding task)
    annotations/concepts.csv            the closed vocabulary used
    manifest.json                      counts, hashes, generator settings
    README.md                          dataset card (license, tasks, usage)
    kaggle_notebook.py                  training notebook source (also uploaded)

Everything is derived from ``kaggle_data/scenes.py``: the lexicon (CC-BY-4.0) is the
single source of truth for vocabulary, and the renderer only draws lexicon ids.

    python scripts/build_kaggle_dataset.py --videos 300 --out kaggle_out
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kaggle_data.render import W, H, render_frame  # noqa: E402
from kaggle_data.scenes import (  # noqa: E402
    CONCEPTS, EXTRA_PEOPLE, LANGS, LANG_NAMES, PLACES, TEMPLATES, TIMES,
    SceneSpec, iter_scene_specs, load_all, slots_for,
)

BATCH = 8  # encoder batch; matches the 8 GB RAM guardrail used at index time


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_video(path: Path, scenes: list[SceneSpec], fps: int) -> int:
    """Encode one clip. Returns frame count.

    OpenCV builds ship different encoders; mp4v (MPEG-4 Part 2) is the one
    present here, so use it directly rather than probing for H.264.
    """
    tmp = path.with_suffix(".silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp), fourcc, float(fps), (W, H))
    if not writer.isOpened():
        raise RuntimeError("cv2.VideoWriter failed to open (mp4v codec unavailable)")
    n = 0
    for spec in scenes:
        rng = np.random.default_rng(spec.seed)
        for i in range(int(round((spec.end_sec - spec.start_sec) * fps))):
            frame = render_frame(spec, i / float(fps), rng)
            writer.write(frame)
            n += 1
    writer.release()
    tmp.replace(path)
    return n


def dump_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", type=int, default=300, help="number of clips")
    ap.add_argument("--scenes", type=int, default=6, help="scenes per clip")
    ap.add_argument("--scene-seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--embed", action="store_true", default=True)
    ap.add_argument("--out", default="kaggle_out")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    load_all()  # refuses to run unless every concept exists in the lexicon
    out = Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[1/6] generating {args.videos} clips x {args.scenes} scenes "
          f"x {args.scene_seconds}s at {args.fps} fps -> {out}/videos")

    grouped: dict[str, list[SceneSpec]] = {}
    for spec in iter_scene_specs(args.videos, args.scenes, args.scene_seconds, seed=args.seed):
        grouped.setdefault(spec.video_id, []).append(spec)

    n_frames_total = 0
    for vi, (video_id, scenes) in enumerate(grouped.items()):
        vpath = out / "videos" / f"{video_id}.mp4"
        n = write_video(vpath, scenes, args.fps)
        n_frames_total += n
        if (vi + 1) % 25 == 0:
            print(f"      {vi + 1}/{len(grouped)} clips ({n_frames_total} frames) "
                  f"{time.perf_counter() - t0:.0f}s")

    print(f"      done: {len(grouped)} clips, {n_frames_total} frames, "
          f"{time.perf_counter() - t0:.0f}s")

    # ---------------- scenes + query annotations ----------------
    print("[2/6] writing scene / moment annotations")
    scenes_rows = list(grouped.values())

    moment_rows = [
        {
            "moment_id": s.moment_id,
            "video_id": s.video_id,
            "video_path": f"videos/{s.video_id}.mp4",
            "scene_index": s.scene_index,
            "start_sec": s.start_sec,
            "end_sec": s.end_sec,
            "duration_sec": round(s.end_sec - s.start_sec, 3),
            "category": s.subject_category,
            "concepts": s.concept_ids(),
            "subject": s.subject,
            "color": s.color,
            "time": s.time,
            "place": s.place,
            "action": s.action,
            "secondary": s.secondary,
            "second_color": s.second_color,
            "motion": s.motion,
            "slots": {lang: slots_for(s)[lang] for lang in LANGS},
            "templates": {lang: TEMPLATES[lang] for lang in LANGS},
            "queries": s.queries,
        }
        for scenes in scenes_rows
        for s in scenes
    ]
    n_moments = dump_jsonl(out / "annotations" / "moments.jsonl", moment_rows)

    q_rows = [
        {
            "moment_id": r["moment_id"],
            "video_id": r["video_id"],
            "video_path": r["video_path"],
            "start_sec": r["start_sec"],
            "end_sec": r["end_sec"],
            "duration_sec": r["duration_sec"],
            "kind": kind,
            "lang": lang,
            "text": text,
            "subject": r["subject"],
            "color": r["color"],
            "place": r["place"],
            "time": r["time"],
            "action": r["action"],
            "category": r["category"],
        }
        for r in moment_rows
        for kind, by_lang in r["queries"].items()
        for lang, text in by_lang.items()
    ]
    n_queries = dump_jsonl(out / "annotations" / "moment_queries.jsonl", q_rows)

    # ---------------- translation (parallel) triples ----------------
    print("[3/6] writing parallel translation rows")
    trans_rows = [
        {
            "moment_id": r["moment_id"],
            "kind": kind,
            "concepts": r["concepts"],
            "en": by_lang["en"],
            "ar": by_lang["ar"],
            "ckb": by_lang["ckb"],
            "kmr": by_lang["kmr"],
        }
        for r in moment_rows
        for kind, by_lang in r["queries"].items()
    ]
    n_trans = dump_jsonl(out / "annotations" / "translations.jsonl", trans_rows)

    # ---------------- frame labels + CSV ----------------
    print("[4/6] extracting 1 fps frames and labels")
    frame_csv = out / "frames.csv"
    frame_label_csv = out / "annotations" / "frame_labels.csv"
    n_frames = 0
    with open(frame_csv, "w", newline="", encoding="utf-8") as fc, \
         open(frame_label_csv, "w", newline="", encoding="utf-8") as lc:
        fw = csv.writer(fc)
        lw = csv.writer(lc)
        fw.writerow(["file", "video_id", "scene_index", "t_sec", "moment_id"])
        lw.writerow(["file", "moment_id", "video_id", "t_sec", "subject",
                     "color", "place", "time", "action", "category", "motion"])
        for scenes in scenes_rows:
            vid = scenes[0].video_id
            fdir = out / "frames" / vid
            fdir.mkdir(parents=True, exist_ok=True)
            for spec in scenes:
                rng = np.random.default_rng(spec.seed)
                # re-render at the same deterministic frames used in the video
                for i in range(int(round((spec.end_sec - spec.start_sec) * args.fps))):
                    t_local = i / float(args.fps)
                    if abs(t_local - round(t_local)) > 1e-6:
                        continue
                    frame = render_frame(spec, t_local, rng)
                    t_abs = spec.start_sec + t_local
                    name = f"{int(round(t_abs * 1000)):06d}.jpg"
                    rel = f"frames/{vid}/{name}"
                    cv2.imwrite(str(fdir / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    fw.writerow([rel, vid, spec.scene_index, f"{t_abs:.1f}", spec.moment_id])
                    lw.writerow([rel, spec.moment_id, vid, f"{t_abs:.1f}", spec.subject,
                                 spec.color, spec.place, spec.time, spec.action,
                                 spec.subject_category, int(spec.motion)])
                    n_frames += 1
        print(f"      {n_frames} sampled frames written")

    # ---------------- vocabulary ----------------
    concepts_rows = [
        {"concept_id": cid, "category": _cat_of(cid), "renderable": "yes"}
        for cid in sorted(CONCEPTS)
    ] + [
        {"concept_id": cid, "category": "color", "renderable": "yes"}
        for cid in ("red", "blue", "green", "yellow", "orange", "brown")
    ] + [
        {"concept_id": cid, "category": "time", "renderable": "yes"}
        for cid in ("day", "night", "evening", "morning")
    ] + [
        {"concept_id": cid, "category": "place", "renderable": "yes"}
        for cid in PLACES
    ] + [
        {"concept_id": cid, "category": "action", "renderable": "no"}
        for cid in ("walking", "running", "driving")
    ] + [
        {"concept_id": cid, "category": "person", "renderable": "yes"}
        for cid in EXTRA_PEOPLE
    ]
    dump_jsonl(out / "annotations" / "concepts.jsonl", concepts_rows)

    # ---------------- embeddings ----------------
    emb_manifest = {}
    if args.embed:
        print("[5/6] computing SigLIP2 embeddings (CPU)")
        from src.recognition.vision_encoder import SigLIP2Encoder

        enc = SigLIP2Encoder(ROOT / "models" / "siglip2-base-patch16-224", device="cpu")
        embed_dir = out / "embeddings"
        embed_dir.mkdir(parents=True, exist_ok=True)

        # queries
        texts = [r["text"] for r in q_rows]
        q_meta = [{"row": i, "moment_id": r["moment_id"], "kind": r["kind"],
                   "lang": r["lang"], "text": r["text"]} for i, r in enumerate(q_rows)]
        emb = np.zeros((len(texts), 768), dtype=np.float32)
        for s in range(0, len(texts), 512):
            e = chunk = texts[s:s + 512]
            emb[s:s + len(chunk)] = enc.encode_text(chunk, batch_size=BATCH)
            print(f"      queries {s + len(chunk)}/{len(texts)}", end="\r")
        np.save(embed_dir / "queries_siglip2.npy", emb)
        dump_jsonl(embed_dir / "queries_meta.jsonl", q_meta)
        emb_manifest["queries"] = {
            "rows": int(emb.shape[0]), "dim": 768, "dtype": "float32",
            "file": "embeddings/queries_siglip2.npy",
        }

        # frames: read back only the sampled JPEGs, never a whole video
        with open(frame_csv, encoding="utf-8") as fh:
            file_list = [r["file"] for r in csv.DictReader(fh)]
        f_meta = [{"row": i, "file": rel} for i, rel in enumerate(file_list)]
        # batched encode: only one batch of pixels is in RAM at a time
        emb2 = np.zeros((len(f_meta), 768), dtype=np.float32)
        for s in range(0, len(f_meta), BATCH):
            batch = [cv2.imread(str(out / file_list[i])) for i in range(s, min(s + BATCH, len(f_meta)))]
            emb2[s:s + len(batch)] = enc.encode_images(batch, batch_size=BATCH)
            del batch
            if s % 1024 < BATCH:
                print(f"      frames {s}/{len(f_meta)}              ", end="\r")
        np.save(embed_dir / "frames_siglip2.npy", emb2)
        dump_jsonl(embed_dir / "frames_meta.jsonl", f_meta)
        emb_manifest["frames"] = {
            "rows": int(emb2.shape[0]), "dim": 768, "dtype": "float32",
            "file": "embeddings/frames_siglip2.npy",
        }

    # ---------------- manifest + docs ----------------
    print("[6/6] writing manifest and dataset card")
    manifest = {
        "name": "arcella-agent-corpus",
        "version": "1.0.0",
        "created_by": "scripts/build_kaggle_dataset.py",
        "seed": args.seed,
        "settings": {
            "videos": len(grouped),
            "scenes_per_video": args.scenes,
            "scene_seconds": args.scene_seconds,
            "fps": args.fps,
            "resolution": [W, H],
        },
        "counts": {
            "videos": len(grouped),
            "moments": n_moments,
            "query_rows": n_queries,
            "translation_rows": n_trans,
            "frames": n_frames,
        },
        "languages": {lang: LANG_NAMES[lang] for lang in LANGS},
        "licenses": {
            "lexicon": "CC-BY-4.0",
            "rendered_videos": "CC0-1.0",
            "siglip2_embeddings": "Apache-2.0 (derived from google/siglip2-base-patch16-224)",
        },
        "embeddings": emb_manifest,
        "file_hashes": {
            "moments.jsonl": sha256_file(out / "annotations" / "moments.jsonl"),
            "moment_queries.jsonl": sha256_file(out / "annotations" / "moment_queries.jsonl"),
            "translations.jsonl": sha256_file(out / "annotations" / "translations.jsonl"),
            "frames.csv": sha256_file(frame_csv),
            "frame_labels.csv": sha256_file(frame_label_csv),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    write_readme(out, manifest)
    print(f"COMPLETE in {time.perf_counter() - t0:.0f}s -> {out}")
    print(f"  moments={n_moments} queries={n_queries} translations={n_trans} frames={n_frames}")
    return 0


def _cat_of(concept_id: str) -> str:
    from kaggle_data.scenes import _CATEGORY_CACHE
    return _CATEGORY_CACHE.get(concept_id, "?")


def write_readme(out: Path, manifest: dict) -> None:
    c = manifest["counts"]
    (out / "README.md").write_text(f"""# Arcella Agent Training Corpus

Offline corpus for a single agent that does three jobs at once:
**find the moment**, **translate the question**, and **understand Kurdish**.

Everything is derived from the CC-BY-4.0 scene lexicon in
`src/resources/lexicon.json`, so every query token is traceable to a licensed term
and nothing free-form is invented.

## Contents

| path | rows | purpose |
|---|---|---|
| `videos/*.mp4` | {c['videos']} | procedural clips, {manifest['settings']['resolution'][0]}x{manifest['settings']['resolution'][1]}, {manifest['settings']['fps']} fps |
| `frames/<video>/*.jpg` | {c['frames']} | 1 fps sampled frames |
| `frames.csv` | {c['frames']} | frame -> video / scene / time index |
| `embeddings/frames_siglip2.npy` | {c['frames']} | float32 [N,768] frame embeddings |
| `embeddings/queries_siglip2.npy` | {c['query_rows']} | float32 [M,768] query embeddings |
| `annotations/moments.jsonl` | {c['moments']} | ground-truth interval + 4-language queries |
| `annotations/moment_queries.jsonl` | {c['query_rows']} | flattened (moment, kind, lang, text) |
| `annotations/translations.jsonl` | {c['translation_rows']} | parallel EN/AR/CKB/KMR rows |
| `annotations/frame_labels.csv` | {c['frames']} | frame-level scene concepts |
| `annotations/concepts.jsonl` | — | the closed vocabulary |
| `manifest.json` | — | counts, hashes, generator settings |

Languages: **en** English, **ar** Arabic, **ckb** Kurdish Sorani (Arabic script),
**kmr** Kurdish Badini/Kurmanji (Latin script).

## Tasks you can train from this

1. **Moment retrieval** — input a query + frame timeline, output `(start_sec, end_sec)`.
   Use `embeddings/frames_siglip2.npy` + `embeddings/queries_siglip2.npy`: no video
   decoding needed on Kaggle, and the whole corpus is ~100 MB.
2. **Translation** — `translations.jsonl` gives aligned EN/AR/CKB/KMR strings; train
   a seq2seq or contrastive projection between any pair of the four.
3. **Kurdish scene understanding** — `translations.jsonl` restricted to
   `ckb`/`kmr`, plus `frame_labels.csv`, links Kurdish words to visual concepts.

## Licenses

* Scene lexicon: **CC-BY-4.0**
* Procedural videos and frames: **CC0-1.0** (rendered by our own OpenCV code)
* Embeddings: derivative of **Apache-2.0** SigLIP2

No face detection, no recognition, no identity attributes anywhere in this corpus.
Retrain/redistribute freely (CC0 videos, CC-BY lexicon — keep attribution).
""", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
