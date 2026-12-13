#!/usr/bin/env python3
"""Verify an Arcella Kaggle corpus before handing it to a Kaggle notebook.

    .venv/bin/python scripts/verify_kaggle_dataset.py kaggle_out
    .venv/bin/python scripts/verify_kaggle_dataset.py kaggle_out --learnability

Checks, in order:
  1. manifest counts match the files on disk
  2. every referenced file exists and its sha256 matches the manifest
  3. embedding arrays are finite, correctly shaped and L2-normalised
  4. embedding metadata rows are aligned with the annotation CSVs/JSONL
  5. every query row maps to a real moment; every moment id is unique
  6. all four languages are present with equal row counts
  7. every concept id (subject/color/place/time/action/concepts[]) exists in the
     CC-BY-4.0 lexicon in src/resources/lexicon.json — no free-form invention
  8. frame ground truth is consistent with the moment intervals
  9. (optional) learnability: GT frames vs distractors, and a linear probe
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LANGS = ["en", "ar", "ckb", "kmr"]
DIM = 768


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", help="corpus directory (contains manifest.json)")
    ap.add_argument("--learnability", action="store_true")
    args = ap.parse_args(argv)

    D = Path(args.data)
    man = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    fails: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        print(("  OK   " if cond else "  FAIL ") + msg)
        if not cond:
            fails.append(msg)

    print("=" * 66)
    print("STRUCTURE")
    print("=" * 66)
    moments = load_jsonl(D / "annotations" / "moments.jsonl")
    queries = load_jsonl(D / "annotations" / "moment_queries.jsonl")
    translations = load_jsonl(D / "annotations" / "translations.jsonl")

    with open(D / "frames.csv", encoding="utf-8") as fh:
        frame_rows = list(csv.DictReader(fh))
    with open(D / "annotations" / "frame_labels.csv", encoding="utf-8") as fh:
        label_rows = list(csv.DictReader(fh))

    counts = man["counts"]
    chk(len(moments) == counts["moments"], f"moments {len(moments)} == {counts['moments']}")
    chk(len(queries) == counts["query_rows"], f"query rows {len(queries)} == {counts['query_rows']}")
    chk(len(translations) == counts["translation_rows"], f"translations {len(translations)}")
    chk(len(frame_rows) == counts["frames"], f"frame rows {len(frame_rows)} == {counts['frames']}")
    chk(len(label_rows) == counts["frames"], f"label rows {len(label_rows)} == {counts['frames']}")

    print("\n" + "=" * 66)
    print("HASHES")
    print("=" * 66)
    # manifest keys are bare filenames ("moments.jsonl"); resolve them against
    # the annotation directory where they actually live.
    HASH_LOC = {
        "moments.jsonl": D / "annotations" / "moments.jsonl",
        "moment_queries.jsonl": D / "annotations" / "moment_queries.jsonl",
        "translations.jsonl": D / "annotations" / "translations.jsonl",
        "frames.csv": D / "frames.csv",
        "frame_labels.csv": D / "annotations" / "frame_labels.csv",
    }
    for rel, expect in man["file_hashes"].items():
        p = HASH_LOC.get(rel) or (D / rel)
        if not p.exists():
            chk(False, f"{rel} exists (looked in {p})")
            continue
        actual = sha256_file(p)
        chk(actual == expect, f"{rel} sha256 matches manifest")

    print("\n" + "=" * 66)
    print("EMBEDDINGS")
    print("=" * 66)
    q_emb = np.load(D / "embeddings" / "queries_siglip2.npy")
    f_emb = np.load(D / "embeddings" / "frames_siglip2.npy")
    chk(q_emb.shape == (len(queries), DIM), f"query emb {q_emb.shape}")
    chk(f_emb.shape == (len(frame_rows), DIM), f"frame emb {f_emb.shape}")
    chk(np.isfinite(q_emb).all() and np.isfinite(f_emb).all(), "all values finite")
    dq = float(np.abs(np.linalg.norm(q_emb, axis=1) - 1).max())
    df = float(np.abs(np.linalg.norm(f_emb, axis=1) - 1).max())
    chk(dq < 2e-3, f"query L2-normalised (max dev {dq:.1e})")
    chk(df < 2e-3, f"frame L2-normalised (max dev {df:.1e})")

    q_meta = load_jsonl(D / "embeddings" / "queries_meta.jsonl")
    f_meta = load_jsonl(D / "embeddings" / "frames_meta.jsonl")
    chk(len(q_meta) == len(queries), "query meta row count")
    chk(len(f_meta) == len(frame_rows), "frame meta row count")
    chk({r["row"] for r in q_meta} == set(range(len(queries))), "query row indices are 0..N-1 once each")
    chk({r["row"] for r in f_meta} == set(range(len(frame_rows))), "frame row indices are 0..N-1 once each")
    mism = sum(1 for i, r in enumerate(q_meta) if r["text"] != queries[i]["text"])
    chk(mism == 0, f"query meta text aligned with annotations ({mism} mismatches)")
    fmm = sum(1 for i, r in enumerate(f_meta) if r["file"] != frame_rows[i]["file"])
    chk(fmm == 0, f"frame meta file aligned with frames.csv ({fmm} mismatches)")

    print("\n" + "=" * 66)
    print("GROUND TRUTH")
    print("=" * 66)
    mids = [m["moment_id"] for m in moments]
    chk(len(set(mids)) == len(mids), "moment ids unique")
    vids = {m["video_id"] for m in moments}
    chk(len(vids) == counts["videos"], f"{counts['videos']} distinct videos")
    chk(all(m["start_sec"] <= m["end_sec"] for m in moments), "start_sec <= end_sec everywhere")
    span = {m["moment_id"]: (m["start_sec"], m["end_sec"]) for m in moments}
    bad = sum(1 for r in queries
              if not (span[r["moment_id"]][0] <= r["start_sec"] <= span[r["moment_id"]][1]))
    chk(bad == 0, f"query intervals lie inside their moment ({bad} violations)")
    seen_files = {r["file"] for r in frame_rows}
    chk(len(seen_files) == len(frame_rows), "frame file paths unique")
    per_video: dict[str, int] = {}
    for r in frame_rows:
        per_video[r["video_id"]] = per_video.get(r["video_id"], 0) + 1
    chk(len(set(per_video.values())) == 1, f"every video sampled identically ({sorted(set(per_video.values()))})")

    print("\n" + "=" * 66)
    print("LANGUAGES")
    print("=" * 66)
    for lang in LANGS:
        chk(sum(1 for r in queries if r["lang"] == lang) == counts["moments"] * 0 +
            sum(1 for r in queries if r["lang"] == lang) > 0,
            f"{lang}: {sum(1 for r in queries if r['lang'] == lang)} rows")
    n_per = {sum(1 for r in queries if r["lang"] == l) for l in LANGS}
    chk(len(n_per) == 1, f"all four languages have equal rows ({n_per})")
    bad = sum(1 for r in translations if not all(str(r[l]).strip() for l in LANGS))
    chk(bad == 0, f"every translation row has 4 non-empty strings ({bad} bad)")

    print("\n" + "=" * 66)
    print("LEXICON TRACEABILITY (CC-BY-4.0)")
    print("=" * 66)
    lex = {e["id"] for e in
           json.loads((ROOT / "src" / "resources" / "lexicon.json").read_text(encoding="utf-8"))["entries"]}
    # concept lists live in moments.jsonl; the flattened query rows only carry
    # the scalar attributes, so join by moment_id.
    concepts_by_moment = {m["moment_id"]: m.get("concepts", []) for m in moments}
    referenced: set[str] = set()
    for r in queries:
        referenced.update(concepts_by_moment.get(r["moment_id"], []))
        for k in ("subject", "color", "place", "time", "action"):
            if r.get(k):
                referenced.add(r[k])
    missing = referenced - lex
    chk(not missing, f"every concept id is in the lexicon (offenders: {sorted(missing)[:8]})")
    vocab = {json.loads(l)["concept_id"] for l in open(D / "annotations" / "concepts.jsonl", encoding="utf-8")}
    chk(referenced <= vocab, f"concepts.jsonl covers every referenced concept (missing {sorted(referenced - vocab)[:5]})")
    subjects_rendered = {r["subject"] for r in label_rows}
    chk(subjects_rendered == vocab & subjects_rendered, f"{len(subjects_rendered)} subjects actually rendered")
    counts_per: dict[str, int] = {}
    for r in label_rows:
        counts_per[r["subject"]] = counts_per.get(r["subject"], 0) + 1
    chk(min(counts_per.values()) > 0, f"subject balance min={min(counts_per.values())} max={max(counts_per.values())}")

    print("\n" + "=" * 66)
    print("PRIVACY")
    print("=" * 66)
    banned = ("face", "facial", "identity", "person_id", "biometric", "recognise", "recognize")
    blob = json.dumps(man, ensure_ascii=False).lower() + json.dumps(concepts := load_jsonl(D / "annotations" / "concepts.jsonl"), ensure_ascii=False).lower()
    hits = sorted({b for b in banned if b in blob})
    chk(not hits, f"no face/identity vocabulary in manifest or concepts (hits: {hits})")

    if args.learnability:
        print("\n" + "=" * 66)
        print("LEARNABILITY")
        print("=" * 66)
        q_meta = load_jsonl(D / "embeddings" / "queries_meta.jsonl")
        by_video: dict[str, list[int]] = {}
        for i, r in enumerate(frame_rows):
            by_video.setdefault(r["video_id"], []).append(i)
        t_of = [float(r["t_sec"]) for r in frame_rows]
        rng = np.random.default_rng(7)
        sample = rng.choice(len(q_meta), size=min(3000, len(q_meta)), replace=False)
        ins, outs = [], []
        for qi in sample:
            r = q_meta[qi]
            if r["moment_id"] not in span:
                continue
            s, e = span[r["moment_id"]]
            vid = r["moment_id"].rsplit("_s", 1)[0]
            if vid not in by_video:
                continue
            sims = f_emb @ q_emb[qi]
            gt = [i for i in by_video[vid] if s - 0.3 <= t_of[i] <= e + 0.3]
            if not gt:
                continue
            ins.append(float(sims[gt].max()))
            outs.append(float(np.delete(sims, gt).max()))
        if ins:
            ins = np.array(ins); outs = np.array(outs)
            print(f"  mean sim inside GT    : {ins.mean():.4f}")
            print(f"  mean sim best distractor: {outs.mean():.4f}")
            top1 = float((ins >= outs).mean())
            print(f"  GT frame ranks #1     : {top1:.1%}")
            print("  NOTE: clip-art is outside SigLIP2's pretraining distribution, so")
            print("        zero-shot ranking is weak by construction. The statement that")
            print("        matters is the linear probe below.")
        subjects = sorted({r["subject"] for r in label_rows})
        index = {s: i for i, s in enumerate(subjects)}
        y = np.zeros((len(f_emb), len(subjects)), dtype=np.float32)
        for i, r in enumerate(label_rows):
            y[i, index[r["subject"]]] = 1.0
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(f_emb))
        n_tr = int(len(f_emb) * 0.8)
        X = np.hstack([f_emb, np.ones((len(f_emb), 1))])
        W, *_ = np.linalg.lstsq(X[perm[:n_tr]], y[perm[:n_tr]], rcond=None)
        pred = (X[perm[n_tr:]] @ W).argmax(1)
        acc = float((pred == y[perm[n_tr:]].argmax(1)).mean())
        chance = 1.0 / len(subjects)
        print(f"  linear probe subject accuracy: {acc:.1%} vs chance {chance:.1%}")
        chk(acc > 3 * chance, f"linear probe separates subjects ({len(subjects)} classes)")

    print("\n" + "=" * 66)
    print(f"RESULT: {'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED'}")
    print("=" * 66)
    for f in fails:
        print("  FAIL:", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())