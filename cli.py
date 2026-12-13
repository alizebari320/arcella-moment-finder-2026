#!/usr/bin/env python3
"""Arcella Moment Finder CLI.

    python cli.py index  --videos data/videos [--rebuild] [--no-audio]
    python cli.py search "پیاوێک بەسەر پاسکیل" --top-k 5
    python cli.py benchmark --queries queries.txt --ground-truth gt.json --runs 5
    python cli.py export-onnx --verify
    python cli.py info
    python cli.py serve

All commands except ``export-onnx`` (a build-time helper) work fully offline.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.language.lexicon import BADINI, LANGS  # noqa: E402
from src.util import peak_rss_mb, setup_logging  # noqa: E402


# ---------------------------------------------------------------------------
def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    if h:
        return f"{h:d}:{m:02d}:{s:06.3f}"
    return f"{m:02d}:{s:06.3f}"


def _print_results(payload: dict, show_plan: bool = True) -> None:
    plan = payload.get("plan", {})
    print(f"\nQuery: {payload.get('query')}")
    if payload.get("answer"):
        print(payload["answer"]["text"])
    if show_plan and plan:
        print(
            f"Language: {plan.get('lang_name')} (conf {plan.get('lang_confidence')})"
            f"  ->  canonical EN: {plan.get('canonical_en') or '-'}"
        )
        if plan.get("matches"):
            print(f"Bridged terms: {', '.join(plan['matches'])}")
        if plan.get("concept_ids"):
            print(f"Concepts: {', '.join(plan['concept_ids'])}")
    t = payload.get("timings_ms", {})
    flag = "OK" if payload.get("within_budget") else "OVER BUDGET"
    print(
        f"Latency: {t.get('total', 0):.0f} ms  [{flag} <= {payload.get('budget_ms', 0):.0f} ms]"
        f"   (visual {t.get('visual_encode', 0):.0f} / text {t.get('text_encode', 0):.0f}"
        f" / retrieve+fuse {t.get('retrieval_fusion', 0):.0f})"
    )
    results = payload.get("results", [])
    if not results:
        print("\nNo moments found. Is the index empty?")
        return
    print()
    for i, r in enumerate(results, 1):
        scores = r.get("scores", {})
        print(
            f"{i}. {r['video_name']}  {_fmt_time(r['start_sec'])} -> {_fmt_time(r['end_sec'])}"
            f"  ({r['duration_sec']:.1f}s)  score {r['score']:.3f}"
        )
        print(
            f"   visual {scores.get('visual', 0):.2f}  speech {scores.get('speech', 0):.2f}"
            f"  tags {scores.get('tags', 0):.2f}  motion {scores.get('motion', 0):.2f}"
        )
        if r.get("concept_tags"):
            print(f"   concepts: {', '.join(r['concept_tags'])}")
        if r.get("speech_text"):
            print(f"   speech: \"{r['speech_text'][:160]}\"")
        print(f"   file: {r['path']}")
    print()


# ---------------------------------------------------------------------------
def cmd_index(args: argparse.Namespace) -> int:
    from src.media.ingest import discover_videos
    from src.storage.indexer import build_index

    cfg = Config.load(args.config)
    out_dir = Path(args.out).expanduser() if args.out else cfg.index_dir
    videos = discover_videos(args.videos)
    if not videos:
        print("no video files found", file=sys.stderr)
        return 2
    print(f"indexing {len(videos)} video(s) into {out_dir}")
    if args.no_audio:
        print("speech transcription disabled (--no-audio); timed captions remain enabled")
    replacing = args.rebuild and out_dir.exists()
    if (out_dir / "index.sqlite").exists() and not replacing:
        print("Use a new output directory, or pass --rebuild to replace this index.", file=sys.stderr)
        return 2
    staging = tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) if replacing else nullcontext()
    with staging as temporary:
        target = Path(temporary) / "index" if temporary else out_dir
        result = build_index(
            videos,
            cfg,
            out_dir=target,
            force=bool(args.force),
            with_audio=False if args.no_audio else None,
            max_seconds=args.max_seconds,
            limit=args.limit,
        )
        if not result["videos"] or (replacing and result["skipped"]):
            print("Indexing did not complete successfully.", file=sys.stderr)
            return 1
        if replacing:
            previous = Path(temporary) / "previous"
            out_dir.rename(previous)
            try:
                target.rename(out_dir)
            except OSError:
                previous.rename(out_dir)
                raise
            result["index_dir"] = str(out_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=2, default=str))
    print(f"peak RSS: {peak_rss_mb():.0f} MiB (guard {cfg.get('ingest.max_ram_gb')} GB)")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from src.search.engine import MomentEngine

    cfg = Config.load(args.config)
    with MomentEngine(index_dir=args.index, cfg=cfg, warmup=True) as engine:
        payload = engine.search(args.query, top_k=args.top_k, lang=args.lang)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        _print_results(payload)
    return 0 if payload.get("within_budget", True) else 3


def cmd_benchmark(args: argparse.Namespace) -> int:
    from src.search.engine import MomentEngine

    cfg = Config.load(args.config)
    queries: list[str] = list(args.query or [])
    if args.queries:
        text = Path(args.queries).read_text(encoding="utf-8")
        queries.extend([line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")])
    ground_truth: list[dict] = []
    if args.ground_truth:
        gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
        ground_truth = gt if isinstance(gt, list) else gt.get("items", [])
    requests = dict.fromkeys((q, None) for q in queries)
    requests.update(dict.fromkeys((item["query"], item.get("lang")) for item in ground_truth))
    if not requests or args.top_k < 1:
        print("provide benchmark queries or ground truth, and a positive --top-k", file=sys.stderr)
        return 2

    base = args.url.rstrip("/") if args.url else None
    if base:
        url = urlsplit(base)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
                or url.username or url.password or url.path or url.query or url.fragment
                or args.baseline or args.index):
            print("--url requires a loopback HTTP origin and cannot be combined with --baseline or --index",
                  file=sys.stderr)
            return 2
    client = build_opener(ProxyHandler({})) if base else None
    session = nullcontext() if base else MomentEngine(index_dir=args.index, cfg=cfg, warmup=True)
    latencies: list[float] = []
    by_query: dict = {}
    with session as engine:
        if args.baseline:
            engine.finder.action_rerank = False
        for q, lang in requests:
            for _ in range(max(1, args.runs)):
                count = max(5, args.top_k)
                if client:
                    request = Request(base + "/api/search", data=json.dumps({"q": q, "k": count, "lang": lang}).encode(),
                                      headers={"Content-Type": "application/json"})
                    started = time.perf_counter()
                    with client.open(request, timeout=10) as response:
                        payload = json.load(response)
                    latencies.append((time.perf_counter() - started) * 1000)
                else:
                    payload = engine.search(q, top_k=count, lang=lang)
                    latencies.append(payload["timings_ms"]["total"])
            by_query[q, lang] = payload
    peak = peak_rss_mb()
    if client:
        with client.open(base + "/api/health", timeout=10) as response:
            peak = json.load(response).get("peak_rss_mib")

    def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
        inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        union = max(a[1], b[1]) - min(a[0], b[0])
        return inter / union if union > 0 else 0.0

    eval_rows = []
    if ground_truth:
        for item in ground_truth:
            payload = by_query[item["query"], item.get("lang")]
            gt_span = (float(item["start_sec"]), float(item["end_sec"]))
            best = 0.0
            best_rank = None
            first_hit = None
            for rank, res in enumerate(payload.get("results", [])[:5], 1):
                if item.get("video_id") is not None and res["video_id"] != item["video_id"]:
                    continue
                if item.get("video_name") and res["video_name"] != item["video_name"]:
                    continue
                iou = _iou((res["start_sec"], res["end_sec"]), gt_span)
                if first_hit is None and iou >= args.iou_threshold:
                    first_hit = rank
                if iou > best:
                    best, best_rank = iou, rank
            eval_rows.append(
                {
                    "query": item["query"],
                    "lang": payload["plan"]["lang"],
                    "pair_id": item.get("pair_id"),
                    "best_iou": round(best, 4),
                    "hit@5": first_hit is not None,
                    "rank": first_hit,
                    "best_iou_rank": best_rank,
                }
            )

    def quality(items: list[dict]) -> dict:
        return {
            "queries": len(items),
            "recall_at_5": round(statistics.mean(r["hit@5"] for r in items), 4),
            "mean_best_iou": round(statistics.mean(r["best_iou"] for r in items), 4),
        }

    by_language = {}
    paired = {}
    for row in eval_rows:
        by_language.setdefault(row["lang"], []).append(row)
        if row["pair_id"] is not None:
            paired.setdefault(row["pair_id"], {}).setdefault(row["lang"], []).append(row)
    gaps = {}
    for lang in ("ckb", "kmr", BADINI):
        comparisons = [(group["en"], group[lang]) for group in paired.values() if "en" in group and lang in group]
        if comparisons:
            gaps[lang] = {
                "pairs": len(comparisons),
                "recall_at_5_difference": round(statistics.mean(
                    statistics.mean(r["hit@5"] for r in ku) - statistics.mean(r["hit@5"] for r in en)
                    for en, ku in comparisons), 4),
                "mean_tiou_difference": round(statistics.mean(
                    statistics.mean(r["best_iou"] for r in ku) - statistics.mean(r["best_iou"] for r in en)
                    for en, ku in comparisons), 4),
            }

    lat_sorted = sorted(latencies)
    report = {
        "queries": len(requests),
        "runs": args.runs,
        "action_reranking": None if base else not args.baseline and bool(cfg.get("search.action_rerank", True)),
        "latency_scope": "loopback HTTP" if base else "warmed CPU engine",
        "latency_ms": {
            "first": round(latencies[0], 1),
            "p50": round(statistics.median(lat_sorted), 1),
            "p95": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 1),
            "max": round(max(lat_sorted), 1),
            "min": round(min(lat_sorted), 1),
            "budget": cfg.get("search.latency_budget_ms"),
            "within_budget": all(x <= float(cfg.get("search.latency_budget_ms")) for x in latencies),
        },
        "peak_rss_mb": round(peak, 1) if peak is not None else None,
        "recall_at_5": round(sum(1 for r in eval_rows if r["hit@5"]) / len(eval_rows), 4) if eval_rows else None,
        "mean_best_iou": round(statistics.mean(r["best_iou"] for r in eval_rows), 4) if eval_rows else None,
        "by_language": {lang: quality(items) for lang, items in by_language.items()},
        "paired_kurdish_minus_english": gaps,
        "eval": eval_rows,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    ok = report["latency_ms"]["within_budget"]
    if eval_rows:
        ok = ok and (report["recall_at_5"] or 0) >= args.min_recall
    return 0 if ok else 1


def cmd_export_onnx(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import download_models

    argv = ["--models-dir", args.models_dir]
    if args.only == "siglip2":
        argv += ["--skip-bge", "--skip-whisper"]
    elif args.only == "bge-m3":
        argv += ["--skip-siglip", "--skip-whisper"]
    elif args.only == "whisper":
        argv += ["--skip-siglip", "--skip-bge"]
    rc = download_models.main(argv)
    if rc != 0:
        return rc
    if args.verify:
        return _verify_models(Path(args.models_dir), args.only)
    return 0


def _verify_models(models_dir: Path, selected: str) -> int:
    import numpy as np

    from src.recognition.text_encoder import BgeM3Encoder
    from src.recognition.vision_encoder import SigLIP2Encoder

    if selected in ("all", "siglip2"):
        vision = SigLIP2Encoder(models_dir / "siglip2-base-patch16-224")
        t = vision.encode_text(["a red car on a road", "a person walking"])
        v = vision.encode_images([np.zeros((224, 224, 3), dtype=np.uint8)])
        print(f"  SigLIP2: text {t.shape}, image {v.shape}, dim {vision.dim}")
    if selected in ("all", "bge-m3"):
        text = BgeM3Encoder(models_dir / "bge-m3")
        e = text.encode_query("کچێک لە بازاڕ")
        print(f"  bge-m3 : {e.shape}, dim {text.dim}, |v|={float(np.linalg.norm(e)):.4f}")
    if selected in ("all", "whisper"):
        from src.recognition.audio_indexer import WhisperTranscriber

        whisper = WhisperTranscriber(models_dir=models_dir, device="cpu")
        _, info = whisper.model.transcribe(np.zeros(16000, dtype=np.float32), language="en")
        print(f"  Whisper: {info.duration:.1f}s probe on CPU")
    print("models verified")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from src.search.engine import MomentEngine

    cfg = Config.load(args.config)
    with MomentEngine(index_dir=args.index, cfg=cfg, warmup=False) as engine:
        info = engine.info()
    print(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    cfg = Config.load(args.config)
    if args.config:
        os.environ["ARCELLA_CONFIG"] = args.config
    if args.index:
        os.environ["ARCELLA_INDEX"] = args.index
    host = args.host or cfg.get("app.host", "127.0.0.1")
    port = int(args.port or cfg.get("app.port", 8765))
    print(f"serving Arcella Moment Finder on http://{host}:{port}")
    uvicorn.run("app:app", host=host, port=port, reload=False, factory=False)
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="arcella", description="Arcella Moment Finder")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="index a video library")
    p.add_argument("--videos", nargs="+", required=True, help="files or directories")
    p.add_argument("--out", default=None, help="index directory (default: config)")
    p.add_argument("--no-audio", action="store_true", help="skip audio transcription")
    p.add_argument("--max-seconds", type=float, default=None, help="cap per video (debug)")
    p.add_argument("--limit", type=int, default=None, help="only first N videos")
    p.add_argument("--rebuild", action="store_true", help="replace the index after the new build succeeds")
    p.add_argument("--force", action="store_true", help="allow re-index (requires empty index)")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="find moments for a query")
    p.add_argument("query")
    p.add_argument("--index", default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--lang", default=None, choices=LANGS)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("benchmark", help="latency + R@5 / tIoU benchmark")
    p.add_argument("--query", action="append", default=None)
    p.add_argument("--queries", default=None, help="text file, one query per line")
    p.add_argument("--ground-truth", default=None,
                   help="JSON list of {query,video_name,start_sec,end_sec,lang?,pair_id?}")
    p.add_argument("--index", default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--url", help="measure HTTP search against a running loopback server")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--min-recall", type=float, default=0.0)
    p.add_argument("--baseline", action="store_true", help="disable action reranking for an A/B comparison")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("export-onnx", help="download/verify the licensed ONNX weights")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--only", default="all", choices=["all", "siglip2", "bge-m3", "whisper"])
    p.add_argument("--verify", action="store_true")
    p.set_defaults(func=cmd_export_onnx)

    p = sub.add_parser("info", help="show index + engine info")
    p.add_argument("--index", default=None)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("serve", help="run the local web UI")
    p.add_argument("--index", default=None)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(func=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
