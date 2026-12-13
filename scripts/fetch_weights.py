#!/usr/bin/env python3
"""Parallel, resumable weight fetcher (build-time only).

Hugging Face throttles unauthenticated single-connection downloads to a few hundred
KB/s. This helper splits a file into byte ranges and fetches them concurrently, which
is 3-10x faster on a normal home connection. It is a convenience: if it fails, plain
``huggingface-cli download`` works just as well, just slower.

Usage:
    python scripts/fetch_weights.py --url URL --out PATH [--parts 12]
    python scripts/fetch_weights.py --plan          # provision the pinned Arcella artifacts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

def head_size(url: str, timeout: int = 30) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        length = resp.headers.get("Content-Length") or resp.headers.get("X-Linked-Size")
        return int(length or 0)


def fetch_range(url: str, start: int, end: int, out: Path, retries: int = 5) -> int:
    """Fetch [start, end] inclusive into ``out``."""
    expected = end - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"short read: {len(data)} != {expected}")
            out.write_bytes(data)
            return len(data)
        except Exception as exc:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"    retry {attempt + 1}/{retries} for {start}-{end}: {exc}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed range {start}-{end} for {url}")


def download(url: str, out: Path, parts: int = 12) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    size = head_size(url)
    if size <= 0:
        raise RuntimeError(f"cannot determine size for {url}")
    if out.exists() and out.stat().st_size == size:
        print(f"  [skip] {out} ({size/1e6:.1f} MB)")
        return out

    print(f"  downloading {size/1e6:.1f} MB in {parts} parts -> {out}", flush=True)
    tmp_dir = out.parent / f".{out.name}.parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    step = (size + parts - 1) // parts
    ranges = [(i, s, min(size - 1, s + step - 1)) for i, s in enumerate(range(0, size, step))]
    part_paths = [tmp_dir / f"part{i:03d}" for i, _, _ in ranges]

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=parts) as pool:
        futures = {
            pool.submit(fetch_range, url, s, e, p): (s, e)
            for (_, s, e), p in zip(ranges, part_paths)
        }
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            done += fut.result()
            elapsed = max(1e-6, time.time() - t0)
            print(f"    {done/1e6:.1f}/{size/1e6:.1f} MB  ({done/elapsed/1e3:.0f} KB/s)", flush=True)

    tmp_out = out.with_suffix(out.suffix + ".tmp")
    with open(tmp_out, "wb") as fh:
        for p in part_paths:
            fh.write(p.read_bytes())
    if tmp_out.stat().st_size != size:
        raise RuntimeError(f"size mismatch: {tmp_out.stat().st_size} != {size}")
    tmp_out.replace(out)
    for p in part_paths:
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()
    print(f"  done in {time.time()-t0:.1f}s: {out}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url")
    ap.add_argument("--out")
    ap.add_argument("--parts", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args(argv)

    if args.plan:
        from download_models import main as provision

        root = Path(__file__).resolve().parent.parent
        return provision(["--models-dir", str(root / "models")])

    if not args.url or not args.out:
        ap.error("--url and --out are required unless --plan is used")
    download(args.url, Path(args.out), parts=args.parts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
