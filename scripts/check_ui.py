#!/usr/bin/env python3
"""Read-only HTTP smoke test against an existing Arcella library."""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8765"


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"}


def get_json(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def inspect_media(path: str, method: str) -> tuple[int, int, str]:
    req = urllib.request.Request(BASE + path, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["content-length"]) if method == "HEAD" else len(r.read())
        return r.status, size, r.headers.get("content-type", "")


def main() -> int:
    fails = 0
    print("=" * 66)
    print("STATUS")
    print("=" * 66)
    st = get_json("/api/index/status")
    print(json.dumps(st, indent=2))
    if not st.get("ready"):
        print("FAIL: index not ready")
        return 1

    print("\n" + "=" * 66)
    print("SEARCH — English / Kurdish (Sorani+Badini) / Arabic")
    print("=" * 66)
    queries = [
        ("a red circle", "en"),
        ("a person running", "en"),
        ("a car driving on a road", "en"),
        ("ئۆتۆمبێلێکی سوور لە شەقام", "ckb"),
        ("otomobîleke sor li ser rê", "kmr"),
        ("ئۆتۆمبێلەکا سۆر", "kmr-x-badini"),
        ("سيارة حمراء على الطريق", "ar"),
        ("أربع سيارات في الشارع", "ar"),
    ]
    for q, lang in queries:
        start = time.perf_counter()
        d = post_json("/api/search", {"q": q, "k": 5, "lang": lang})
        http_ms = (time.perf_counter() - start) * 1000
        if "error" in d:
            print(f"  FAIL  {q!r}: {d['error']}")
            fails += 1
            continue
        t = d.get("timings_ms", {})
        det_lang = d.get("plan", {}).get("lang")
        budget = "OK " if d.get("within_budget") else "OVER"
        print(f"  {budget} {q!r:40s} lang={det_lang:<4s} {t.get('total', 0):6.1f} ms engine; "
              f"{http_ms:.1f} ms HTTP; {len(d['results'])} hits")
        for r in d["results"][:2]:
            print(f"          {r['start_sec']:7.2f} -> {r['end_sec']:7.2f}  "
                  f"score={r['score']:.3f}  vid={r['video_id']}  {r['video_name']}")
        if not d["results"]:
            print("          FAIL: no results")
            fails += 1
        if not d.get("within_budget"):
            print("          FAIL: over latency budget")
            fails += 1
        if http_ms >= (d.get("budget_ms") or 1000):
            print("          FAIL: HTTP request over latency budget")
            fails += 1

    print("\n" + "=" * 66)
    print("MEDIA — thumbnail + range streaming")
    print("=" * 66)
    vids = get_json("/api/videos").get("videos", [])
    if not vids:
        print("  FAIL: no videos listed")
        fails += 1
    else:
        vid = vids[0]["id"]
        code, size, ctype = inspect_media(f"/api/thumb/{vid}?t=2", "GET")
        print(f"  thumb  HTTP {code}  {size} bytes  {ctype}")
        if code != 200 or size < 100:
            print("  FAIL: thumbnail")
            fails += 1

        code, size, ctype = inspect_media(f"/media/{vid}", "HEAD")
        print(f"  media  HTTP {code}  {size} bytes  {ctype}")
        if code != 200 or size < 100:
            print("  FAIL: media")
            fails += 1

        req = urllib.request.Request(BASE + f"/media/{vid}", headers={"Range": "bytes=0-1023"})
        with urllib.request.urlopen(req, timeout=30) as r:
            chunk = r.read()
            print(f"  range  HTTP {r.status}  {len(chunk)} bytes  "
                  f"{r.headers.get('content-range')}")
            if r.status != 206 or len(chunk) != 1024:
                print("  FAIL: range request")
                fails += 1

    print("\n" + "=" * 66)
    print("UI")
    print("=" * 66)
    req = urllib.request.Request(BASE + "/")
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8")
    print(f"  HTTP {r.status}  {len(html)} bytes")
    for needle in ("Arcella", "/ui/workspace.js", "Sorani", "Badini", "Kurmanji", "Arabic"):
        ok = needle in html
        print(f"  {'OK  ' if ok else 'FAIL'} contains {needle!r}")
        if not ok:
            fails += 1
    for asset in ("/ui/workspace.css", "/ui/locale.js", "/ui/workspace.js"):
        status, size, _ = inspect_media(asset, "GET")
        if status != 200 or size < 100:
            print(f"  FAIL {asset}: HTTP {status}, {size} bytes")
            fails += 1

    print("\n" + "=" * 66)
    print(f"RESULT: {'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    print("=" * 66)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
