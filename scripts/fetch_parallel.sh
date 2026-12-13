#!/usr/bin/env bash
# Resumable parallel range downloader (build-time helper).
#
#   scripts/fetch_parallel.sh URL OUT [PARTS]
#
# Each part is fetched once, then skipped on re-run if its size already matches,
# so an interrupted 600 MB download resumes instead of restarting.
set -euo pipefail

url="${1:?usage: fetch_parallel.sh URL OUT [PARTS]}"
out="${2:?usage: fetch_parallel.sh URL OUT [PARTS]}"
parts="${3:-16}"

mkdir -p "$(dirname "$out")"
size=$(curl -sIL "$url" | awk 'BEGIN{IGNORECASE=1} /^content-length:/{v=$2} END{gsub("\r","",v); print v}')
if [ -z "${size:-}" ] || [ "$size" -le 0 ]; then
  echo "cannot determine size for $url" >&2
  exit 1
fi

part_dir="${out}.parts"
mkdir -p "$part_dir"
step=$(( (size + parts - 1) / parts ))

pids=()
for i in $(seq 0 $((parts - 1))); do
  start=$(( i * step ))
  end=$(( start + step - 1 ))
  [ "$end" -ge "$size" ] && end=$((size - 1))
  want=$(( end - start + 1 ))
  part="$(printf '%s/part%03d' "$part_dir" "$i")"
  if [ -f "$part" ] && [ "$(stat -c%s "$part")" -eq "$want" ]; then
    continue
  fi
  (
    for attempt in 1 2 3 4 5 6; do
      curl -fsSL --max-time 3600 --speed-time 120 --speed-limit 512 --retry 3 --retry-all-errors \
        -r "${start}-${end}" -o "$part" "$url" && break
      echo "retry $attempt part $i" >&2
      sleep $(( attempt * 2 ))
    done
    got=$(stat -c%s "$part" 2>/dev/null || echo 0)
    [ "$got" -eq "$want" ] || { echo "part $i short: $got != $want" >&2; exit 1; }
  ) &
  pids+=("$!")
done

fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
[ "$fail" -eq 0 ] || { echo "one or more parts failed; re-run to resume" >&2; exit 1; }

tmp="${out}.tmp"
: > "$tmp"
for i in $(seq 0 $((parts - 1))); do
  cat "$(printf '%s/part%03d' "$part_dir" "$i")" >> "$tmp"
done
actual=$(stat -c%s "$tmp")
if [ "$actual" -ne "$size" ]; then
  echo "size mismatch: $actual != $size" >&2
  exit 1
fi
mv "$tmp" "$out"
rm -rf "$part_dir"
echo "ok: $out ($size bytes)"
