#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
work="$revision/.runtime/work"
panel="$out/reader/sample"
epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
    "$previous/reader_adaptation/reader_lock.json")
target="$out/reader/ordering_sample"
model="$out/models/qwen35b.json"
export SI650_LLAMA_SLOT_CONTEXT=2560
python3 -m si650.order_reader "$panel" "$previous/adaptive_retrieval/calibration" \
   "$out/retrieval/relation_calibration" "$target"
bash scripts/frontier_llama.sh "$work" "$target/bridge_first" "$model" \
  "$target/bridge_first/generations" 4,5 short 0 1 4 384 > "$target/bridge_first.log" 2>&1 &
first="$!"
bash scripts/frontier_llama.sh "$work" "$target/bridge_last" "$model" \
  "$target/bridge_last/generations" 6,7 short 0 1 4 384 > "$target/bridge_last.log" 2>&1 &
wait_workers "$first" "$!"
python3 -m si650.frontier_grade "$work" "$panel" "$previous/reader_adaptation/calibration/$epoch" \
   "$target/results.json" --indexed-reference --candidate baseline "$out/reader/long_sample/short" --compare-to baseline \
   --candidate bridge_first "$target/bridge_first/generations/short" \
   --candidate bridge_last "$target/bridge_last/generations/short"
echo ORDERING_PILOT_COMPLETE
