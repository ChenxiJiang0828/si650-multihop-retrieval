#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
work="$revision/.runtime/work"
target="$out/reader/link_order_calibration"
relation="$out/retrieval/relation_calibration"
epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
    "$previous/reader_adaptation/reader_lock.json")
python3 -m si650.frontier_reader plan "$work" "$target/input" \
    --split tune --retrieval "$relation/tune.relation_blend.17.jsonl"
python3 -m si650.order_reader "$target/input" "$previous/adaptive_retrieval/calibration" \
    "$relation" "$target" --only-links
test -s "$target/control/reader.inputs.jsonl"
export SI650_LLAMA_SLOT_CONTEXT=2560
model="$out/models/qwen35b.json"
bash scripts/frontier_llama.sh "$work" "$target/control" "$model" \
  "$target/control/generations" 0,1 short 0 1 4 384 > "$target/control.log" 2>&1 &
control="$!"
bash scripts/frontier_llama.sh "$work" "$target/bridge_last" "$model" \
  "$target/bridge_last/generations" 2,3 short 0 1 4 384 > "$target/bridge_last.log" 2>&1 &
wait_workers "$control" "$!"
python3 -m si650.frontier_grade "$work" "$target/control" "$previous/reader_adaptation/calibration/$epoch" \
    "$target/results.json" --indexed-reference --compare-to reference \
    --candidate reference "$target/control/generations/short" \
    --candidate bridge_last "$target/bridge_last/generations/short"
echo LINK_ORDER_CALIBRATION_COMPLETE
