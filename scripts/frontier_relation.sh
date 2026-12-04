#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
prior_run="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
shelf="${SI650_FRONTIER_CACHE:-/dev/shm/$USER/si650_frontier}"
scope="${1:-calibration}"
IFS=, read -ra gpu <<< "${2:-3,7}"
output="$out/retrieval/relation_$scope"
lock="$out/retrieval/relation_calibration/relation_lock.json"
pack=true
case "$scope" in
  calibration)
    work="$revision/.runtime/work"
    base_folder="$literature"
    base_cache="$dense_cache"
    prior="$prior_run/adaptive_retrieval/calibration"
    split=tune
    ;;
  wide)
    work="$literature/official/work"
    base_folder="$literature/official"
    base_cache="$dense_cache/official"
    prior="$prior_run/adaptive_retrieval/official"
    split=dev
    ;;
  matched)
    work="$sota/benchmark/full/work"
    prior="$out/retrieval/matched"
    split=dev
    pack=false
    ;;
  *) echo 'Use calibration, wide, or matched' >&2; exit 2 ;;
esac
if [[ "$scope" != calibration ]]; then
    mode=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$lock")
    if [[ "$mode" != relation_blend ]]; then
        echo RELATION_REFERENCE_RETAINED
        exit 0
    fi
fi
mkdir -p "$output/logs"
route_file="$prior/$split.adaptive_routes.jsonl"
score_dir="$output/step_scores"
pids=()
for i in "${!gpu[@]}"; do
    HF_HOME="$qwen_models" HF_HUB_CACHE="$qwen_models/hub" CUDA_VISIBLE_DEVICES=${gpu[$i]} \
      python3 -m si650.frontier_relation score "$work" "$route_file" "$prior/qwen/model.json" "$score_dir" \
        --shard "$i" --shards "${#gpu[@]}" > "$output/logs/relation-$i.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"
if "$pack"; then
    packed="$shelf/retrieval/relation_$scope"
    mkdir -p "$packed"
    ln -sfn "$base_cache/$split.qwen.npz" "$packed/$split.qwen.npz"
    ln -sfn "$prior/$split.lit.retrieval.jsonl" "$output/$split.lit.retrieval.jsonl"
    pack_pool "$work" "$packed" "$output" "$base_folder" "$base_cache" "$split" both
    python3 - "$prior/$split.lit.candidates.jsonl" "$output/$split.lit.candidates.jsonl" <<'PY'
from pathlib import Path
import sys
from si650.data import read_jsonl
expected, actual = map(Path, sys.argv[1:])
if read_jsonl(expected) != read_jsonl(actual):
    raise ValueError("Cached Qwen scores require an identical pool and proposal order")
PY
else
    packed="$shelf/retrieval/matched"
fi
CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_qwen evaluate \
    "$work" "$packed" "$prior" "$literature" "$prior/qwen" "$output" --split "$split" \
    --modes reference relation_blend --adaptive-routes "$route_file" --target-scores "$score_dir"
python3 -m si650.frontier_relation compare "$work" "$prior" "$output" "$output/results.json" \
    --split "$split" --lock "$lock"
echo "FRONTIER_RELATION_COMPLETE $scope"

