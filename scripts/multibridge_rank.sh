#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
scratch="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
cohort="$1"
IFS=, read -ra gpu <<< "${2:-0,1,2,3}"
split=dev
scope=()
case "$cohort" in
    calibration) work="$revision/.runtime/work"; source="$literature"; archive="$dense_cache"; split=tune ;;
    matched) source="$sota"; work="$source/work"; archive="$cache/benchmark/full"; scope=(--scope "$source/scope.json") ;;
    wide) source="$literature/official"; work="$source/work"; archive="$dense_cache/official" ;;
    *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
esac
lock="$out/multibridge_lock.json"
if [[ "$cohort" != calibration ]]; then
    picked=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$lock")
    if [[ "$picked" == prior ]]; then echo MULTIBRIDGE_REFERENCE_RETAINED; exit 0; fi
fi
prior="$previous/retrieval/second_$cohort"
baseline="$out/outcome_$cohort"
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/outcome_lock.json")
target="$out/multibridge_$cohort"
packed="$scratch/multibridge/$cohort/packed"
data="$packed/outputs"
mkdir -p "$data/logs"
ln -sfn "$archive/$split.qwen.npz" "$packed/$split.qwen.npz"
CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.multibridge_retrieve "$work" "$prior" "$baseline" \
    "$target/actions.jsonl" "$dense_cache" "$literature" "$data" --mode "$choice" --split "$split" "${scope[@]}"
pack_pool "$work" "$packed" "$data" "$source" "$archive" "$split" both
score_qwen_pool "$work" "$packed" "$data" "$split" "$work" "$prior" "$prior/qwen"
pids=()
for branch in 0 1; do
    for i in "${!gpu[@]}"; do
        HF_HOME="$qwen_models" HF_HUB_CACHE="$qwen_models/hub" CUDA_VISIBLE_DEVICES=${gpu[$i]} \
          python3 -m si650.frontier_relation score "$work" "$data/$split.branch$branch.jsonl" \
           "$prior/qwen/model.json" "$data/branch${branch}_scores" --shard "$i" --shards "${#gpu[@]}" \
           > "$data/logs/link-$branch-$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
    pids=()
done
cp "$data/retrieval_profile.json" "$target/retrieval_profile.json"
CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.multibridge_rank "$work" "$packed" "$data" "$baseline" \
   "$literature" "$out/fits" "$target" "$lock" --split "$split" --baseline "$choice" --fallback "$prior"
echo "MULTIBRIDGE_COMPLETE $cohort"
