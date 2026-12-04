#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
shelf="${SI650_FRONTIER_CACHE:-/dev/shm/$USER/si650_frontier}"
older="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts/adaptive_retrieval"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
cohort="$1"
stage="${2:-plan}"
IFS=, read -ra gpu <<< "${3:-0,1,2,3}"
first="$out/retrieval/relation_$cohort"
target="$out/retrieval/second_$cohort"
scope=()
case "$cohort" in
  calibration)
    work="$revision/.runtime/work"
    prior="$older/calibration"
    split=tune
    base_folder="$literature"
    base_cache="$dense_cache"
    ;;
  matched)
    base_folder="$sota/benchmark/full"
    base_cache="$cache/benchmark/full"
    work="$base_folder/work"
    prior="$out/retrieval/matched"
    split=dev
    scope=(--scope "$base_folder/scope.json")
    ;;
  wide)
    base_folder="$literature/official"
    base_cache="$dense_cache/official"
    work="$base_folder/work"
    prior="$older/official"
    split=dev
    ;;
  *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
esac
lock="$out/retrieval/second_calibration/continuation_lock.json"
if [[ "$cohort" != calibration ]]; then
    chosen=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$lock")
    if [[ "$chosen" == baseline ]]; then echo SECOND_SEARCH_BASELINE_RETAINED; exit 0; fi
fi

model="$older/planner_model.json"
previous_route="$prior/$split.adaptive_routes.jsonl"
plan="$target/plans"
mkdir -p "$plan/logs"
if [[ "$stage" == plan ]]; then
    pids=()
    for i in "${!gpu[@]}"; do
      CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.adaptive_retrieval plan \
        "$work" "$first" "$plan" --model "$model" --hf-cache "$shelf/planner/hub" --split "$split" \
        --reference-mode relation_blend --prior-routes "$previous_route" \
        --shard "$i" --shards "${#gpu[@]}" > "$plan/logs/plan-$i.log" 2>&1 &
      pids+=("$!")
    done
    wait_workers "${pids[@]}"
    CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.adaptive_retrieval retrieve \
        "$work" "$first" "$target" --prior "$prior" --plans "$plan" --reference-mode relation_blend \
        --embeddings "$literature" --cache "$dense_cache" --split "$split" "${scope[@]}"
    echo "SECOND_SEARCH_PLANS_COMPLETE $cohort"
elif [[ "$stage" == rank ]]; then
    packed="$shelf/retrieval/second_$cohort"
    mkdir -p "$packed" "$target/step_scores"
    ln -sfn "$base_cache/$split.qwen.npz" "$packed/$split.qwen.npz"
    pack_pool "$work" "$packed" "$target" "$base_folder" "$base_cache" "$split" both
    score_qwen_pool "$work" "$packed" "$target" "$split" "$work" "$prior" "$prior/qwen"
    pids=()
    for i in "${!gpu[@]}"; do
      HF_HOME="$qwen_models" HF_HUB_CACHE="$qwen_models/hub" CUDA_VISIBLE_DEVICES=${gpu[$i]} \
        python3 -m si650.frontier_relation score "$work" "$target/$split.adaptive_routes.jsonl" \
        "$prior/qwen/model.json" "$target/step_scores" --shard "$i" --shards "${#gpu[@]}" \
        > "$plan/logs/relation-$i.log" 2>&1 &
      pids+=("$!")
    done
    wait_workers "${pids[@]}"
    CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.continuation \
        "$work" "$packed" "$first" "$prior" "$literature" "$target" "$lock" --split "$split"
    echo "SECOND_SEARCH_COMPLETE $cohort"
else
    echo 'Use plan or rank' >&2
    exit 2
fi
