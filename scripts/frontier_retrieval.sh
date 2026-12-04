#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh

IFS=, read -ra gpu <<< "${1:-0,1,2,3}"
base_run="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}"
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}"
benchmark="$base_run/artifacts/benchmark/full"
work="$benchmark/work"
target="$out/retrieval/matched"
prior_cache="$cache/benchmark/full"
scratch="${SI650_FRONTIER_CACHE:-/dev/shm/$USER/si650_frontier}/retrieval/matched"
mode=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
    "$previous/artifacts/adaptive_retrieval/calibration/retrieval_lock.json")
if [[ "$mode" != anchored_blend ]]; then
    echo 'This replay expects the previously calibrated anchor score' >&2
    exit 1
fi
mkdir -p "$scratch"
ln -sfn "$prior_cache/dev.qwen.npz" "$scratch/dev.qwen.npz"
if [[ ! -s "$target/dev.lit.retrieval.jsonl" ]]; then
    if ! compgen -G "$target/plans/plan.*.jsonl" > /dev/null; then
        plans="$target/plans"
        models="${SI650_ADAPTIVE_PLANNER_HOME:-/dev/shm/$USER/si650_adaptive_planner}/hub"
        checkpoint="$previous/artifacts/adaptive_retrieval/planner_model.json"
        mkdir -p "$plans/logs"
        HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=90 \
          python3 -m si650.paper_reader fetch "$work" "$plans" --model "$checkpoint" --hf-cache "$models"
        pids=()
        for i in "${!gpu[@]}"; do
            CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.adaptive_retrieval plan \
              "$work" "$benchmark" "$plans" --model "$checkpoint" --hf-cache "$models" --split dev \
              --shard "$i" --shards "${#gpu[@]}" > "$plans/logs/plan-$i.log" 2>&1 &
            pids+=("$!")
        done
        wait_workers "${pids[@]}"
    fi
    CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.adaptive_retrieval retrieve \
      "$work" "$benchmark" "$target" --prior "$benchmark" --scope "$benchmark/scope.json" \
      --plans "$target/plans" --embeddings "$literature" --cache "$dense_cache" --split dev
fi
pack_pool "$work" "$scratch" "$target" "$benchmark" "$prior_cache" dev both
qwen_pool "$work" "$scratch" "$target" dev "$work" "$benchmark" "$benchmark/qwen" \
    --modes reference "$mode" --adaptive-routes "$target/dev.adaptive_routes.jsonl"
python3 -m si650.adaptive_retrieval grade "$work" "$benchmark" "$target" --split dev --modes "$mode"
echo MATCHED_RETRIEVAL_SCORED

