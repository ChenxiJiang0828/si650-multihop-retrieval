#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
adaptive="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts/adaptive_retrieval"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
cohort="$1"
export SI650_FRONTIER_CACHE="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
export SI650_LLAMA_SLOT_CONTEXT=2560 HF_HUB_OFFLINE=1
if [[ "$cohort" == wide ]]; then export SI650_STRIPED_READER=1; fi
split=dev
case "$cohort" in
    calibration) work="$revision/.runtime/work"; earlier="$adaptive/calibration"; split=tune ;;
    matched) work="$sota/work"; earlier="$previous/retrieval/matched"; queries="$cache/benchmark/full/dev.qwen.npz" ;;
    wide) work="$literature/official/work"; earlier="$adaptive/official"; queries="$dense_cache/official/dev.qwen.npz" ;;
    *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
esac
target="$SI650_FRONTIER_CACHE/multibridge/$cohort/plan"
recent="$previous/retrieval/second_$cohort"
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/outcome_lock.json")
retrieval="$out/outcome_$cohort/$split.$choice.17.jsonl"
subset=()
if [[ "$split" == dev ]]; then
    gate="$out/planner_gate.json"
    test -s "$gate"
    python3 -m si650.multibridge_gate manifest "$work" "$queries" "$out/fits" "$target/selected.jsonl" --lock "$gate"
    subset=(--sample "$target/selected.jsonl")
    matched="$SI650_FRONTIER_CACHE/multibridge/matched/plan"
    if [[ "$cohort" == wide && -s "$matched/actions.jsonl" ]] &&             cmp -s "$sota/work/corpus.jsonl" "$work/corpus.jsonl"; then
        subset+=(--reuse "$matched")
    fi
fi
python3 -m si650.multibridge_plan prepare "$work" "$target" --source "$retrieval" \
   --earlier "$earlier/$split.adaptive_routes.jsonl" --recent "$recent/$split.adaptive_routes.jsonl" --split "$split" "${subset[@]}"
IFS=: read -ra pairs <<< "${2:-0,1:2,3:4,5:6,7}"
mkdir -p "$target/generations/logs"
if [[ -s "$target/reader.inputs.jsonl" ]]; then
for i in "${!pairs[@]}"; do
    bash scripts/frontier_llama.sh "$work" "$target" "$out/models/qwen35b.json" "$target/generations" \
      "${pairs[$i]}" lookup "$i" "${#pairs[@]}" 4 248 > "$target/generations/logs/worker-$i.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"
fi
python3 -m si650.multibridge_plan verify "$work" "$target"
mkdir -p "$out/multibridge_$cohort"
cp "$target/planner_summary.json" "$target/actions.jsonl" "$out/multibridge_$cohort/"
echo "MULTIBRIDGE_PLANNER_COMPLETE $cohort"
