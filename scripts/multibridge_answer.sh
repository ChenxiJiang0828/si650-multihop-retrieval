#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
adaptive="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
export SI650_FRONTIER_CACHE="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
export SI650_LLAMA_SLOT_CONTEXT=2560 HF_HUB_OFFLINE=1
cohort="$1"
original=()
case "$cohort" in
  matched) work="$sota/work" ;;
  wide)
    work="$literature/official/work"
    original=(--previous "$adaptive/reader_capacity/official/fallback_predictions.jsonl")
    ;;
  *) echo 'Use matched or wide' >&2; exit 2 ;;
esac
target="$out/multibridge_answer/$cohort"
baseline="$target/control"
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/multibridge_lock.json")
test "$choice" != prior
python3 -m si650.frontier_reader plan "$work" "$baseline" \
   --retrieval "$previous/retrieval/second_$cohort/dev.second_100.17.jsonl"
ln -sfn "$previous/reader/second_$cohort/selected.predictions.jsonl" "$baseline/selected.predictions.jsonl"
python3 -m si650.frontier_replay plan "$work" "$baseline" "$target" \
   --retrieval "$out/multibridge_$cohort/dev.$choice.17.jsonl" --base-doc-limit 384 --doc-limit 384
if [[ -s "$target/reader.inputs.jsonl" ]]; then
    IFS=: read -ra pairs <<< "${2:-0,1:2,3:4,5:6,7}"
    mkdir -p "$target/generations/logs"
    for i in "${!pairs[@]}"; do
       bash scripts/frontier_llama.sh "$work" "$target" "$out/models/qwen35b.json" "$target/generations" \
          "${pairs[$i]}" short "$i" "${#pairs[@]}" 4 384 > "$target/generations/logs/worker-$i.log" 2>&1 &
       pids+=("$!")
    done
    wait_workers "${pids[@]}"
fi
python3 -m si650.frontier_replay grade "$work" "$baseline" "$target" \
   --answer-dir "$target/generations/short" --skip-prompt-profile "${original[@]}"
echo "MULTIBRIDGE_QA_COMPLETE $cohort"
