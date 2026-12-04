#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
cohort="$1"
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
older="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
benchmark="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
export SI650_FRONTIER_CACHE="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}" SI650_LLAMA_SLOT_CONTEXT=2560
export HF_HUB_OFFLINE=1
target="$out/answer/$cohort"
IFS=: read -ra devices <<< "${2:-0,1:2,3:4,5:6,7}"
model="$out/models/qwen35b.json"
prior=()
case "$cohort" in
  control|calibration) work="$revision/.runtime/work" ;;
  matched) work="$benchmark/work" ;;
  wide)
    work="$literature/official/work"
    prior=(--previous "$older/reader_capacity/official/fallback_predictions.jsonl")
    ;;
  *) echo 'Use control, calibration, matched, or wide' >&2; exit 2 ;;
esac
run_reader() {
    local plan="$1" generations="$2" pids=()
    mkdir -p "$generations/logs"
    for i in "${!devices[@]}"; do
        bash scripts/frontier_llama.sh "$work" "$plan" "$model" "$generations" \
           "${devices[$i]}" short "$i" "${#devices[@]}" 4 384 > "$generations/logs/worker-$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
}
if [[ "$cohort" == control ]]; then
    python3 -m si650.frontier_reader plan "$work" "$target" --split tune \
       --retrieval "$previous/retrieval/second_calibration/tune.second_100.17.jsonl" \
       --sample "$previous/reader/sample/mapping.jsonl"
    run_reader "$target" "$target/generations"
    echo CHAIN_CONTROL_READY
    exit 0
fi
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/outcome_lock.json")
if [[ "$choice" == prior ]]; then echo CHAIN_PRIOR_RETAINED; exit 0; fi
if [[ "$cohort" == calibration ]]; then
    baseline="$out/answer/control"
    python3 -m si650.frontier_reader plan "$work" "$target" --split tune \
       --retrieval "$out/outcome_calibration/tune.$choice.17.jsonl" --sample "$previous/reader/sample/mapping.jsonl"
    await_control() {
        local file="$1" job="${SI650_CONTROL_PID:-}"
        until [[ -s "$file" ]]; do
            [[ -n "$job" ]] && kill -0 "$job" 2>/dev/null && [[ "$(ps -p "$job" -o stat=)" != Z* ]] || {
                echo "Reader control did not produce $file" >&2
                return 1
            }
            sleep 4
        done
    }
    await_control "$baseline/mapping.jsonl"
    cmp "$target/mapping.jsonl" "$baseline/mapping.jsonl"
    run_reader "$target" "$target/generations"
    await_control "$baseline/generations/short/reader.profile.00.json"
    epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
        "$older/reader_adaptation/reader_lock.json")
    python3 -m si650.frontier_grade "$work" "$target" "$older/reader_adaptation/calibration/$epoch" \
       "$target/results.json" --indexed-reference --compare-to baseline \
       --candidate baseline "$baseline/generations/short" --candidate chain "$target/generations/short"
else
    baseline="$target/control"
    python3 -m si650.frontier_reader plan "$work" "$baseline" \
       --retrieval "$previous/retrieval/second_$cohort/dev.second_100.17.jsonl"
    ln -sfn "$previous/reader/second_$cohort/selected.predictions.jsonl" "$baseline/selected.predictions.jsonl"
    python3 -m si650.frontier_replay plan "$work" "$baseline" "$target" \
       --retrieval "$out/outcome_$cohort/dev.$choice.17.jsonl" --base-doc-limit 384 --doc-limit 384
    if [[ -s "$target/reader.inputs.jsonl" ]]; then
        run_reader "$target" "$target/generations"
    fi
    python3 -m si650.frontier_replay grade "$work" "$baseline" "$target" \
       --answer-dir "$target/generations/short" --skip-prompt-profile "${prior[@]}"
fi
echo "CHAIN_READER_COMPLETE $cohort"
