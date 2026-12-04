#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/fourhop_common.sh "$1"
IFS=: read -ra gpu_pairs <<< "${2:-2,3:4,5:6,7}"
export SI650_STRIPED_READER=1 SI650_LLAMA_SLOT_CONTEXT=2560
answers="$target/qa"

run_short() {
    local pids=()
    if [[ ! -s "$answers/reader.inputs.jsonl" ]]; then return; fi
    mkdir -p "$answers/generations/logs"
    for i in "${!gpu_pairs[@]}"; do
        bash scripts/frontier_llama.sh "$work" "$answers" "$out/models/qwen35b.json" "$answers/generations" \
          "${gpu_pairs[$i]}" short "$i" "${#gpu_pairs[@]}" 4 384 >"$answers/generations/logs/worker-$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
}

if [[ "$cohort" == calibration ]]; then
    reuse=()
    if [[ -n "${SI650_FOURHOP_READER_REUSE:-}" ]]; then reuse=(--reuse "$SI650_FOURHOP_READER_REUSE"); fi
    python3 -m si650.fourhop_calibration plan "$work" "$target" "$answers" --previous "$incumbent" --split "$split" \
      --model "$out/models/qwen35b.json" "${reuse[@]}"
    run_short
    python3 -m si650.fourhop_calibration grade "$work" "$target" "$answers" --split "$split" \
      --lock "${SI650_FOURHOP_CALIBRATION_LOCK:-$out/fourhop_lock.json}"
else
    control="$answers/control"
    chosen=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["method"])' "$out/fourhop_lock.json")
    python3 -m si650.frontier_reader plan "$work" "$control" --retrieval "$incumbent"
    ln -sfn "$previous/multibridge_answer/$cohort/selected.predictions.jsonl" "$control/selected.predictions.jsonl"
    python3 -m si650.frontier_replay plan "$work" "$control" "$answers" \
      --retrieval "$target/$split.$chosen.17.jsonl" --base-doc-limit 384 --doc-limit 384
    run_short
    python3 -m si650.frontier_replay grade "$work" "$control" "$answers" \
      --answer-dir "$answers/generations/short" --skip-prompt-profile
fi
echo "FOURHOP_QA_COMPLETE $cohort"

