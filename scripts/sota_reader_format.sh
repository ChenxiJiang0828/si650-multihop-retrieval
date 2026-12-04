#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
target="$out/reader"
trial="$target/format_calibration"
model_cache=${SI650_QWEN_READER_HOME:-/dev/shm/$USER/si650_sota_qwen}/hub
work="$revision/.runtime/work"

fetch_reader() {
  HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -m si650.paper_reader fetch "$work" "$target" \
    --model "$target/qwen_model.json" --hf-cache "$model_cache"
}

score_format() {
  local mode="$1" input="$2" work_dir="$3"
  shift 3
  local devices=("$@") pids=()
  mkdir -p "$input/logs"
  for i in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.paper_reader answer "$work_dir" "$input" \
      --model "$target/qwen_model.json" --hf-cache "$model_cache" --shard "$i" --shards "${#devices[@]}" \
      --batch 8 --style "$mode" > "$input/logs/answer-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
}

score_flan() {
  local input="$1" work_dir="$2"
  shift 2
  local devices=("$@") pids=()
  mkdir -p "$input/logs"
  for i in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.reader answer "$work_dir" "$input" \
      --shard "$i" --shards "${#devices[@]}" --batch 24 > "$input/logs/answer-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
}

case "${1:-calibrate}" in
  calibrate)
    python3 -m si650.reader_calibration plan "$work" "$iterative/qwen_pair" "$trial"
    fetch_reader
    pids=()
    CUDA_VISIBLE_DEVICES=${2:-0} python3 -m si650.reader answer "$work" "$trial/flan" --shard 0 --shards 1 &
    pids+=("$!")
    IFS=, read -ra span <<< "${3:-1,2}"
    IFS=, read -ra reasoned <<< "${4:-3,4,5}"
    score_format span "$trial/span" "$work" "${span[@]}" &
    pids+=("$!")
    score_format reasoned "$trial/reasoned" "$work" "${reasoned[@]}" &
    pids+=("$!")
    wait_workers "${pids[@]}"
    python3 -m si650.reader_calibration grade "$work" "$iterative/qwen_pair" "$trial"
    echo SOTA_READER_FORMAT_CALIBRATION_COMPLETE
    ;;
  assess)
    selected=$(python3 - "$trial/format_results.json" <<'PY'
from pathlib import Path
import sys
from si650.data import read_json
print(read_json(Path(sys.argv[1]))["chosen"])
PY
    )
    if [[ "$selected" == flan ]]; then
      echo SOTA_READER_FLAN_RETAINED
      exit 0
    fi
    fetch_reader
    official="$literature/official/work"
    run="$target/selected_$selected"
    mkdir -p "$run"
    ln -sfn "$target/qwen/reader.inputs.jsonl" "$run/reader.inputs.jsonl"
    IFS=, read -ra devices <<< "${2:-0,1,2,3,4,5,6,7}"
    score_format "$selected" "$run" "$official" "${devices[@]}"
    python3 -m si650.paper_reader grade "$official" "$target" --qwen-directory "$run" \
      --results-path "$target/reader_format_replay.json"
    echo "SOTA_READER_FORMAT_REPLAY_COMPLETE $selected"
    ;;
  sampled)
    sampled="$out/benchmark/sampled"
    panel="$target/sampled"
    args=(sampled "$sampled/work" "$target" "$sampled" "$out/benchmark_inputs" "$panel")
    python3 -m si650.paper_reader_evidence plan "${args[@]}"
    for reader in flan reasoned; do
      mkdir -p "$panel/$reader"
      ln -sfn "$panel/reader.inputs.jsonl" "$panel/$reader/reader.inputs.jsonl"
    done
    IFS=, read -ra flan <<< "${2:-0,1}"
    IFS=, read -ra reasoned <<< "${3:-2,3,4,5}"
    fetch_reader
    score_flan "$panel/flan" "$sampled/work" "${flan[@]}" &
    flan_pid=$!
    score_format reasoned "$panel/reasoned" "$sampled/work" "${reasoned[@]}" &
    wait_workers "$flan_pid" "$!"
    python3 -m si650.paper_reader_evidence grade "${args[@]}"
    echo SOTA_READER_SAMPLED_COMPLETE
    ;;
  order-calibrate|order-wide|order-dev)
    scope=${1#order-}
    panel="$target/order_$scope"
    case "$scope" in
      calibrate) scope=calibration ; panel="$target/order_$scope" ; args=(calibration "$work" "$trial" "$literature" "$iterative/qwen_pair/tune" "$panel") ;;
      wide) args=(wide "$literature/official/work" "$target" "$literature/official" "$iterative/qwen_pair/official/dev" "$panel") ;;
      dev) args=(dev "$literature/official/work" "$target" "$out/benchmark/full" "$out/benchmark/full/qwen/dev" "$panel") ;;
    esac
    if [[ "$scope" != calibration ]]; then
      status=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["best_f1"])' \
        "$target/order_calibration/results.json")
      if [[ "$status" != support_first ]]; then
        echo SOTA_READER_ORIGINAL_ORDER_RETAINED
        exit 0
      fi
    fi
    IFS=, read -ra flan <<< "${2:-0,1}"
    python3 -m si650.paper_reader_evidence plan "${args[@]}"
    score_flan "$panel" "${args[1]}" "${flan[@]}"
    python3 -m si650.paper_reader_evidence grade "${args[@]}"
    echo "SOTA_READER_ORDER_COMPLETE $scope"
    ;;
  *) printf '%s\n' 'Use calibrate, assess, sampled, order-calibrate, order-dev, or order-wide' >&2; exit 1 ;;
esac
