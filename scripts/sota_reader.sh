#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
work="$literature/official/work"
target="$out/reader"
model_cache=${SI650_QWEN_READER_HOME:-/dev/shm/$USER/si650_sota_qwen}/hub
case "${1:-all}" in
  all|plan|answer|grade|qwen) stage=${1:-all} ;;
  *) printf '%s\n' 'Use all, plan, answer, qwen, or grade' >&2; exit 1 ;;
esac
IFS=, read -r -a flan <<< "${2:-0,1,2}"
IFS=, read -r -a qwen <<< "${3:-3,4,5}"

if [[ "$stage" == all || "$stage" == plan || "$stage" == qwen ]]; then
  python3 -m si650.paper_reader plan "$work" "$target" \
    --wide "$iterative/qwen_pair/official" --restricted "$out/benchmark/full"
fi

if [[ "$stage" == all || "$stage" == answer || "$stage" == qwen ]]; then
  mkdir -p "$target/logs"
  HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -m si650.paper_reader fetch "$work" "$target" \
    --model "$target/qwen_model.json" --hf-cache "$model_cache"
  pids=()
  if [[ "$stage" != qwen ]]; then
    for i in "${!flan[@]}"; do
      CUDA_VISIBLE_DEVICES=${flan[$i]} python3 -m si650.reader answer "$work" "$target/flan" \
        --shard "$i" --shards "${#flan[@]}" --batch 24 > "$target/logs/flan-$i.log" 2>&1 &
      pids+=("$!")
    done
  fi
  for i in "${!qwen[@]}"; do
    CUDA_VISIBLE_DEVICES=${qwen[$i]} python3 -m si650.paper_reader answer "$work" "$target/qwen" \
      --model "$target/qwen_model.json" --hf-cache "$model_cache" --shard "$i" --shards "${#qwen[@]}" \
      --batch 8 > "$target/logs/qwen-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
fi

if [[ "$stage" == all || "$stage" == qwen || "$stage" == grade ]]; then
  python3 -m si650.paper_reader grade "$work" "$target"
  echo SOTA_BENCHMARK_READERS_COMPLETE
fi
