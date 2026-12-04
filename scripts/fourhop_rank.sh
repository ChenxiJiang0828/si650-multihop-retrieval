#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/fourhop_common.sh "$1"
IFS=, read -ra gpu <<< "${2:-2,3,4,5,6,7}"
scoring="$scratch/verified"
replay=()
question_cache="$recent"
if [[ -n "${SI650_FOURHOP_BASE_VERIFIED:-}" ]]; then replay=(--reuse "$SI650_FOURHOP_BASE_VERIFIED"); fi
if [[ -n "${SI650_FOURHOP_BASE_QUESTION_SCORES:-}" ]]; then question_cache="$SI650_FOURHOP_BASE_QUESTION_SCORES"; fi
mkdir -p "$scoring/logs"
CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.fourhop_retrieve search "$work" "$target/slots.jsonl" \
  "$incumbent" "$dense_cache" "$literature" "$scoring" "${scope[@]}"
pids=()
for i in "${!gpu[@]}"; do
    HF_HOME="$qwen_models" HF_HUB_CACHE="$qwen_models/hub" CUDA_VISIBLE_DEVICES=${gpu[$i]} \
      python3 -m si650.fourhop_retrieve score "$work" "$scoring/trace.shortlist.jsonl" "$recent/qwen/model.json" \
      "$scoring" --shard "$i" --shards "${#gpu[@]}" "${replay[@]}" >"$scoring/logs/verify-$i.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"
python3 -m si650.fourhop_retrieve build "$work" "$reference" "$scoring" "$previous/multibridge_$cohort" \
  "$data" --split "$split" --method "$before"
cp "$data/trace.pool.json" "$scoring/search.json" "$scoring"/verification.*.json "$target/"
ln -sfn "$archive/$split.qwen.npz" "$packed/$split.qwen.npz"
pack_pool "$work" "$packed" "$data" "$source" "$archive" "$split" both
score_qwen_pool "$work" "$packed" "$data" "$split" "$work" "$question_cache" "$question_cache/qwen"
CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.fourhop_rank rank "$work" "$packed" "$data" \
   "$previous/multibridge_$cohort" "$literature" "$previous/fits" "$target" "$out/fourhop_lock.json" \
   --split "$split" --method "$before"
echo "FOURHOP_RANK_COMPLETE $cohort"

