#!/usr/bin/env bash
# Shared setup for the paper comparisons and fixed-budget retrieval experiment.
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
literature=${SI650_LITERATURE_ROOT:-$HOME/si650_evidence_sets_20261124_literature}/artifacts
iterative=${SI650_ITERATIVE_ROOT:-$HOME/si650_evidence_sets_20261124_iterative}/artifacts
dense_cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
qwen_models=${SI650_ITERATIVE_CACHE:-/tmp/$USER/si650_iterative}/qwen_pair/hf
cache=${SI650_SOTA_CACHE:-/tmp/$USER/si650_sota}
out="$PWD/artifacts"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME=${SI650_PAIR_HF:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

wait_workers() {
  local failed=0
  for pid in "$@"; do wait "$pid" || failed=1; done
  return "$failed"
}

pack_pool() {
  local work="$1" temp="$2" target="$3" source="$4" source_cache="$5" split="$6" pool="$7"
  mkdir -p "$temp/reuse" "$target/logs"
  ln -sfn "$source_cache/listwise_features.npz" "$temp/reuse/features.npz"
  ln -sfn "$source/all_pair_plan.jsonl" "$temp/reuse/feature_plan.jsonl"
  python3 - "$temp/reuse/feature_profile.json" "$revision/artifacts/feature_profile.json" "$source_cache" <<'PY'
from pathlib import Path
import sys
from si650.data import read_json, write_json
receipt, earlier, cache = map(Path, sys.argv[1:])
write_json(receipt, read_json(earlier) + [read_json(p) for p in sorted(cache.glob("pairs.*.json"))])
PY
  for file in "$dense_cache"/qwen.docs.*.npz; do ln -sfn "$file" "$temp/"; done
  python3 -m si650.literature_lists prepare "$work" "$temp" "$target" "$temp/reuse" "$temp/reuse" \
    --splits "$split" --methods "$pool"
  local pids=()
  for i in "${!gpu[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.encode pairs "$work" "$temp" "$target" \
      --shard "$i" --shards "${#gpu[@]}" --batch 128 > "$target/logs/minilm-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
  python3 -m si650.literature_lists pack "$work" "$temp" "$target" "$temp/reuse" "$temp/reuse" \
    --splits "$split" --methods "$pool" --no-verify-legacy
}

score_qwen_pool() {
  local work="$1" temp="$2" target="$3" split="$4" earlier_work="$5" earlier_candidates="$6" earlier_qwen="$7"
  mkdir -p "$target/qwen/logs"
  ln -sfn "$iterative/qwen_pair/model.json" "$target/qwen/model.json"
  local pids=() args=("$work" "$temp" "$target" "$literature" "$target/qwen" "$target")
  for i in "${!gpu[@]}"; do
    HF_HOME="$qwen_models" HF_HUB_CACHE="$qwen_models/hub" CUDA_VISIBLE_DEVICES=${gpu[$i]} \
      python3 -m si650.iterative_qwen score "${args[@]}" --split "$split" --shard "$i" \
      --shards "${#gpu[@]}" --reuse "$earlier_work" "$earlier_candidates" "$earlier_qwen" \
      > "$target/qwen/logs/score-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
}

qwen_pool() {
  local work="$1" temp="$2" target="$3" split="$4"
  score_qwen_pool "$@"
  shift 7
  if [[ $# -eq 0 ]]; then set -- --modes reference blend; fi
  local args=("$work" "$temp" "$target" "$literature" "$target/qwen" "$target")
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_qwen evaluate "${args[@]}" \
    --split "$split" "$@"
}
