#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
scratch="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
work="$revision/.runtime/work"
features="$dense_cache/listwise_features.npz"
queries="$dense_cache/train.qwen.npz"
mkdir -p logs
bash scripts/chain_prep.sh calibration
mapfile -t seeds < <(python3 -c 'from si650.settings import SEEDS; print(*SEEDS, sep="\n")')
pids=()
for i in "${!seeds[@]}"; do
    seed=${seeds[$i]}
    CUDA_VISIBLE_DEVICES=$i python3 -m si650.chain_model "$work" "$features" "$literature" "$queries" \
      "$literature" "$out/fits/$seed" --seed "$seed" > "logs/fit-$seed.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"
CUDA_VISIBLE_DEVICES=0 python3 -m si650.chain_experiment "$work" "$scratch/packed/calibration" \
  "$previous/retrieval/second_calibration" "$literature" "$out/fits" "$out/calibration" "$out/chain_lock.json"
pids=()
for i in "${!seeds[@]}"; do
    seed=${seeds[$i]}
    CUDA_VISIBLE_DEVICES=$i python3 -m si650.chain_outcome fit "$work" "$features" "$literature" \
      "$literature" "$out/fits" "$out/fits/$seed" --queries "$queries" --seed "$seed" \
      > "logs/outcome-fit-$seed.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"
CUDA_VISIBLE_DEVICES=0 python3 -m si650.chain_outcome evaluate "$work" "$scratch/packed/calibration" \
  "$previous/retrieval/second_calibration" "$literature" "$out/fits" "$out/outcome_calibration" \
  --lock "$out/outcome_lock.json"
