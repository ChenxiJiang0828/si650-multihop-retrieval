#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
benchmark="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
scratch="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/outcome_lock.json")
test "$choice" != prior
CUDA_VISIBLE_DEVICES=0 python3 -m si650.chain_outcome evaluate "$benchmark/work" "$scratch/packed/matched" \
  "$previous/retrieval/second_matched" "$literature" "$out/fits" "$out/outcome_matched" \
  --lock "$out/outcome_lock.json" --split dev > logs/outcome-matched.log 2>&1 &
p="$!"
CUDA_VISIBLE_DEVICES=1 python3 -m si650.chain_outcome evaluate "$literature/official/work" "$scratch/packed/wide" \
  "$previous/retrieval/second_wide" "$literature" "$out/fits" "$out/outcome_wide" \
  --lock "$out/outcome_lock.json" --split dev > logs/outcome-wide.log 2>&1 &
wait_workers "$p" "$!"
echo OUTCOME_BOTH_SCOPES
