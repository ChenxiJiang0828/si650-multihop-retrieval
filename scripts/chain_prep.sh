#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
benchmark="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
scratch="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
cohort="$1"
IFS=, read -ra gpu <<< "${2:-4,5,6,7}"
case "$cohort" in
    calibration) work="$revision/.runtime/work"; source="$literature"; archive="$dense_cache"; split=tune ;;
    matched) source="$benchmark"; work="$source/work"; archive="$cache/benchmark/full"; split=dev ;;
    wide) source="$literature/official"; work="$source/work"; archive="$dense_cache/official"; split=dev ;;
    *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
esac
prior="$previous/retrieval/second_$cohort"
packed="$scratch/packed/$cohort"
temp="$packed/outputs"
mkdir -p "$temp/logs"
ln -sfn "$archive/$split.qwen.npz" "$packed/$split.qwen.npz"
ln -sfn "$prior/$split.lit.retrieval.jsonl" "$temp/$split.lit.retrieval.jsonl"
pack_pool "$work" "$packed" "$temp" "$source" "$archive" "$split" both
cmp "$prior/$split.lit.candidates.jsonl" "$temp/$split.lit.candidates.jsonl"
echo "UNCHANGED_POOL_AND_PROPOSALS $cohort"
