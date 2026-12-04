#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
scope=${1:-full}
IFS=, read -r -a gpu <<< "${2:-0,1,2,3}"
work="$literature/official/work"
target="$out/benchmark/$scope"
temp="$cache/benchmark/$scope"
case "$scope" in
  full) subset=() ;;
  sampled) subset=(--published "$out/benchmark_inputs") ;;
  *) printf '%s\n' 'Use full or sampled' >&2; exit 1 ;;
esac
mkdir -p "$target" "$temp"
python3 -m si650.paper_benchmark scope "$base/data/musique_v1.0.zip" "$work" "$dense_cache/official" \
  "$temp" "$target" "${subset[@]}"
if [[ ! -s "$target/dev.lit.retrieval.jsonl" ]]; then
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.paper_benchmark retrieve "$target/work" "$temp" \
    "$target" "$dense_cache" "$literature"
fi
pack_pool "$target/work" "$temp" "$target" "$literature/official" "$dense_cache/official" dev both
qwen_pool "$target/work" "$temp" "$target" dev "$work" "$literature/official" "$iterative/qwen_pair/official"
echo "SOTA_BENCHMARK_COMPLETE $scope"
