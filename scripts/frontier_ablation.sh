#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
outcomes="$out/reader"
model="$out/models/qwen35b.json"
export SI650_LLAMA_SLOT_CONTEXT=2560

exec 8>"$outcomes/.frontier_generation.lock"
flock 8
for cohort in matched wide; do
    work="$sota/benchmark/full/work"
    if [[ "$cohort" == wide ]]; then work="$literature/official/work"; fi
    base="$outcomes/$cohort"
    replay="${base}_replay"
    target="${base}_ablation"
    test -s "$replay/selected.predictions.jsonl"
    python3 -m si650.frontier_ablation plan "$work" "$base" "$replay" "$target"
    if [[ -s "$target/mapping.jsonl" ]]; then
        bash scripts/frontier_llama.sh "$work" "$target/length_only" "$model" \
          "$target/length_only/generations" 0,1 short 0 1 4 384 &
        pids=("$!")
        bash scripts/frontier_llama.sh "$work" "$target/relation_only" "$model" \
          "$target/relation_only/generations" 2,3 short 0 1 4 148 &
        pids+=("$!")
        wait_workers "${pids[@]}"
    fi
    python3 -m si650.frontier_ablation grade "$work" "$base" "$replay" "$target"
done
echo FRONTIER_PASSAGE_ABLATION_COMPLETE
