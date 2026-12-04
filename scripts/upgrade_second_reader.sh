#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
earlier="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
cohort="$1"
old="$out/reader/${cohort}_replay"
target="$out/reader/second_$cohort"
reference="$target/control"
mode=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
    "$out/retrieval/second_calibration/continuation_lock.json")
prior=()
case "$cohort" in
  matched) work="$sota/benchmark/full/work" ;;
  wide)
    work="$literature/official/work"
    prior=(--previous "$earlier/reader_capacity/official/fallback_predictions.jsonl")
    ;;
  *) echo 'Use matched or wide' >&2; exit 2 ;;
esac
baseline="$out/retrieval/relation_$cohort/dev.relation_blend.17.jsonl"
revised="$out/retrieval/second_$cohort/dev.$mode.17.jsonl"
python3 -m si650.frontier_reader plan "$work" "$reference" --retrieval "$baseline"
ln -sfn "$old/selected.predictions.jsonl" "$reference/selected.predictions.jsonl"
python3 -m si650.frontier_replay plan "$work" "$reference" "$target" --retrieval "$revised" \
    --base-doc-limit 384 --doc-limit 384
exec 8>"$out/reader/.upgrade_generation.lock"
flock 8
if [[ -s "$target/reader.inputs.jsonl" ]]; then
    IFS=: read -ra devices <<< "${2:-4,5:6,7}"
    export SI650_LLAMA_SLOT_CONTEXT=2560
    pids=()
    for i in "${!devices[@]}"; do
      bash scripts/frontier_llama.sh "$work" "$target" "$out/models/qwen35b.json" "$target/generations" \
        "${devices[$i]}" short "$i" "${#devices[@]}" 4 384 & 
      pids+=("$!")
    done
    wait_workers "${pids[@]}"
fi
python3 -m si650.frontier_replay grade "$work" "$reference" "$target" \
    --answer-dir "$target/generations/short" --skip-prompt-profile "${prior[@]}"
echo "SECOND_SEARCH_QA_COMPLETE $cohort"
