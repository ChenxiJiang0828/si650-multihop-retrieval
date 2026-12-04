#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pairs="${1:-2,3:4,5:6,7}"
devices="${pairs//:/,}"
export SI650_TRACE_RETRIEVER_GPU="${devices%%,*}"
for cohort in matched wide; do
    if ! grep -qs "FOURHOP_TRACE_COMPLETE $cohort" "logs/trace-$cohort.log"; then
        bash scripts/fourhop_trace.sh "$cohort" "$pairs" >"logs/trace-$cohort.log" 2>&1
    fi
    if ! grep -qs "FOURHOP_RANK_COMPLETE $cohort" "logs/rank-$cohort.log"; then
        bash scripts/fourhop_rank.sh "$cohort" "$devices" >"logs/rank-$cohort.log" 2>&1
    fi
    if ! grep -qs "FOURHOP_QA_COMPLETE $cohort" "logs/answer-$cohort.log"; then
        bash scripts/fourhop_answer.sh "$cohort" "$pairs" >"logs/answer-$cohort.log" 2>&1
    fi
    source scripts/fourhop_common.sh "$cohort"
    selected=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["method"])' "$out/fourhop_lock.json")
    python3 -m si650.fourhop_audit "$work" "$reference" "$data" "$incumbent" "$target/$split.$selected.17.jsonl" \
      "$previous/multibridge_answer/$cohort/selected.predictions.jsonl" \
      "$target/qa/selected.predictions.jsonl" "$target/audit.json"
done
echo FOURHOP_OFFICIAL_COMPLETE

