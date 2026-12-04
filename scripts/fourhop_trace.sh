#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/fourhop_common.sh "$1"
if [[ ! -s "$reference/$split.multibridge_routes.jsonl" ]]; then
    CUDA_VISIBLE_DEVICES="${SI650_TRACE_RETRIEVER_GPU:-0}" python3 -m si650.multibridge_retrieve \
      "$work" "$recent" "$previous/outcome_$cohort" "$previous/multibridge_$cohort/actions.jsonl" \
      "$dense_cache" "$literature" "$reference" --mode "$alternative" --split "$split" "${scope[@]}"
fi
pinned=()
if [[ "$cohort" != calibration ]]; then
    python3 -m si650.fourhop_rank manifest "$work" "$archive/$split.qwen.npz" "$previous/fits" \
      "$target/trace_selected.jsonl" --split "$split" --lock "$out/fourhop_lock.json"
    pinned=(--sample "$target/trace_selected.jsonl")
fi
plan="$scratch/trace"
python3 -m si650.fourhop_trace prepare "$work" "$plan" --split "$split" --retrieved "$incumbent" \
  --routes "$reference/$split.multibridge_routes.jsonl" --earlier "$prior_routes/$split.adaptive_routes.jsonl" \
  --recent "$recent/$split.adaptive_routes.jsonl" --alternate "$alternate" "${pinned[@]}"
if [[ -s "$plan/reader.inputs.jsonl" ]]; then
    IFS=: read -ra pairs <<< "${2:-0,1:2,3:4,5:6,7}"
    export SI650_STRIPED_READER=1
    mkdir -p "$plan/generations/logs"
    pids=()
    for i in "${!pairs[@]}"; do
        bash scripts/frontier_llama.sh "$work" "$plan" "$out/models/qwen35b.json" "$plan/generations" \
          "${pairs[$i]}" trace "$i" "${#pairs[@]}" 4 180 >"$plan/generations/logs/worker-$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
fi
citations=()
if [[ "$cohort" == calibration ]]; then
    policy="${SI650_FOURHOP_CITATIONS:-rebound}"
else
    policy=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("citation_policy", "rebound"))' "$out/fourhop_lock.json")
fi
if [[ "$policy" == strict ]]; then citations=(--strict-citations); fi
python3 -m si650.fourhop_trace verify "$work" "$plan" "${citations[@]}"
cp "$plan/trace.json" "$plan/slots.jsonl" "$target/"
echo "FOURHOP_TRACE_COMPLETE $cohort"

