#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
cohort="$1"
devices="${2:-3,7}"
base_panel="$out/reader/$cohort"
target="$out/reader/${cohort}_replay"
mode=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/reader/reader_lock.json")
if [[ "$mode" != qwen35b_short ]]; then
    echo 'Delta replay supports the frozen raw 35B short-answer policy'
    exit 2
fi

limit=$(python3 - "$out/reader/long_sample/results.json" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
if path.exists():
    scores=json.loads(path.read_text())["systems"]
    print(384 if scores["qwen35b_384"]["all"]["f1"] > scores["qwen35b_148"]["all"]["f1"] else 148)
else:
    print(148)
PY
)
earlier=()
case "$cohort" in
  matched) work="$sota/benchmark/full/work" ;;
  wide)
    work="$literature/official/work"
    earlier=(--previous "$previous/reader_capacity/official/fallback_predictions.jsonl")
    ;;
  *) echo 'Use matched or wide' >&2; exit 2 ;;
esac
repair=()
rankings="$out/retrieval/relation_$cohort/dev.relation_blend.17.jsonl"
if [[ -s "$rankings" ]]; then repair=(--retrieval "$rankings"); fi
python3 -m si650.frontier_replay plan "$work" "$base_panel" "$target" --doc-limit "$limit" "${repair[@]}"
await_primary() {
    local running="${SI650_FRONTIER_MAIN_PID:-}"
    until [[ -s "$base_panel/selected.predictions.jsonl" ]]; do
        if [[ -z "$running" ]] || ! kill -0 "$running" 2>/dev/null || [[ "$(ps -p "$running" -o stat=)" == Z* ]]; then
            echo "The primary $cohort answer replay did not complete" >&2
            exit 3
        fi
        sleep 5
    done
}
if [[ -s "$target/reader.inputs.jsonl" ]]; then
    replicas=("$devices")
    if [[ "$cohort" == wide ]]; then
        await_primary
        exec 8>"$out/reader/.frontier_generation.lock"
        flock 8
        replicas=("0,1" "2,3" "4,5" "6,7")
    fi
    export SI650_LLAMA_SLOT_CONTEXT=2560
    pids=()
    for i in "${!replicas[@]}"; do
        (
          if ! bash scripts/frontier_llama.sh "$work" "$target" "$out/models/qwen35b.json" \
               "$target/generations" "${replicas[$i]}" short "$i" "${#replicas[@]}" 4 "$limit"; then
              cp "$target/generations/logs/llama-$i.log" "$target/generations/logs/llama-$i-all-offloaded.log"
              SI650_LLAMA_GPU_LAYERS=36 bash scripts/frontier_llama.sh "$work" "$target" "$out/models/qwen35b.json" \
                   "$target/generations" "${replicas[$i]}" short "$i" "${#replicas[@]}" 4 "$limit"
          fi
        ) &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
fi
await_primary
python3 -m si650.frontier_replay grade "$work" "$base_panel" "$target" \
  --answer-dir "$target/generations/short" "${earlier[@]}"
echo "FRONTIER_DELTA_REPLAY_COMPLETE $cohort"
