#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
cohort="${1:-calibration}"
target="$out/reader/backoff_$cohort"
split=tune
mkdir -p "$target"
export SI650_LLAMA_SLOT_CONTEXT=2560
IFS=: read -ra devices <<< "${2:-4,5:6,7}"

run_reader() {
    local panel="$1" model="$2" result="$3" pids=()
    mkdir -p "$result/logs"
    for i in "${!devices[@]}"; do
      bash scripts/frontier_llama.sh "$work" "$panel" "$out/models/$model.json" "$result" \
        "${devices[$i]}" short "$i" "${#devices[@]}" 4 384 > "$result/logs/worker-$i.log" 2>&1 &
      pids+=("$!")
    done
    wait_workers "${pids[@]}"
}

if [[ "$cohort" == calibration ]]; then
    work="$revision/.runtime/work"
    panel="$target/panel"
    python3 - "$out/reader" "$target" <<'PY'
from pathlib import Path
import sys
from si650.data import read_jsonl, write_jsonl
start, out = map(Path, sys.argv[1:])
pilot = {r["id"] for r in read_jsonl(start / "sample" / "mapping.jsonl")}
rows = read_jsonl(start / "calibration" / "mapping.jsonl")
write_jsonl(out / "holdout.jsonl", (r for r in rows if r["id"] not in pilot))
PY
    python3 -m si650.frontier_reader plan "$work" "$panel" --split tune \
      --source-plan "$out/reader/calibration/reader.inputs.jsonl" --sample "$target/holdout.jsonl"
    primary="$target/baseline/short"
else
    split=dev
    base="$out/reader/${cohort}_replay/selected.predictions.jsonl"
    retrieval="$out/retrieval/relation_$cohort/dev.relation_blend.17.jsonl"
    case "$cohort" in
       matched) work="$sota/benchmark/full/work" ;;
       wide) work="$literature/official/work" ;;
       *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
    esac
    if [[ -n "${SI650_BACKOFF_ON_SECOND:-}" ]]; then
        mode=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
            "$out/retrieval/second_calibration/continuation_lock.json")
        retrieval="$out/retrieval/second_$cohort/dev.$mode.17.jsonl"
        base="$out/reader/second_$cohort/selected.predictions.jsonl"
    fi
    panel="$target/panel"
    python3 -m si650.frontier_reader plan "$work" "$panel" --retrieval "$retrieval"
    primary="$base"
fi
exec 8>"$out/reader/.upgrade_generation.lock"
flock 8
if [[ "$split" == tune ]]; then
    run_reader "$panel" qwen35b "$target/baseline"
fi
python3 -m si650.evidence_backoff plan "$work" "$panel" "$target" --primary "$primary" --split "$split"
if [[ -s "$target/requests/reader.inputs.jsonl" ]]; then
    run_reader "$target/requests" qwen38 "$target/generations"
fi
python3 -m si650.evidence_backoff grade "$work" "$panel" "$target" --split "$split"
echo "EVIDENCE_BACKOFF_COMPLETE $cohort"
