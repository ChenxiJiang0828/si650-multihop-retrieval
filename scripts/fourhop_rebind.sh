#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/fourhop_common.sh calibration
strict="$target"
saved="$scratch/trace"
export SI650_FOURHOP_VARIANT=calibration_rebound
export SI650_FOURHOP_BASE_VERIFIED="$scratch/verified"
export SI650_FOURHOP_BASE_QUESTION_SCORES="$data"
export SI650_FOURHOP_READER_REUSE="$strict/qa"
export SI650_FOURHOP_CALIBRATION_LOCK="$out/calibration_rebound/qa/variant_lock.json"
source scripts/fourhop_common.sh calibration
if [[ ! -s "$target/rank.json" ]]; then
    python3 -m si650.fourhop_trace verify "$work" "$saved"
    cp "$saved/trace.json" "$saved/slots.jsonl" "$target/"
    bash scripts/fourhop_rank.sh calibration "${1:-0,1,2,3,4,5,6,7}"
fi
if [[ ! -s "$target/qa/qa.results.json" ]]; then
    bash scripts/fourhop_answer.sh calibration "${2:-0,1:2,3:4,5:6,7}"
fi
python3 -m si650.fourhop_calibration select "$strict/qa" "$target/qa" "$out/fourhop_lock.json"

