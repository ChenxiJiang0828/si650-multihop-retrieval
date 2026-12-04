#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
choice=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/multibridge_lock.json")
if [[ "$choice" == prior ]]; then echo MULTIBRIDGE_CALIBRATION_RETAINED_REFERENCE; exit 0; fi
python3 -m si650.multibridge_gate calibration "$revision/.runtime/work" "$dense_cache/tune.qwen.npz" \
   "$out/fits" "$out/planner_gate.json" --old "$previous/retrieval/second_calibration" --old-name second_100 \
   --new "$out/multibridge_calibration" --new-name "$choice"
for scope in matched wide; do
    bash scripts/multibridge_plan.sh "$scope" > "logs/multibridge-$scope-planning.log" 2>&1
    bash scripts/multibridge_rank.sh "$scope" > "logs/multibridge-$scope-ranking.log" 2>&1
    bash scripts/multibridge_answer.sh "$scope" > "logs/multibridge-$scope-answers.log" 2>&1
done
echo MULTIBRIDGE_OFFICIAL_COMPLETE
