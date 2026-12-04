#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
work="$revision/.runtime/work"
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts/reader_adaptation"
panel="$out/reader/sample"
target="$out/reader/thinking_sample"
long="$out/reader/long_sample/short"
epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$previous/reader_lock.json")

mkdir -p "$target/logs"
exec 8>"$out/reader/.frontier_generation.lock"
flock 8
export LLAMA_ARG_THINK_BUDGET=112 LLAMA_ARG_THINK=deepseek SI650_LLAMA_SLOT_CONTEXT=2560
replicas=("0,1" "2,4" "5,6")
pids=()
for i in "${!replicas[@]}"; do
    bash scripts/frontier_llama.sh "$work" "$panel" "$out/models/qwen35b.json" \
        "$target" "${replicas[$i]}" think "$i" "${#replicas[@]}" 4 384 \
        > "$target/logs/worker-$i.log" 2>&1 &
    pids+=("$!")
done
wait_workers "${pids[@]}"

python3 - "$panel" "$long" "$target" <<'PY'
from pathlib import Path
import sys
from si650.data import read_jsonl, write_jsonl
from si650.frontier_grade import predictions

panel, long, out = map(Path, sys.argv[1:])
direct = predictions(long)
mapping = read_jsonl(panel / "mapping.jsonl")
if set(direct) != set(range(len(mapping))):
    raise ValueError("Long-context reference does not cover the thinking panel")
write_jsonl(out / "short_reference.jsonl", ({"id": row["id"], "answer": direct[row["idx"]]["answer"]}
                                         for row in mapping))
PY
python3 -m si650.frontier_grade "$work" "$panel" "$previous/calibration/$epoch" "$target/results.json" \
    --indexed-reference --incumbent "$target/short_reference.jsonl" --candidate thinking "$target/think"
python3 - "$target" <<'PY'
from pathlib import Path
import sys
from si650.data import read_json, write_json

out = Path(sys.argv[1])
result = read_json(out / "results.json")
profiles = [read_json(path) for path in sorted((out / "think").glob("reader.profile.*.json"))]
count = sum(row["questions"] for row in profiles)
valid = sum(row["valid"] for row in profiles)
reasoning = sum(row["with_reasoning"] for row in profiles)
change = result["paired"]["thinking"]["all"]["f1"]
advance = valid / count >= .98 and reasoning / count >= .98 and change["delta"] >= .0125 and change["ci95"][0] > 0
write_json(out / "pilot_decision.json", {"advance": advance, "questions": count, "valid": valid,
                                        "with_reasoning": reasoning, "reasoning_budget": 112,
                                        "f1_change": change})
PY
echo FRONTIER_THINKING_PILOT_COMPLETE
