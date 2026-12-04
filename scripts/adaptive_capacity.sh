#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
model_cache="${SI650_ADAPTIVE_PLANNER_HOME:-/dev/shm/$USER/si650_adaptive_planner}/hub"
work="$revision/.runtime/work"
reader="$out/reader_adaptation"
model="$out/adaptive_retrieval/planner_model.json"
cohort="${1:-sample}"
target="$out/reader_capacity/$cohort"
IFS=, read -ra gpu <<< "${2:-4,5,6,7}"
mkdir -p "$target/logs"
case "$cohort" in
  official)
    lock="$out/reader_capacity/calibration/capacity_lock.json"
    pick=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$lock")
    if [[ "$pick" != qwen4b ]]; then
      echo ADAPTED_SMALL_READER_SELECTED
      exit 0
    fi
    work="$literature/official/work"
    python3 -m si650.capacity_replay plan "$work" "$target" \
      --earlier "$sota/reader" --adaptation "$reader" --joint "$out/joint/official"
    ;;
  sample|calibration)
    python3 - "$sota/reader/format_calibration" "$reader" "$target" "$work" "$cohort" <<'PY'
from pathlib import Path
import sys
from si650.data import read_jsonl, write_jsonl

sample, reader, target, work = map(Path, sys.argv[1:5])
cohort = sys.argv[5]
labels = read_jsonl(work/"tune.labels.jsonl")
by_id = {r["id"]: i for i,r in enumerate(labels)}
full = read_jsonl(reader/"calibration/reader.inputs.jsonl")
if len(full) != len(labels):
    raise ValueError("Calibration records and labels differ")
indices = list(range(len(labels)))
if cohort == "sample":
    indices = [by_id[r["id"]] for r in read_jsonl(sample/"labels.jsonl")]
    expected = read_jsonl(sample/"flan/reader.inputs.jsonl")
    for record, i in zip(expected, indices, strict=True):
        assert record["question"] == full[i]["question"] and record["docs"] == full[i]["docs"]
write_jsonl(target/"reader.inputs.jsonl", ({**full[i], "idx": j} for j,i in enumerate(indices)))
write_jsonl(target/"mapping.jsonl", ({"idx": j, "previous": i, "id": labels[i]["id"]} for j,i in enumerate(indices)))
PY
    ;;
  *)
    echo 'Use sample, calibration, or official' >&2
    exit 1
    ;;
esac

export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
python3 -m si650.paper_reader fetch "$work" "$target" --model "$model" --hf-cache "$model_cache"
pids=()
for i in "${!gpu[@]}"; do
  CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.paper_reader answer "$work" "$target" \
    --model "$model" --hf-cache "$model_cache" --shard "$i" --shards "${#gpu[@]}" --batch 3 --style reasoned \
    > "$target/logs/answer-$i.log" 2>&1 &
  pids+=("$!")
done
wait_workers "${pids[@]}"

if [[ "$cohort" == official ]]; then
  python3 -m si650.capacity_replay grade "$work" "$target"
else
  python3 - "$reader" "$target" "$work" <<'PY'
from pathlib import Path
import sys
from si650.adapt_reader import grade
from si650.data import read_json, read_jsonl

reader, target, work = map(Path, sys.argv[1:])
mode = read_json(reader/"reader_lock.json")["chosen"]
maps = read_jsonl(target/"mapping.jsonl")
labels = read_jsonl(work/"tune.labels.jsonl")
inputs = read_jsonl(target/"reader.inputs.jsonl")
indices = [r["previous"] for r in maps]
subset = [labels[i] for i in indices]
assert [r["id"] for r in subset] == [r["id"] for r in maps]
grade(subset, inputs, {"original": (reader/"calibration"/mode, indices),
                     "qwen4b": (target, range(len(subset)))}, target/"results.json", target/"capacity_lock.json")
PY
fi
echo "ADAPTIVE_CAPACITY_COMPLETE $cohort"

