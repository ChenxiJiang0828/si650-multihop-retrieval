#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
work="$revision/.runtime/work"
panel="$out/reader/sample"
target="$out/reader/cited_sample"
epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
    "$previous/reader_adaptation/reader_lock.json")
mkdir -p "$target/logs"
export SI650_LLAMA_SLOT_CONTEXT=2560
devices=(4,5 6,7)
pids=()
for i in "${!devices[@]}"; do
  bash scripts/frontier_llama.sh "$work" "$panel" "$out/models/qwen35b.json" "$target" \
    "${devices[$i]}" cite "$i" "${#devices[@]}" 4 384 > "$target/logs/worker-$i.log" 2>&1 &
  pids+=("$!")
done
wait_workers "${pids[@]}"
python3 -m si650.frontier_grade "$work" "$panel" "$previous/reader_adaptation/calibration/$epoch" \
  "$target/results.json" --indexed-reference --compare-to baseline \
  --candidate baseline "$out/reader/long_sample/short" --candidate cited "$target/cite"
python3 - "$work" "$panel" "$target" <<'PY'
from pathlib import Path
from statistics import mean
import sys
from si650.data import read_json, read_jsonl, write_json
from si650.frontier_grade import predictions
work, panel, target = map(Path,sys.argv[1:])
labels = {r["id"]:set(r["gold"]) for r in read_jsonl(work/"tune.labels.jsonl")}
a = predictions(target/"cite")
picks, available, chance, completion = [], [], [], []
for row,ref in zip(read_jsonl(panel/"reader.inputs.jsonl"),read_jsonl(panel/"mapping.jsonl"),strict=True):
    marks=set(a[row["idx"]]["support"])
    if any(i not in range(1,6) for i in marks):
        raise ValueError("Cited passage position outside the context")
    got={row["docs"][i-1] for i in marks}
    gold=labels[ref["id"]]
    if got:
        picks.append(len(gold&got)/len(got))
        chance.append(len(gold&set(row["docs"]))/len(row["docs"]))
    if gold.intersection(row["docs"]):
        available.append(len(gold&got)/len(gold&set(row["docs"])))
    completion.append(gold.issubset(got))
f1=read_json(target/"results.json")["paired"]["cited"]["all"]["f1"]
coverage={"questions":len(completion),"valid":sum(r["valid"] for r in a.values()),
          "questions_with_citations":len(picks),"mean_precision":mean(picks),"random_expected_precision":mean(chance),
          "recall_of_available_gold":mean(available),"all_gold_cited":mean(completion),
          "mean_generation_tokens":mean(r["output_tokens"] for r in a.values()),
          "advance":f1["delta"]>=.01 and f1["ci95"][0]>0}
write_json(target/"citations.json",coverage)
print(coverage,flush=True)
PY
echo CITATION_PILOT_COMPLETE
