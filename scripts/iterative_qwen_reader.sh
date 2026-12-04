#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
literature=${SI650_LITERATURE_ROOT:-$HOME/si650_evidence_sets_20261124_literature}
cache=${SI650_ITERATIVE_CACHE:-/tmp/$USER/si650_iterative}
run="$PWD/artifacts/qwen_pair"
work="$revision/.runtime/work"
out="$run/reader"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME=${SI650_PAIR_HF:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -ra gpu <<< "${1:-0,1,2,3}"
test -s "$run/assessment/dev_qwen_results.json"
ln -sfn "$run/assessment/dev.reference.17.jsonl" "$run/assessment/dev.both-reference.17.jsonl"
args=("$work" "$run/assessment" "$run/qwen_lock.json" "$out")
python3 -m si650.iterative_reader plan "${args[@]}" \
  --source-readers "$revision/artifacts" "$literature/artifacts/reader" "$PWD/artifacts/reader"
mkdir -p "$out/logs"
pids=()
for i in "${!gpu[@]}"; do
  CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.reader answer "$work" "$out" \
    --shard "$i" --shards "${#gpu[@]}" --batch 24 > "$out/logs/reader-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python3 -m si650.iterative_reader grade "${args[@]}"

HF_HOME="$cache/qwen_pair/hf" HF_HUB_CACHE="$cache/qwen_pair/hf/hub" CUDA_VISIBLE_DEVICES=${gpu[0]} \
  python3 - "$work" "$literature/artifacts" "$run" <<'PY'
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from si650.data import document_text, read_jsonl, write_json
from si650.experiment import align
from si650.iterative_qwen import QwenScores, INSTRUCTION
work, previous, run = map(Path, sys.argv[1:])
docs = [document_text(row) for row in read_jsonl(work / "corpus.jsonl")]
records = read_jsonl(previous / "dev.lit.candidates.jsonl")
queries = read_jsonl(work / "dev.queries.jsonl")
rows = align(queries, records)
sample = np.random.default_rng(1124).choice(len(rows), 36, replace=False)
scorer = QwenScores(run / "model.json")
elapsed = []
for i, index in enumerate(sample):
    query, row = rows[index]
    torch.cuda.synchronize()
    start = perf_counter()
    passages = [
        f"<Instruct>: {INSTRUCTION}\n<Query>: {query['question']}\n<Document>: {docs[d]}"
        for d in row["methods"]["both"]["pool"]
    ]
    scorer.score(passages, batch_size=96)
    torch.cuda.synchronize()
    if i >= 4:
        elapsed.append(1000 * (perf_counter()-start))
write_json(run / "qwen_pair_latency.json", {
    "queries": len(elapsed), "warmup": 4, "pairs_per_query": 60,
    "p50_ms": float(np.percentile(elapsed, 50)), "p95_ms": float(np.percentile(elapsed, 95)),
    "scope": "only the added per-query Qwen scoring, including formatting and tokenization",
    "device": torch.cuda.get_device_name(),
})
PY
echo QWEN_PAIR_READER_AND_COST_COMPLETE
