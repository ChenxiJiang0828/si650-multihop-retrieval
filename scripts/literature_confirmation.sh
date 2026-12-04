#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
shared_cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
run="$PWD/artifacts"
out="$run/official"
work="$out/work"
legacy_rankings="$out/legacy_rankings"
cache="$shared_cache/official"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a devices <<< "${1:-0,1,2,3}"

mkdir -p "$work" "$legacy_rankings" "$cache" "$out/logs"
cmp "$base/.runtime/work/corpus.jsonl" "$revision/.runtime/work/corpus.jsonl"
python3 - "$base/.runtime/work" "$revision/.runtime/work" <<'PY'
from pathlib import Path
import sys
from si650.data import read_jsonl
from si650.experiment import align
base, revision = map(Path, sys.argv[1:])
old, new = read_jsonl(base / "dev.queries.jsonl"), read_jsonl(revision / "official_dev.queries.jsonl")
assert all(a["question"] == b["question"] for a, b in align(old, new))
assert not set(q["id"] for q in new).intersection(
    q["id"] for split in ("train", "tune", "dev") for q in read_jsonl(revision / f"{split}.queries.jsonl"))
PY
ln -sfn "$revision/.runtime/work/corpus.jsonl" "$work/corpus.jsonl"
ln -sfn "$revision/.runtime/work/official_dev.queries.jsonl" "$work/dev.queries.jsonl"
ln -sfn "$revision/.runtime/work/official_dev.labels.jsonl" "$work/dev.labels.jsonl"
ln -sfn "$base/artifacts/dev.dense.npz" "$legacy_rankings/dev.dense.npz"
ln -sfn "$revision/artifacts/frozen.json" "$legacy_rankings/frozen.json"
for file in retrieval_lock.json system_lock.json runs; do
  ln -sfn "$run/$file" "$out/$file"
done
for file in "$shared_cache"/qwen.docs.*.npz; do ln -sfn "$file" "$cache/"; done

legacy=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["variant"])' "$legacy_rankings/frozen.json")
selected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$out/retrieval_lock.json")
methods=(legacy)
if [[ "$selected" != legacy ]]; then methods+=("$selected"); fi
python3 -m si650.paths retrieve "$work" "$legacy_rankings" --split dev --only "$legacy" --workers 8
HF_HOME="${SI650_EMBEDDING_HF:-$shared_cache/hf}" CUDA_VISIBLE_DEVICES=${devices[0]} \
  python3 -m si650.literature_embed queries "$work" "$cache" "$run" --splits dev
CUDA_VISIBLE_DEVICES=${devices[0]} \
  python3 -m si650.bridge_retriever "$work" "$cache" "$run" "$legacy_rankings" --reload --splits dev
python3 -m si650.literature_retrieval retrieve "$work" "$cache" "$out" "$legacy_rankings" \
  --split dev --methods "${methods[@]}" --workers 8

export HF_HOME=${SI650_PAIR_HF:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
previous="$base/artifacts"
old_cache="$base/.runtime/cache"
python3 -m si650.literature_lists prepare "$work" "$cache" "$out" "$previous" "$old_cache" --splits dev
pids=()
for i in "${!devices[@]}"; do
  CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.encode pairs "$work" "$cache" "$out" \
    --shard "$i" --shards "${#devices[@]}" --batch 128 > "$out/logs/pair-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python3 -m si650.literature_lists pack "$work" "$cache" "$out" "$previous" "$old_cache" \
  --splits dev --no-verify-legacy
CUDA_VISIBLE_DEVICES=${devices[0]} python3 -m si650.literature_rank evaluate "$work" "$cache" "$out" \
  "$revision/artifacts" --split dev --no-verify-baseline
echo LITERATURE_OFFICIAL_EVALUATION_COMPLETE
