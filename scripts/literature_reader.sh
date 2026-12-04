#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
work="$revision/.runtime/work"
old="$revision/artifacts"
out="$PWD/artifacts"
reader="$out/reader"
export HF_HOME=${HF_HOME:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a devices <<< "${1:-4,5,6,7}"
mkdir -p "$reader"
python3 -m si650.literature_reader plan "$work" "$out" "$old" "$reader"
n=$(wc -l < "$reader/reader.inputs.jsonl")
shards=${#devices[@]}
if (( n < shards )); then shards="$n"; fi
pids=()
for ((i=0; i<shards; i++)); do
  CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.reader answer "$work" "$reader" \
    --shard "$i" --shards "$shards" > "$out/logs/reader-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python3 -m si650.literature_reader grade "$work" "$out" "$old" "$reader"
echo LITERATURE_READER_COMPLETE
