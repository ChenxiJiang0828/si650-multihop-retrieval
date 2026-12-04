#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export TMP_SI650=${TMP_SI650:-$PWD/.runtime}
export HF_HOME=${HF_HOME:-$TMP_SI650/hf}
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_CACHE="$HF_HOME/hub"
work=$TMP_SI650/work
cache=$TMP_SI650/cache
out=artifacts
mkdir -p "$work" "$cache" "$out/logs"

gpu_list=${1:-0,1}
IFS=, read -r -a gpus <<< "$gpu_list"
manifest=()
if [[ -n ${SI650_MANIFEST:-} ]]; then
  manifest=(--manifest "$SI650_MANIFEST")
fi
python3 -m si650.data data/musique_v1.0.zip "$work" "${manifest[@]}"
cp "$work/"{inventory,manifest}.json "$out/"

python3 -m si650.retrieval "$work" "$out" dev --mode bm25 --workers 8 > "$out/logs/bm25.log" 2>&1 &
baseline=$!
python3 -m si650.encode fetch "$work" "$cache" "$out"
pids=()
for shard in "${!gpus[@]}"; do
  (
    CUDA_VISIBLE_DEVICES=${gpus[$shard]} python3 -m si650.encode dense-docs "$work" "$cache" "$out" --shard "$shard" --shards "${#gpus[@]}" --batch 128
  ) > "$out/logs/dense-docs-$shard.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
wait "$baseline"
test "$failed" -eq 0
CUDA_VISIBLE_DEVICES=${gpus[0]} python3 -m si650.encode dense-queries "$work" "$cache" "$out" --shards "${#gpus[@]}"
python3 -m si650.experiment baseline "$work" "$out"
python3 -m si650.retrieval "$work" "$out" tune --workers 10
python3 -m si650.experiment freeze "$work" "$out"
echo PREPARATION_COMPLETE
