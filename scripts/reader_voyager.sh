#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMP_SI650=${TMP_SI650:-$PWD/.runtime}
export HF_HOME=${HF_HOME:-$TMP_SI650/hf}
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$TMP_SI650/work
out=artifacts
IFS=, read -r -a gpus <<< "${1:-4,5,6,7}"
gold=()
if [[ "${SI650_GOLD_READER:-0}" == 1 ]]; then gold=(--gold-reference); fi
python3 -m si650.reader plan "$work" "$out" "${gold[@]}"
ids=()
for shard in "${!gpus[@]}"; do
  existing="$out/reader.predictions.$(printf '%02d' "$shard").jsonl"
  if [[ -s "$existing" && "${SI650_REUSE_READER:-0}" == 1 ]]; then continue; fi
  CUDA_VISIBLE_DEVICES=${gpus[$shard]} python3 -m si650.reader answer "$work" "$out" --shard "$shard" --shards "${#gpus[@]}" > "$out/logs/reader-$shard.log" 2>&1 &
  ids+=("$!")
done
failed=0
for pid in "${ids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python3 -m si650.reader grade "$work" "$out" --shards "${#gpus[@]}"
echo READER_COMPLETE
