#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export TMP_SI650=${TMP_SI650:-$PWD/.runtime}
export HF_HOME=${HF_HOME:-$TMP_SI650/hf}
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$TMP_SI650/work
cache=$TMP_SI650/cache
out=artifacts
mkdir -p "$out/logs"

stage=${1:-all}
IFS=, read -r -a gpus <<< "${2:-0,1,2,3}"
if [[ "$stage" == "fresh" ]]; then
  python3 -m si650.retrieval "$work" "$out" tune --workers 10
  python3 -m si650.experiment freeze "$work" "$out"
  stage=all
fi
test -s "$out/frozen.json"

wait_group() {
  local failure=0
  local pid
  for pid in "$@"; do wait "$pid" || failure=1; done
  return "$failure"
}

features() {
  local split shard
  local pids=()
  for split in train dev; do
    python3 -m si650.retrieval "$work" "$out" "$split" --workers 8 --frozen "$out/frozen.json" > "$out/logs/retrieve-$split.log" 2>&1 &
    pids+=("$!")
  done
  wait_group "${pids[@]}"
  python3 -m si650.experiment plan "$work" "$out"
  pids=()
  for shard in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$shard]} python3 -m si650.encode pairs "$work" "$cache" "$out" --shards "${#gpus[@]}" --shard "$shard" --batch 128 > "$out/logs/encode-pairs-$shard.log" 2>&1 &
    pids+=("$!")
  done
  wait_group "${pids[@]}"
  python3 -m si650.rank package "$work" "$cache" "$out" --shards "${#gpus[@]}"
  echo FEATURES_COMPLETE
}

fit() {
  local jobs=() cohort cell seed j lane job
  CUDA_VISIBLE_DEVICES=${gpus[0]} python3 -m si650.rank train "$work" "$cache" "$out" --cell D --epochs 1 --smoke > "$out/logs/smoke-D.log" 2>&1
  CUDA_VISIBLE_DEVICES=${gpus[0]} python3 -m si650.rank train "$work" "$cache" "$out" --cell A --epochs 1 --smoke > "$out/logs/smoke-A.log" 2>&1
  for seed in 17 29 43; do
    for cell in A B C D; do jobs+=("full:$cell:$seed"); done
  done
  for seed in 17 29 43; do
    for cohort in short matched; do jobs+=("$cohort:D:$seed"); done
  done
  local pids=()
  for lane in "${!gpus[@]}"; do
    (
      for ((j=lane; j<${#jobs[@]}; j+=${#gpus[@]})); do
        job=${jobs[$j]}
        IFS=: read -r cohort cell seed <<< "$job"
        run="$out/runs/$cohort-$cell-$seed"
        if [[ -s "$run/profile.json" && -s "$run/model.pt" && -s "$run/predictions.jsonl" ]]; then continue; fi
        echo "Fitting $cohort $cell seed $seed on GPU ${gpus[$lane]}" 
        CUDA_VISIBLE_DEVICES=${gpus[$lane]} python3 -m si650.rank train "$work" "$cache" "$out" --cell "$cell" --seed "$seed" --cohort "$cohort" > "$out/logs/$cohort-$cell-$seed.log" 2>&1
      done
    ) &
    pids+=("$!")
  done
  wait_group "${pids[@]}"
  echo FITS_COMPLETE
}

case "$stage" in
  features) features ;;
  fit) fit ;;
  all) features; fit ;;
  *) echo "Expected features, fit, or all" >&2; exit 2 ;;
esac
