#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_root=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
work="$PWD/.runtime/work"
out="$PWD/artifacts"
cache="$PWD/.runtime/cache"
export TMP_SI650="$PWD/.runtime"
export SI650_RUNTIME=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export PYTHONPATH="$SI650_RUNTIME"
export HF_HOME=${HF_HOME:-$source_root/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=${1:-all}
IFS=, read -r -a gpus <<< "${2:-0,1,2,3}"
mkdir -p "$cache" "$out/logs"
if [[ "$stage" != fit ]]; then
  python3 -m si650.experiment baseline "$work" "$out" > "$out/logs/baseline.log"
  python3 -m si650.experiment plan "$work" "$out" --role-pairs
  pids=()
  for shard in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$shard]} python3 -m si650.encode pairs "$work" "$cache" "$out" --shard "$shard" --shards "${#gpus[@]}" --batch 128 > "$out/logs/encode-revision-$shard.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  test "$failed" -eq 0
  python3 -m si650.rank package "$work" "$cache" "$out" --shards "${#gpus[@]}"
fi
echo REVISION_FEATURES_COMPLETE
bash scripts/experiment_voyager.sh fit "${2:-0,1,2,3}"
python3 -m si650.aggregate "$work" "$out" > "$out/logs/aggregate.log"
python3 -m si650.aggregate "$work" "$out" --token-audit > "$out/logs/token_audit.log"
CUDA_VISIBLE_DEVICES=${gpus[0]} python3 -m si650.revision_evaluate variants "$work" "$cache" "$out" > "$out/logs/same_scorer.log"
python3 -m si650.revision_evaluate cues "$work" "$cache" "$out" > "$out/logs/cues.log"
echo REVISION_FITS_COMPLETE
