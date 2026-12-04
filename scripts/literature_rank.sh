#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
work="$revision/.runtime/work"
out="$PWD/artifacts"
old="$revision/artifacts"
old_cache="$revision/.runtime/cache"
export HF_HOME=${HF_HOME:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a devices <<< "${2:-0,1,2,3}"
stage=${1:-all}
selected=$(python3 -c 'import json; print(json.load(open("artifacts/retrieval_lock.json"))["chosen"])')

wait_for() {
  local failed=0
  for pid in "$@"; do wait "$pid" || failed=1; done
  return "$failed"
}
if [[ "$stage" == all ]]; then
  python3 -m si650.literature_lists prepare "$work" "$cache" "$out" "$old" "$old_cache"
  pids=()
  for i in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.encode pairs "$work" "$cache" "$out" \
      --shard "$i" --shards "${#devices[@]}" --batch 128 > "$out/logs/pair-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_for "${pids[@]}"
  python3 -m si650.literature_lists pack "$work" "$cache" "$out" "$old" "$old_cache"
  echo LITERATURE_LISTS_COMPLETE
fi
if [[ "$stage" != evaluate ]]; then
  methods=(legacy)
  if [[ "$selected" != legacy ]]; then methods+=("$selected"); fi
  jobs=()
  for pool in "${methods[@]}"; do
    for arch in listwise context; do
      for seed in 17 29 43; do jobs+=("$pool:$arch:$seed"); done
    done
  done
  pids=()
  for lane in "${!devices[@]}"; do
    (
      for ((j=lane; j<${#jobs[@]}; j+=${#devices[@]})); do
        IFS=: read -r pool arch seed <<< "${jobs[$j]}"
        prior="$out/runs/$pool-$arch-$seed"
        if [[ -s "$prior/model.pt" && -s "$prior/profile.json" ]]; then continue; fi
        echo "Fitting $pool $arch seed $seed on GPU ${devices[$lane]}"
        CUDA_VISIBLE_DEVICES=${devices[$lane]} python3 -m si650.literature_rank train \
          "$work" "$cache" "$out" "$old" --method "$pool" --arch "$arch" --seed "$seed" \
          > "$out/logs/$pool-$arch-$seed.log" 2>&1
      done
    ) &
    pids+=("$!")
  done
  wait_for "${pids[@]}"
fi
CUDA_VISIBLE_DEVICES=${devices[0]} python3 -m si650.literature_rank evaluate "$work" "$cache" "$out" "$old" --split tune
CUDA_VISIBLE_DEVICES=${devices[0]} python3 -m si650.literature_rank evaluate "$work" "$cache" "$out" "$old" --split dev
echo LITERATURE_ASSESSMENT_COMPLETE
