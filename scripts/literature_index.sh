#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
export HF_HOME=${SI650_EMBEDDING_HF:-$cache/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
work="$revision/.runtime/work"
out="$PWD/artifacts"
mkdir -p "$cache" "$out/logs"
IFS=, read -r -a devices <<< "${1:-0,1,2,3}"
python3 -m si650.literature_embed fetch "$work" "$cache" "$out"
pids=()
for i in "${!devices[@]}"; do
  CUDA_VISIBLE_DEVICES=${devices[$i]} python3 -m si650.literature_embed docs "$work" "$cache" "$out" \
    --shard "$i" --shards "${#devices[@]}" --batch 80 > "$out/logs/qwen-docs-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
CUDA_VISIBLE_DEVICES=${devices[0]} python3 -m si650.literature_embed queries "$work" "$cache" "$out"
echo LITERATURE_INDEX_COMPLETE
