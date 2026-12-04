#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_root=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
work="$PWD/.runtime/work"
out="$PWD/artifacts"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME=${HF_HOME:-$source_root/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$work" "$out/logs"
archive="$source_root/data/musique_v1.0.zip"
python3 -m si650.revision_split "$archive" "$out/revision_split.json"
python3 -m si650.data "$archive" "$work" --manifest "$out/revision_split.json"
cp "$work/inventory.json" "$out/"
CUDA_VISIBLE_DEVICES=${1:-0} python3 -m si650.encode dense-queries "$work" "$source_root/.runtime/cache" "$out" --shards 2
echo REVISION_DATA_COMPLETE
