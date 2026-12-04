#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_root=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
work="$PWD/.runtime/work"
out="$PWD/artifacts"
cache="$PWD/.runtime/cache"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME=${HF_HOME:-$source_root/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$cache" "$out/logs"
python3 -m si650.paths retrieve "$work" "$out" --split tune --workers 12
python3 -m si650.paths freeze "$work" "$out"
selected=$(python3 -c 'import json; print(json.load(open("artifacts/frozen.json"))["variant"])')
python3 -m si650.paths retrieve "$work" "$out" --split dev --workers 10 &
dev_job=$!
python3 -m si650.paths retrieve "$work" "$out" --split train --workers 10 --only "$selected" &
train_job=$!
wait "$dev_job"
wait "$train_job"
python3 -m si650.paths score "$work" "$out" --split dev
echo REVISION_RETRIEVAL_COMPLETE
