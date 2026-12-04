#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
work="$revision/.runtime/work"
out="$PWD/artifacts"
old="$revision/artifacts"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=${1:-0} python3 -m si650.bridge_retriever "$work" "$cache" "$out" "$old"
python3 -m si650.literature_retrieval retrieve "$work" "$cache" "$out" "$old" --split tune --workers 10
python3 -m si650.literature_retrieval calibrate "$work" "$cache" "$out" "$old"
chosen=$(python3 -c 'import json; print(json.load(open("artifacts/retrieval_lock.json"))["chosen"])')
methods=(legacy)
if [[ "$chosen" != legacy ]]; then methods+=("$chosen"); fi
python3 -m si650.literature_retrieval retrieve "$work" "$cache" "$out" "$old" --split train --methods "${methods[@]}" --workers 10 &
one=$!
python3 -m si650.literature_retrieval retrieve "$work" "$cache" "$out" "$old" --split dev --workers 8 &
two=$!
wait "$one"
wait "$two"
echo LITERATURE_RETRIEVAL_COMPLETE
