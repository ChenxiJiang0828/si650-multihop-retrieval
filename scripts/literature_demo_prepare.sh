#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/demo_prepare.sh "${1:-data/musique_v1.0.zip}"
cache="$PWD/.runtime/literature"
work="$PWD/.runtime/work"
run="$PWD/demo/literature"
export HF_HOME="$cache/hf" HF_HUB_CACHE="$cache/hf/hub"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$cache"
python3 -m si650.literature_embed fetch "$work" "$cache" "$run"
python3 -m si650.literature_embed docs "$work" "$cache" "$run" --batch 80
printf '%s\n' 'MiniLM and Qwen indexes are ready for literature search.'
