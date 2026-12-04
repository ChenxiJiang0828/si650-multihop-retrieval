#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

archive=${1:-data/musique_v1.0.zip}
export HF_HOME=${HF_HOME:-$PWD/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
expected=98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd
actual=$(python3 -c 'from pathlib import Path; from si650.data import sha256; import sys; print(sha256(Path(sys.argv[1])))' "$archive")
if [[ "$actual" != "$expected" ]]; then
  printf '%s\n' 'The archive SHA-256 differs from the pinned MuSiQue v1.0 release.' >&2
  exit 1
fi
work=.runtime/work
cache=.runtime/cache
mkdir -p "$work" "$cache"
python3 -m si650.data "$archive" "$work" --manifest demo/revision_split.json
python3 -m si650.encode fetch "$work" "$cache" demo \
  --models sentence-transformers/all-MiniLM-L6-v2 cross-encoder/ms-marco-MiniLM-L6-v2
python3 -m si650.encode dense-docs "$work" "$cache" demo --shard 0 --shards 1 --batch 128
printf '%s\n' 'Corpus and dense index ready for interactive search.'
