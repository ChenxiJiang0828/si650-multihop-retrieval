#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
IFS=, read -r -a gpu <<< "${2:-6,7}"

score_scope() {
  local work="$1" prior="$2" prior_cache="$3" previous_qwen="$4" target="$5" split="$6"
  shift 6
  if [[ ! -s "$target/${1}/$split.lit.retrieval.jsonl" || ! -s "$target/${!#}/$split.lit.retrieval.jsonl" ]]; then
    CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.article_retrieval retrieve "$work" "$prior_cache" \
      "$prior" "$target" --split "$split" --modes "$@"
  fi
  for arm in "$@"; do
    local scratch="$cache/article/${target##*/}/$arm"
    mkdir -p "$scratch"
    ln -sfn "$prior_cache/$split.qwen.npz" "$scratch/$split.qwen.npz"
    pack_pool "$work" "$scratch" "$target/$arm" "$prior" "$prior_cache" "$split" both
    qwen_pool "$work" "$scratch" "$target/$arm" "$split" "$work" "$prior" "$previous_qwen"
  done
  python3 -m si650.article_retrieval assess "$work" "$prior_cache" "$previous_qwen" "$target" --split "$split" --modes "$@"
}

case "${1:-calibrate}" in
  calibrate)
    score_scope "$revision/.runtime/work" "$literature" "$dense_cache" "$iterative/qwen_pair" \
      "$out/article/calibration" tune coarse linked
    ;;
  assess)
    selected=$(python3 - "$out/article/calibration/article_lock.json" <<'PY'
from pathlib import Path
import sys
from si650.data import read_json
print(read_json(Path(sys.argv[1]))["chosen"])
PY
    )
    if [[ "$selected" == reference ]]; then
      echo ARTICLE_REFERENCE_RETAINED
      exit 0
    fi
    scope=${3:-both}
    case "$scope" in
      assessment|official|both) ;;
      *) printf '%s\n' 'Use assessment, official, or both' >&2; exit 1 ;;
    esac
    if [[ "$scope" != official ]]; then
      score_scope "$revision/.runtime/work" "$literature" "$dense_cache" "$iterative/qwen_pair/assessment" \
        "$out/article/assessment" dev "$selected"
    fi
    if [[ "$scope" != assessment ]]; then
      score_scope "$literature/official/work" "$literature/official" "$dense_cache/official" "$iterative/qwen_pair/official" \
        "$out/article/official" dev "$selected"
    fi
    ;;
  *) printf '%s\n' 'Use calibrate or assess' >&2; exit 1 ;;
esac
echo ARTICLE_EXPERIMENT_COMPLETE
