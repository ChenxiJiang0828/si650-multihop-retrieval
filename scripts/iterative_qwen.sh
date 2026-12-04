#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
lit=${SI650_LITERATURE_ROOT:-$HOME/si650_evidence_sets_20261124_literature}/artifacts
source_cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
cache=${SI650_ITERATIVE_CACHE:-/tmp/$USER/si650_iterative}
out="$PWD/artifacts/qwen_pair"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME="$cache/qwen_pair/hf" HF_HUB_CACHE="$cache/qwen_pair/hf/hub"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a gpu <<< "${2:-4,5,6,7}"

replay() {
  local work="$1" packed="$2" records="$3" output="$4" split="$5"
  shift 5
  mkdir -p "$output/logs"
  if [[ "$output" != "$out" ]]; then ln -sfn "$out/model.json" "$output/model.json"; fi
  local args=("$work" "$packed" "$records" "$lit" "$output" "$output")
  local pids=() failed=0
  for i in "${!gpu[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.iterative_qwen score "${args[@]}" \
      --split "$split" --shard "$i" --shards "${#gpu[@]}" --batch 96 \
      > "$output/logs/$split-score-$i.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  test "$failed" -eq 0
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_qwen evaluate "${args[@]}" --split "$split" "$@"
}

case "${1:-calibrate}" in
  fetch)
    python3 -m si650.iterative_qwen fetch "$revision/.runtime/work" "$source_cache" "$lit" "$lit" "$out" "$out"
    ;;
  calibrate)
    replay "$revision/.runtime/work" "$source_cache" "$lit" "$out" tune
    python3 -m si650.iterative_qwen select "$revision/.runtime/work" "$source_cache" "$lit" "$lit" "$out" "$out"
    echo QWEN_PAIR_CALIBRATION_COMPLETE
    ;;
  assess)
    selected=$(python3 -c 'from pathlib import Path; from si650.data import read_json; print(read_json(Path("artifacts/qwen_pair/qwen_lock.json"))["chosen"])')
    if [[ "$selected" == reference ]]; then
      echo QWEN_PAIR_REFERENCE_RETAINED
      exit 0
    fi
    scope="${3:-both}"
    case "$scope" in
      both|assessment|official)
        if [[ "$scope" != official ]]; then
          replay "$revision/.runtime/work" "$source_cache" "$lit" "$out/assessment" dev --modes reference "$selected"
        fi
        if [[ "$scope" != assessment ]]; then
          replay "$lit/official/work" "$source_cache/official" "$lit/official" "$out/official" dev --modes reference "$selected"
        fi
        ;;
      reserve)
        replay "$cache/reserve-work" "$cache/reserve" "$PWD/artifacts/reserve" "$out/reserve" dev --modes reference "$selected"
        ;;
      *) printf 'Use both, assessment, official, or reserve\n' >&2; exit 1 ;;
    esac
    echo "QWEN_PAIR_FROZEN_REPLAYS_COMPLETE $scope"
    ;;
  *) printf 'Use fetch, calibrate, or assess\n' >&2; exit 1 ;;
esac
