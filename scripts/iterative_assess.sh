#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=${SI650_V1_ROOT:-$HOME/si650_evidence_sets_20261123}
revision=${SI650_REVISION_ROOT:-$HOME/si650_evidence_sets_20261124}
prior=${SI650_LITERATURE_ROOT:-$HOME/si650_evidence_sets_20261124_literature}/artifacts
source_cache=${SI650_LIT_CACHE:-/tmp/$USER/si650_literature}
cache=${SI650_ITERATIVE_CACHE:-/tmp/$USER/si650_iterative}
out="$PWD/artifacts"
work="$revision/.runtime/work"
export PYTHONPATH=${SI650_RUNTIME:-$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages}
export HF_HOME=${SI650_PAIR_HF:-$base/.runtime/hf}
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a gpu <<< "${2:-5,6,7}"
mkdir -p "$cache" "$out"

pack() {
  local inputs="$1" dest="$2" scratch="$3" dense="$4" reuse="$5" old_cache="$6" split="$7"
  shift 7
  mkdir -p "$scratch/reuse" "$dest/logs"
  ln -sfn "$old_cache/listwise_features.npz" "$scratch/reuse/features.npz"
  ln -sfn "$reuse/all_pair_plan.jsonl" "$scratch/reuse/feature_plan.jsonl"
  python3 - "$scratch/reuse/feature_profile.json" "$revision/artifacts/feature_profile.json" "$old_cache" <<'PY'
from pathlib import Path
import sys
from si650.data import read_json, write_json
receipt, reference, cache = map(Path, sys.argv[1:])
write_json(receipt, read_json(reference) + [read_json(p) for p in sorted(cache.glob("pairs.*.json"))])
PY
  if [[ "$scratch" != "$dense" ]]; then
    for file in "$dense"/qwen.docs.*.npz; do ln -sfn "$file" "$scratch/"; done
    ln -sfn "$dense/$split.qwen.npz" "$scratch/$split.qwen.npz"
  fi
  python3 -m si650.literature_lists prepare "$inputs" "$scratch" "$dest" "$scratch/reuse" "$scratch/reuse" \
    --splits "$split" --methods "$@"
  local pids=() failed=0
  for i in "${!gpu[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.encode pairs "$inputs" "$scratch" "$dest" \
      --shard "$i" --shards "${#gpu[@]}" --batch 128 > "$dest/logs/pair-$i.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  test "$failed" -eq 0
  python3 -m si650.literature_lists pack "$inputs" "$scratch" "$dest" "$scratch/reuse" "$scratch/reuse" \
    --splits "$split" --methods "$@" --no-verify-legacy
}

calibrate() {
  local results="$out/multi"
  mapfile -t pools < <(python3 - "$results/tune_history_results.json" <<'PY'
import sys
from pathlib import Path
from si650.data import read_json
states = read_json(Path(sys.argv[1]))["systems"]
minimum = states["both"]["all"]["pool_complete"]
for key, report in states.items():
    if report["all"]["pool_complete"] >= minimum:
        print(key)
PY
  )
  test "${pools[0]}" = both
  local head
  head=$(python3 -c 'import sys; from pathlib import Path; from si650.data import read_json; print(read_json(Path(sys.argv[1]))["chosen"])' \
    "$out/refit/set_lock.json")
  local variants=()
  for pool in "${pools[@]}"; do
    variants+=("$pool:reference")
    if [[ "$head" != reference ]]; then variants+=("$pool:$head"); fi
  done
  pack "$work" "$results" "$cache/mix" "$source_cache" "$prior" "$source_cache" tune "${pools[@]}"
  local args=("$work" "$cache/mix" "$results" "$prior" "$out/refit" "$results")
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_mix evaluate "${args[@]}" --variants "${variants[@]}"
  python3 -m si650.iterative_mix select "${args[@]}"
  echo ITERATIVE_CONFIGURATION_LOCKED
}

expand_selected_pool() {
  local inputs="$1" inputs_cache="$2" old="$3" dest="$4" scratch="$5"
  case "$selected_pool" in
    trained_three)
      CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_retrieval search \
        "$inputs" "$scratch" "$inputs_cache" "$old" "$out/history" --split dev --variants trained_three
      ;;
    latent)
      CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_multi search \
        "$inputs" "$inputs_cache" "$old" "$out/multi" "$scratch" --split dev
      ;;
    *) printf 'Unsupported expansion pool %s\n' "$selected_pool" >&2; exit 1 ;;
  esac
  python3 -m si650.iterative_retrieval rebuild "$inputs" "$scratch" "$inputs_cache" "$old" "$dest" \
    --split dev --variants both "$selected_pool"
}

replay() {
  local inputs="$1" old="$2" old_cache="$3" tag="$4"
  local dest="$out/$tag" scratch="$cache/$tag" records="$old" packed="$old_cache"
  mkdir -p "$dest" "$scratch"
  if [[ "$selected_pool" != both ]]; then
    expand_selected_pool "$inputs" "$old_cache" "$old" "$dest" "$scratch"
    pack "$inputs" "$dest" "$scratch" "$old_cache" "$old" "$old_cache" dev both "$selected_pool"
    records="$dest"
    packed="$scratch"
  fi
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_mix evaluate \
    "$inputs" "$packed" "$records" "$prior" "$out/refit" "$dest" --split dev --variants "${systems[@]}"
}

new_reserve() {
  local dest="$out/reserve" scratch="$cache/reserve" inputs="$cache/reserve-work" legacy="$out/reserve/initial"
  mkdir -p "$dest" "$scratch" "$inputs" "$legacy"
  python3 -m si650.data "$base/data/musique_v1.0.zip" "$inputs" --manifest "$out/reserve_split.json"
  cmp "$inputs/corpus.jsonl" "$work/corpus.jsonl"
  ln -sfn "$revision/artifacts/frozen.json" "$legacy/frozen.json"
  for file in "$source_cache"/qwen.docs.*.npz; do ln -sfn "$file" "$scratch/"; done
  python3 - "$inputs" "$legacy" <<'PY'
from pathlib import Path
import sys
from time import perf_counter
from si650.data import read_jsonl, write_jsonl
from si650.paths import PathRetriever, query_weights
work, old = map(Path, sys.argv[1:])
index = PathRetriever(read_jsonl(work / "corpus.jsonl"))
def search(row):
    start = perf_counter()
    order = index.bm25.rank(query_weights(row["question"]))
    return {"id": row["id"], "bm25": order, "bm25_ms": 1000 * (perf_counter()-start)}
write_jsonl(old / "dev.all.retrieval.jsonl", map(search, read_jsonl(work / "dev.queries.jsonl")))
PY
  HF_HOME="$source_cache/hf" HF_HUB_CACHE="$source_cache/hf/hub" CUDA_VISIBLE_DEVICES=${gpu[0]} \
    python3 -m si650.literature_embed queries "$inputs" "$scratch" "$prior" --splits dev
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.bridge_retriever \
    "$inputs" "$scratch" "$prior" "$legacy" --reload --splits dev
  python3 -m si650.literature_retrieval retrieve "$inputs" "$scratch" "$dest" "$legacy" --split dev --methods both
  local pools=(both)
  if [[ "$selected_pool" != both ]]; then
    expand_selected_pool "$inputs" "$scratch" "$dest" "$dest" "$scratch"
    pools+=("$selected_pool")
  fi
  pack "$inputs" "$dest" "$scratch" "$scratch" "$prior" "$source_cache" dev "${pools[@]}"
  CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.iterative_mix evaluate \
    "$inputs" "$scratch" "$dest" "$prior" "$out/refit" "$dest" --split dev --variants "${systems[@]}"
}

case "${1:-calibrate}" in
  calibrate) calibrate ;;
  assess)
    selected=$(python3 -c 'from pathlib import Path; from si650.data import read_json; print(read_json(Path("artifacts/multi/configuration_lock.json"))["chosen"])')
    selected_pool=${selected%%:*}
    systems=(both:reference)
    if [[ "$selected" != both:reference ]]; then systems+=("$selected"); fi
    replay "$work" "$prior" "$source_cache" assessment
    replay "$prior/official/work" "$prior/official" "$source_cache/official" official
    new_reserve
    echo ITERATIVE_LOCKED_ASSESSMENTS_COMPLETE
    ;;
  *) printf 'Use calibrate or assess\n' >&2; exit 1 ;;
esac
