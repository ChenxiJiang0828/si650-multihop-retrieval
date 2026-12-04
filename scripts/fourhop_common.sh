#!/usr/bin/env bash
# Caller starts in the experiment checkout and passes the evaluation cohort.
source scripts/sota_common.sh
cohort="$1"
previous="${SI650_FOURHOP_PREVIOUS:-$HOME/si650_evidence_sets_20261126_algorithm}/artifacts"
frontier="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts"
adaptive="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts/benchmark/full"
export SI650_FRONTIER_CACHE="${SI650_FOURHOP_CACHE:-/dev/shm/$USER/si650_fourhop}"
export SI650_LLAMA_SLOT_CONTEXT=2816 HF_HUB_OFFLINE=1
variant="${SI650_FOURHOP_VARIANT:-$cohort}"
scratch="$SI650_FRONTIER_CACHE/$variant"
target="$out/$variant"
reference="$SI650_FRONTIER_CACHE/$cohort/reference"
recent="$frontier/retrieval/second_$cohort"
packed="$scratch/packed"
data="$packed/outputs"
split=dev
scope=()
case "$cohort" in
    calibration) work="$revision/.runtime/work"; source="$literature"; archive="$dense_cache"
                 prior_routes="$adaptive/adaptive_retrieval/calibration"; split=tune ;;
    matched) source="$sota"; work="$source/work"; archive="$cache/benchmark/full"
             prior_routes="$frontier/retrieval/matched"; scope=(--scope "$source/scope.json") ;;
    wide) source="$literature/official"; work="$source/work"; archive="$dense_cache/official"
          prior_routes="$adaptive/adaptive_retrieval/official" ;;
    *) echo 'Use calibration, matched, or wide' >&2; exit 2 ;;
esac
before=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["chosen"])' "$previous/multibridge_lock.json")
alternative=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["chosen"])' "$previous/outcome_lock.json")
incumbent="$previous/multibridge_$cohort/$split.$before.17.jsonl"
alternate="$previous/outcome_$cohort/$split.$alternative.17.jsonl"
mkdir -p "$target" "$reference" "$data/logs"

