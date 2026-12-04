#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
work="$revision/.runtime/work"
sample="$out/reader/sample"
cal="$out/reader/calibration"
lock="$out/reader/reader_lock.json"
epoch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' \
           "$previous/reader_adaptation/reader_lock.json")
reference="$previous/reader_adaptation/calibration/$epoch"

run_model() {
    local work_dir="$1" panel="$2" name="$3" style="$4"
    local model="$out/models/qwen35b.json" slots=8
    local result="$panel/$name"
    local replicas=("0,1,2" "4,5,6") pids=()
    if [[ "$name" == qwen8b ]]; then
        model="$out/models/qwen8b_gguf.json"
        replicas=(0 1 2 3 4 5 6 7)
    elif [[ -n "${SI650_FRONTIER_REPLICAS:-}" ]]; then
        IFS=: read -ra replicas <<< "$SI650_FRONTIER_REPLICAS"
        slots="${SI650_FRONTIER_SLOTS:-8}"
    elif [[ "$panel" == "$out/reader/wide" ]]; then
        replicas=("0,1" "2,4" "5,6")
        slots=4
    fi
    mkdir -p "$result/logs"
    for i in "${!replicas[@]}"; do
        bash scripts/frontier_llama.sh "$work_dir" "$panel" "$model" "$result" \
            "${replicas[$i]}" "$style" "$i" "${#replicas[@]}" "$slots" \
            > "$result/logs/worker-$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_workers "${pids[@]}"
}

selected_name() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$1"
}

case "${1:-calibrate}" in
  sample)
    bash scripts/frontier_llama.sh "$work" "$sample" "$out/models/qwen35b.json" \
      "$sample/qwen35b" 4,5,6 short,reasoned > "$sample/qwen35b.log" 2>&1 &
    large=$!
    bash scripts/frontier_llama.sh "$work" "$sample" "$out/models/qwen8b_gguf.json" \
      "$sample/qwen8b" 7 short,reasoned > "$sample/qwen8b.log" 2>&1 &
    wait_workers "$large" "$!"
    ;;
  calibrate)
    args=()
    for model in qwen8b qwen35b; do
        for form in short reasoned; do
            target="$sample/$model/$form"
            test -s "$target/reader.predictions.00.jsonl"
            args+=(--candidate "${model}_$form" "$target")
        done
    done
    python3 -m si650.frontier_grade "$work" "$sample" "$reference" "$sample/results.json" \
        --indexed-reference --former-qwen "$previous/reader_capacity/calibration" "${args[@]}"
    winner=$(python3 -c 'import json,sys; print(next(m for m in json.load(open(sys.argv[1]))["ranked"] if m.startswith("qwen")))' \
                "$sample/results.json")
    key="${winner%_grounded}"
    name="${key%%_*}"
    style="${key#*_}"
    printf 'Expanding calibration: %s\n' "$key"
    run_model "$work" "$cal" "$name" "$style"
    python3 -m si650.frontier_grade "$work" "$cal" "$reference" "$cal/results.json" \
        --indexed-reference --former-qwen "$previous/reader_capacity/calibration" \
        --candidate "$key" "$cal/$name/$style" --lock "$lock" --freeze
    echo FRONTIER_CALIBRATION_COMPLETE
    ;;
  length)
    test "$(selected_name "$lock")" = qwen35b_short
    long="$out/reader/long_sample"
    if [[ ! -s "$long/short/reader.profile.00.json" ]]; then
        SI650_LLAMA_SLOT_CONTEXT=2560 bash scripts/frontier_llama.sh "$work" "$sample" \
           "$out/models/qwen35b.json" "$long" 3,7 short 0 1 4 384
    fi
    python3 -m si650.frontier_grade "$work" "$sample" "$reference" "$long/results.json" \
        --indexed-reference --candidate qwen35b_148 "$sample/qwen35b/short" \
        --candidate qwen35b_384 "$long/short" --compare-to qwen35b_148
    ;;
  matched|wide)
    cohort="$1"
    mode=$(selected_name "$lock")
    key="${mode%_grounded}"
    name="${key%%_*}"
    style="${key#*_}"
    if [[ "$name" != qwen8b && "$name" != qwen35b ]]; then
        echo FRONTIER_INCUMBENT_RETAINED
        exit 0
    fi
    panel="$out/reader/$cohort"
    incumbent=()
    if [[ "$cohort" == matched ]]; then
        work="$sota/benchmark/full/work"
        reference="$panel/adapted"
        if [[ ! -s "$reference/reader.predictions.00.jsonl" ]]; then
            python3 -m si650.frontier_reader plan "$work" "$panel" \
                --retrieval "$out/retrieval/matched/dev.anchored_blend.17.jsonl"
            mkdir -p "$reference/logs"
            ln -sfn "$panel/reader.inputs.jsonl" "$reference/reader.inputs.jsonl"
            pids=()
            for i in 0 1 2 3; do
                CUDA_VISIBLE_DEVICES=$i python3 -m si650.adapt_reader answer \
                    "$work" "$panel" "$reference" --checkpoint "$previous/reader_adaptation/fitted/$epoch.pt" \
                    --batch 16 --shard "$i" --shards 4 > "$reference/logs/answer-$i.log" 2>&1 &
                pids+=("$!")
            done
            wait_workers "${pids[@]}"
        fi
    else
        work="$literature/official/work"
        reference="$previous/reader_capacity/official/reference"
        incumbent=(--incumbent "$previous/reader_capacity/official/fallback_predictions.jsonl")
    fi
    run_model "$work" "$panel" "$name" "$style"
    python3 -m si650.frontier_grade "$work" "$panel" "$reference" "$panel/results.json" \
        --split dev --candidate "$key" "$panel/$name/$style" --lock "$lock" "${incumbent[@]}"
    echo "FRONTIER_ASSESSMENT_COMPLETE $cohort"
    ;;
  *)
    echo 'Use sample, calibrate, length, matched, or wide' >&2
    exit 1
    ;;
esac

