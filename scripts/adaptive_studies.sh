#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
stage="${1:-reader-calibrate}"
devices="${2:-0,1,2,3}"
IFS=, read -r -a gpu <<< "$devices"
cohort="${3:-calibration}"
fit="$out/reader_adaptation/fitted"
reader="$out/reader_adaptation"
repair="$out/adaptive_retrieval"
model_cache="${SI650_ADAPTIVE_PLANNER_HOME:-/dev/shm/$USER/si650_adaptive_planner}/hub"
scratch="${SI650_ADAPTIVE_SCRATCH:-/dev/shm/$USER/si650_adaptive}"
training_work="$revision/.runtime/work"

chosen() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"])' "$1"
}

score_reader() {
  local work="$1" panel="$2" directory="$3" checkpoint="$4"
  local pids=() args=()
  if [[ -n "$checkpoint" ]]; then args=(--checkpoint "$checkpoint"); fi
  mkdir -p "$directory/logs"
  ln -sfn "$panel/reader.inputs.jsonl" "$directory/reader.inputs.jsonl"
  for i in "${!gpu[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.adapt_reader answer \
      "$work" "$panel" "$directory" "${args[@]}" --shard "$i" --shards "${#gpu[@]}" --batch 16 \
      > "$directory/logs/answer-$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_workers "${pids[@]}"
}

case "$stage" in
  reader-fit)
    CUDA_VISIBLE_DEVICES="$devices" NCCL_P2P_DISABLE=1 python3 -m torch.distributed.run --standalone --nproc_per_node="${#gpu[@]}" \
      -m si650.adapt_reader train "$training_work" "$literature" "$fit" --epochs 2 --micro 2
    echo ADAPTED_READER_FIT_COMPLETE
    ;;
  reader-calibrate)
    test -s "$fit/epoch-2.pt"
    target="$reader/calibration"
    python3 -m si650.adapt_reader plan "$training_work" "$iterative/qwen_pair" "$target"
    score_reader "$training_work" "$target" "$target/original" ""
    for mode in epoch-1 epoch-2; do
      score_reader "$training_work" "$target" "$target/$mode" "$fit/$mode.pt"
    done
    python3 -m si650.adapt_reader grade "$training_work" "$target" "$target" --lock "$reader/reader_lock.json"
    echo ADAPTED_READER_CALIBRATION_COMPLETE
    ;;
  reader-assess)
    cohort="${3:-all}"
    case "$cohort" in
      official|assessment|all) ;;
      *) echo 'Use assessment, official, or all' >&2; exit 1 ;;
    esac
    mode=$(chosen "$reader/reader_lock.json")
    if [[ "$mode" == original ]]; then
      echo ORIGINAL_READER_SELECTED
      exit 0
    fi
    if [[ "$cohort" == official || "$cohort" == all ]]; then
      target="$reader/official"
      mkdir -p "$target"
      original="$sota/reader"
      score_reader "$literature/official/work" "$original/flan" "$target/adapted" "$fit/$mode.pt"
      python3 -m si650.adapt_reader official "$literature/official/work" "$original" "$target" --checkpoint "$target/adapted"
    fi
    if [[ "$cohort" == assessment || "$cohort" == all ]]; then
      target="$reader/assessment"
      python3 -m si650.adapt_reader plan "$training_work" "$iterative/qwen_pair/assessment" "$target" --split dev
      score_reader "$training_work" "$target" "$target/original" ""
      score_reader "$training_work" "$target" "$target/adapted" "$fit/$mode.pt"
      python3 -m si650.adapt_reader grade "$training_work" "$target" "$target" --split dev --modes original adapted
    fi
    echo ADAPTED_READER_ASSESSMENT_COMPLETE
    ;;
  retrieval-plan|retrieval-score)
    case "$cohort" in
      calibration)
        work="$training_work"
        prior="$literature"
        prior_cache="$dense_cache"
        pair="$iterative/qwen_pair"
        split=tune
        modes=(blend anchored_blend)
        ;;
      assessment|official)
        mode=$(chosen "$repair/calibration/retrieval_lock.json")
        if [[ "$mode" == original ]]; then
          echo ORIGINAL_RETRIEVAL_SELECTED
          exit 0
        fi
        modes=("$mode")
        work="$training_work"
        prior="$literature"
        prior_cache="$dense_cache"
        if [[ "$cohort" == official ]]; then
          work="$literature/official/work"
          prior="$literature/official"
          prior_cache="$dense_cache/official"
        fi
        pair="$iterative/qwen_pair/$cohort"
        split=dev
        ;;
      *)
        echo 'Use calibration, assessment, or official' >&2
        exit 1
        ;;
    esac
    target="$repair/$cohort"
    if [[ "$stage" == retrieval-plan ]]; then
      if [[ ! -s "$repair/planner_model.json" ]]; then
        mkdir -p "$repair"
        printf '%s\n' '{"model":"Qwen/Qwen3-4B-Instruct-2507","revision":"cdbee75f17c01a7cc42f958dc650907174af0554"}' > "$repair/planner_model.json"
      fi
      export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
      python3 -m si650.paper_reader fetch "$work" "$repair" --model "$repair/planner_model.json" --hf-cache "$model_cache"
      plan_dir="$target/plans"
      mkdir -p "$plan_dir/logs"
      pids=()
      for i in "${!gpu[@]}"; do
        CUDA_VISIBLE_DEVICES=${gpu[$i]} python3 -m si650.adaptive_retrieval plan \
          "$work" "$pair" "$plan_dir" --model "$repair/planner_model.json" --hf-cache "$model_cache" \
          --split "$split" --shard "$i" --shards "${#gpu[@]}" > "$plan_dir/logs/plan-$i.log" 2>&1 &
        pids+=("$!")
      done
      wait_workers "${pids[@]}"
      echo "ADAPTIVE_PLANS_COMPLETE $cohort"
    else
      if [[ ! -s "$target/$split.lit.retrieval.jsonl" ]]; then
        CUDA_VISIBLE_DEVICES=${gpu[0]} python3 -m si650.adaptive_retrieval retrieve "$work" "$pair" "$target" \
          --plans "$target/plans" --prior "$prior" --embeddings "$literature" --cache "$dense_cache" --split "$split"
      fi
      temp="$scratch/$cohort"
      mkdir -p "$temp"
      ln -sfn "$prior_cache/$split.qwen.npz" "$temp/$split.qwen.npz"
      pack_pool "$work" "$temp" "$target" "$prior" "$prior_cache" "$split" both
      qwen_pool "$work" "$temp" "$target" "$split" "$work" "$prior" "$pair" \
        --modes reference "${modes[@]}" --adaptive-routes "$target/$split.adaptive_routes.jsonl"
      python3 -m si650.adaptive_retrieval grade "$work" "$pair" "$target" --split "$split" --modes "${modes[@]}"
      echo "ADAPTIVE_RETRIEVAL_SCORED $cohort"
    fi
    ;;
  joint-reader)
    retrieval=$(chosen "$repair/calibration/retrieval_lock.json")
    mode=$(chosen "$reader/reader_lock.json")
    if [[ "$retrieval" == original || "$mode" == original ]]; then
      echo JOINT_STUDY_REQUIRES_TWO_SELECTED_INTERVENTIONS
      exit 0
    fi
    mapping=()
    case "$cohort" in
      official)
        work="$literature/official/work"
        base="$sota/reader/flan"
        original="$base"
        adapted="$reader/official/adapted"
        mapping=(--mapping "$sota/reader/mapping.jsonl")
        ;;
      assessment)
        work="$training_work"
        base="$reader/assessment"
        original="$base/original"
        adapted="$base/adapted"
        ;;
      *)
        echo 'Use assessment or official for the joint reader study' >&2
        exit 1
        ;;
    esac
    target="$out/joint/$cohort"
    python3 -m si650.adaptive_joint plan "$work" "$target" --base "$base" "${mapping[@]}" \
      --retrieval "$repair/$cohort" --mode "$retrieval"
    if [[ -s "$target/reader.inputs.jsonl" ]]; then
      score_reader "$work" "$target" "$target/original" ""
      score_reader "$work" "$target" "$target/adapted" "$fit/$mode.pt"
    fi
    python3 -m si650.adaptive_joint grade "$work" "$target" --original "$original" --adapted "$adapted"
    echo "JOINT_READER_STUDY_COMPLETE $cohort"
    ;;
  *)
    echo 'Use reader-fit, reader-calibrate, reader-assess, retrieval-plan, retrieval-score, or joint-reader' >&2
    exit 1
    ;;
esac

