set -euo pipefail
base="$HOME/si650_evidence_sets_20261123"
revision="$HOME/si650_evidence_sets_20261124"
previous="$HOME/si650_evidence_sets_20261124_literature"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export HF_HOME="$base/.runtime/hf" HF_HUB_CACHE="$base/.runtime/hf/hub"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$revision/.runtime/work"
out="$PWD/artifacts/reader"
args=("$work" artifacts/assessment artifacts/multi/configuration_lock.json "$out")
python3 -m si650.iterative_reader plan "${args[@]}" --source-readers "$revision/artifacts" "$previous/artifacts/reader"
pids=()
for device in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$device python3 -m si650.reader answer "$work" "$out" \
    --shard "$device" --shards 4 --batch 24 > "logs/iterative_reader-$device.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
python3 -m si650.iterative_reader grade "${args[@]}"
echo ITERATIVE_READER_COMPLETE
