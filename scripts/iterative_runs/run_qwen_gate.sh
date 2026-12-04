set -euo pipefail
work="$HOME/si650_evidence_sets_20261124/.runtime/work"
prior="$HOME/si650_evidence_sets_20261124_literature/artifacts"
cache="/tmp/$USER/si650_literature"
qwen="$PWD/artifacts/qwen_pair"
gate="$qwen/gated"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=4
modes=(--modes reference blend gated_blend --gate-lock "$gate/margin_lock.json")
python3 -m si650.iterative_qwen evaluate "$work" "$cache" "$prior" "$prior" "$qwen" "$gate" \
  --split tune "${modes[@]}"
for i in $(seq 1 120); do
  if [[ -s "$qwen/assessment/dev_qwen_results.json" && -s "$qwen/official/dev_qwen_results.json" ]]; then break; fi
  sleep 5
done
test -s "$qwen/assessment/dev_qwen_results.json"
test -s "$qwen/official/dev_qwen_results.json"
python3 -m si650.iterative_qwen evaluate "$work" "$cache" "$prior" "$prior" "$qwen/assessment" "$gate/assessment" \
  --split dev "${modes[@]}"
python3 -m si650.iterative_qwen evaluate "$prior/official/work" "$cache/official" "$prior/official" \
  "$prior" "$qwen/official" "$gate/official" --split dev "${modes[@]}"
echo QWEN_CONFIDENCE_GATE_COMPLETE
