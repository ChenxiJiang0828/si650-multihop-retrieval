set -euo pipefail
revision="$HOME/si650_evidence_sets_20261124"
previous="$HOME/si650_evidence_sets_20261124_literature/artifacts"
cache="/tmp/$USER/si650_literature"
work="$revision/.runtime/work"
out="$PWD/artifacts/refit"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out"
common=("$work" "$cache" "$previous" "$previous" "$out")
CUDA_VISIBLE_DEVICES=2 python3 -m si650.iterative_rerank prepare "${common[@]}"
variants=(marginal_soft original_exact marginal_exact)
pids=()
for i in "${!variants[@]}"; do
  variant="${variants[$i]}"
  (
    for seed in 17 29 43; do
      echo "Training $variant seed $seed"
      CUDA_VISIBLE_DEVICES=$((i+2)) python3 -m si650.iterative_rerank fit "${common[@]}" \
        --variant "$variant" --seed "$seed" > "logs/$variant-$seed.log" 2>&1
    done
  ) &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
CUDA_VISIBLE_DEVICES=2 python3 -m si650.iterative_rerank evaluate "${common[@]}"
CUDA_VISIBLE_DEVICES=2 python3 -m si650.iterative_rerank select "${common[@]}"
echo ITERATIVE_RERANK_CALIBRATION_COMPLETE
