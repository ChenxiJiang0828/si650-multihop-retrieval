set -euo pipefail
revision="$HOME/si650_evidence_sets_20261124"
prior="$HOME/si650_evidence_sets_20261124_literature/artifacts"
prior_cache="/tmp/$USER/si650_literature"
cache="/tmp/$USER/si650_iterative"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
mkdir -p artifacts/multi
work="$revision/.runtime/work"
for stage in fit search; do
  python3 -m si650.iterative_multi "$stage" "$work" "$prior_cache" "$prior" artifacts/multi "$cache"
done
for stage in rebuild grade; do
  python3 -m si650.iterative_retrieval "$stage" "$work" "$cache" "$prior_cache" "$prior" artifacts/multi \
    --variants both trained_three latent
done
echo ITERATIVE_MULTI_CALIBRATION_COMPLETE
