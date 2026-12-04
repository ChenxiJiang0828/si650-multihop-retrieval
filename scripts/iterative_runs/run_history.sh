set -euo pipefail
revision="$HOME/si650_evidence_sets_20261124"
prior="$HOME/si650_evidence_sets_20261124_literature/artifacts"
cache="/tmp/$USER/si650_iterative"
prior_cache="/tmp/$USER/si650_literature"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
mkdir -p "$cache" artifacts/history
work="$revision/.runtime/work"
for stage in fit search rebuild grade; do
  python3 -m si650.iterative_retrieval "$stage" "$work" "$cache" "$prior_cache" "$prior" artifacts/history
done
echo ITERATIVE_RETRIEVAL_CALIBRATION_COMPLETE
