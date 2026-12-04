set -euo pipefail
base="$HOME/si650_evidence_sets_20261123"
revision="$HOME/si650_evidence_sets_20261124"
prior="$HOME/si650_evidence_sets_20261124_literature/artifacts"
cache="/tmp/$USER/si650_literature"
export PYTHONPATH="$HOME/olmo_writing_tics_v1/cta_v8_voyager_runtime_v1_20261117/packages"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$revision/.runtime/work"
python3 -m si650.iterative_reserve "$base/data/musique_v1.0.zip" "$base/.runtime/work/manifest.json" \
 "$work/manifest.json" artifacts/reserve_split.json
export CUDA_VISIBLE_DEVICES=0
python3 -m si650.iterative_sets fit "$cache/listwise_features.npz" "$prior" artifacts/sets
python3 -m si650.iterative_sets evaluate "$work" "$cache/listwise_features.npz" "$prior" "$prior" artifacts/sets artifacts/sets
echo ITERATIVE_SET_CALIBRATION_COMPLETE
