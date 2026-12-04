#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
shelf="${SI650_FRONTIER_CACHE:-/dev/shm/$USER/si650_frontier}"
previous="${SI650_ADAPTIVE_ROOT:-$HOME/si650_evidence_sets_20261124_adaptive}/artifacts"
sota="${SI650_SOTA_ROOT:-$HOME/si650_evidence_sets_20261124_sota}/artifacts"
mkdir -p "$shelf/runtime" "$out/models"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=90

python3 - "$shelf" "$out/models" <<'PY'
import hashlib
from pathlib import Path
from shutil import copyfileobj
import sys
import tarfile
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
from si650.data import write_json

shelf, receipts = map(Path, sys.argv[1:])
tag = "b12683"
assets = {
    "llama-b12683-bin-ubuntu-cuda-12.8-x64.tar.gz": "542c4751620d8291654d6c408beb3dbc9c48f70f6f7e4cfc0a73bbf7d8cf4679",
    "cudart-llama-b12683-bin-ubuntu-cuda-12.8-x64.tar.gz": "13b0d9bf2e6d106e1508c6434fc1b7f75592e82a4d96e4a38ceb299e82a3a03d",
}
url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
for name, expected in assets.items():
    path = shelf/name
    if not path.is_file():
        partial = path.with_suffix(".part")
        with urlopen(url+name, timeout=90) as src, partial.open("wb") as dst:
            copyfileobj(src, dst)
        partial.replace(path)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {name}")
    with tarfile.open(path) as archive:
        archive.extractall(shelf/"runtime", filter="data")
write_json(receipts/"llama_runtime.json", {"tag": tag, "assets": [
    {"name": k, "sha256": f"sha256:{v}"} for k, v in assets.items()]})
models = {
    "qwen8b_gguf": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf"),
    "qwen35b": ("ggml-org/Qwen3.6-35B-A3B-GGUF", "52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a",
                "Qwen3.6-35B-A3B-Q4_K_M.gguf"),
}
for name, (model, revision, filename) in models.items():
    hf_hub_download(model, filename, revision=revision, cache_dir=shelf/"gguf")
    write_json(receipts/f"{name}.json", {"model": model, "revision": revision, "file": filename})
PY

work="$revision/.runtime/work"
source_plan="$previous/reader_capacity/calibration/reader.inputs.jsonl"
python3 -m si650.frontier_reader plan "$work" "$out/reader/sample" --split tune \
    --source-plan "$source_plan" --sample "$sota/reader/format_calibration/labels.jsonl"
python3 -m si650.frontier_reader plan "$work" "$out/reader/calibration" --split tune --source-plan "$source_plan"
python3 -m si650.frontier_reader plan "$literature/official/work" "$out/reader/wide" \
    --source-plan "$previous/reader_capacity/official/reader.inputs.jsonl"
