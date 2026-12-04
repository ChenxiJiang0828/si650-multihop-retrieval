#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
previous="${SI650_CHAIN_PREVIOUS:-$HOME/si650_evidence_sets_20261124_frontier}/artifacts/models"
target="${SI650_ALGORITHM_CACHE:-/dev/shm/$USER/si650_algorithm}"
mkdir -p "$target/runtime" "$out/models"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=120
python3 - "$previous" "$target" "$out/models" <<'PY'
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
import hashlib
import json
import sys
import tarfile
from huggingface_hub import hf_hub_download

previous, target, output = map(Path, sys.argv[1:])
runtime = json.loads((previous / "llama_runtime.json").read_text())
base = f"https://github.com/ggml-org/llama.cpp/releases/download/{runtime['tag']}"
already = any(p.is_file() for p in (target / "runtime").rglob("llama-server"))
if not already:
    for entry in runtime["assets"]:
        file = target / entry["name"]
        if not file.is_file():
            partial = file.with_suffix(".partial")
            with urlopen(f"{base}/{entry['name']}", timeout=120) as stream, partial.open("wb") as out:
                copyfileobj(stream, out)
            partial.replace(file)
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"].split(":")[-1]:
            raise ValueError(f"Runtime artifact checksum differs for {entry['name']}")
        with tarfile.open(file) as archive:
            archive.extractall(target / "runtime", filter="data")

model = json.loads((previous / "qwen35b.json").read_text())
print(hf_hub_download(model["model"], model["file"], revision=model["revision"], cache_dir=target / "gguf"))
for name in ("qwen35b.json", "llama_runtime.json"):
    (output / name).write_bytes((previous / name).read_bytes())
print("ALGORITHM_READER_CACHE_READY", flush=True)
PY
