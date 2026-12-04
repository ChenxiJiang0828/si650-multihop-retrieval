#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/sota_common.sh
work="$1"
panel="$2"
model="$3"
result="$4"
devices="$5"
styles="$6"
shard="${7:-0}"
shards="${8:-1}"
slots="${9:-8}"
limit="${10:-148}"
layers="${SI650_LLAMA_GPU_LAYERS:-999}"
slot_context="${SI650_LLAMA_SLOT_CONTEXT:-2048}"
shelf="${SI650_FRONTIER_CACHE:-/dev/shm/$USER/si650_frontier}"

mkdir -p "$result/logs"
server=$(find "$shelf/runtime" -type f -name llama-server -print -quit)
test -x "$server"
libdirs=$(find "$shelf/runtime" -type f -name "*.so*" -printf "%h\n" | sort -u | paste -sd:)
export LD_LIBRARY_PATH="$libdirs:${LD_LIBRARY_PATH:-}"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
checkpoint=$(python3 - "$model" "$shelf/gguf" <<'PY'
from huggingface_hub import hf_hub_download
import json,sys
m=json.load(open(sys.argv[1]))
print(hf_hub_download(m["model"],m["file"],revision=m["revision"],cache_dir=sys.argv[2]))
PY
)
port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
CUDA_VISIBLE_DEVICES="$devices" "$server" -m "$checkpoint" --host 127.0.0.1 \
  --port "$port" -ngl "$layers" -c "$((slots * slot_context))" -np "$slots" --threads 6 \
  -b 1024 -ub 384 > "$result/logs/llama-$shard.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for i in {1..60}; do
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
  kill -0 "$pid" || exit 4
  sleep 2
done
curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null
IFS=, read -ra forms <<< "$styles"
for form in "${forms[@]}"; do
  python3 -m si650.frontier_reader answer "$work" "$result/$form" --panel "$panel" \
    --model "$model" --port "$port" --style "$form" --slots "$slots" --doc-limit "$limit" \
    --shard "$shard" --shards "$shards"
done
echo "FRONTIER_GENERATIONS_COMPLETE $shard"
