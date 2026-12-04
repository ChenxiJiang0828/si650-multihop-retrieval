"""Build a pinned Qwen3 dense index for the literature follow-up."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .data import document_text, read_json, read_jsonl, write_json
from .encode import batches, bounds, write_npz


MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INSTRUCTION = "Given a multi-hop question, retrieve a passage that provides supporting evidence for answering the question."
TOKEN_CAP = 192
DEPTH = 120


def fetch(out):
    from huggingface_hub import snapshot_download

    config = out / "embedding_model.json"
    revision = read_json(config)["revision"] if config.exists() else REVISION
    folder = snapshot_download(MODEL, revision=revision, allow_patterns=[
        "config.json", "model.safetensors", "model-*.safetensors", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
        "added_tokens.json",
    ], max_workers=3)
    assert list(Path(folder).glob("*.safetensors"))
    receipt = {"model": MODEL, "revision": revision, "token_cap": TOKEN_CAP, "query_instruction": INSTRUCTION,
               "pooling": "normalized last non-padding token", "storage_dtype": "float16"}
    write_json(config, receipt)
    print(json.dumps(receipt), flush=True)


def load(out, cache_dir=None):
    revision = read_json(out / "embedding_model.json")["revision"]
    args = {"revision": revision, "local_files_only": True, "cache_dir": cache_dir}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **args, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, **args, dtype=torch.float16,
                                      attn_implementation="sdpa").to("cuda").eval()
    return tokenizer, model


@torch.inference_mode()
def vectors(texts, tok, model, batch_size):
    if not texts:
        raise ValueError("An embedding shard must contain text")
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    for batch in batches(len(order), batch_size):
        idx = order[batch]
        encoded = tok([texts[i] for i in idx], padding=True, pad_to_multiple_of=8,
                      truncation=True, max_length=TOKEN_CAP, return_tensors="pt").to("cuda")
        hidden = model(**encoded, use_cache=False).last_hidden_state
        pooled = torch.nn.functional.normalize(hidden[:, -1, :].float(), dim=-1)
        if not torch.isfinite(pooled).all():
            raise ValueError("The embedding model produced non-finite vectors")
        out[idx] = pooled.half().cpu().numpy()
        if batch.start and batch.start % (batch_size * 64) == 0:
            print(f"Encoded {batch.start}/{len(order)}", flush=True)
    return out


def docs(work, cache, out, shard, count, batch):
    start = perf_counter()
    rows = read_jsonl(work / "corpus.jsonl")
    lo, hi = bounds(len(rows), shard, count)
    tok, model = load(out)
    torch.cuda.reset_peak_memory_stats()
    encoded = vectors([document_text(row) for row in rows[lo:hi]], tok, model, batch)
    write_npz(cache / f"qwen.docs.{shard:02d}.npz", vectors=encoded, lo=lo, hi=hi)
    profile = {"shard": shard, "documents": len(encoded), "seconds": perf_counter() - start,
               "max_cuda_mib": torch.cuda.max_memory_allocated() / 2**20}
    write_json(out / f"embedding_shard_{shard}.json", profile)
    print(json.dumps(profile), flush=True)


def doc_vectors(cache):
    shards = sorted(cache.glob("qwen.docs.*.npz"))
    records, end = [], 0
    for file in shards:
        with np.load(file) as data:
            assert end == int(data["lo"])
            end = int(data["hi"])
            records.append(data["vectors"])
    if not records:
        raise FileNotFoundError(cache / "qwen.docs.00.npz")
    return np.concatenate(records, axis=0)


@torch.inference_mode()
def queries(work, cache, out, batch, splits):
    corpus = torch.from_numpy(doc_vectors(cache)).to("cuda")
    tok, model = load(out)
    for split in splits:
        rows = read_jsonl(work / f"{split}.queries.jsonl")
        start = perf_counter()
        query_vectors = vectors([f"Instruct: {INSTRUCTION}\nQuery: {q['question']}" for q in rows],
                                tok, model, batch)
        rank = []
        for section in batches(len(rows), batch):
            query = torch.from_numpy(query_vectors[section]).to("cuda")
            values, passage = torch.topk(query @ corpus.T, DEPTH, dim=-1)
            rank.append(passage.cpu().numpy().astype(np.int32))
        secs = perf_counter() - start
        write_npz(cache / f"{split}.qwen.npz", vectors=query_vectors, ranks=np.concatenate(rank),
                  ms_per_query=1000 * secs / len(rows))
        print(f"{split}: encoded and ranked {len(rows)} queries in {secs:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fetch", "docs", "queries"))
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=80)
    p.add_argument("--splits", nargs="+", default=["train", "tune", "dev"])
    a = p.parse_args()
    if a.stage == "fetch":
        fetch(a.out)
    elif a.stage == "docs":
        docs(a.work, a.cache, a.out, a.shard, a.shards, a.batch)
    else:
        queries(a.work, a.cache, a.out, a.batch, a.splits)
