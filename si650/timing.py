"""Measure one-query latency with warmed caches and the frozen Voyager models."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification

from .data import document_text, read_json, read_jsonl, tokens, write_json
from .encode import dense_vectors, load_encoder
from .rank import EvidenceRanker
from .retrieval import Retriever
from .settings import BUDGET, DENSE_MODEL, PAIR_LIMIT, PAIR_MODEL, POOL


def load_head(out, cell):
    checkpoint = torch.load(out / "runs" / f"full-{cell}-17" / "model.pt", weights_only=True, map_location="cuda")
    model = EvidenceRanker(cell == "D", checkpoint["features"]).to("cuda").eval()
    model.load_state_dict(checkpoint["model"])
    return model


@torch.inference_mode()
def benchmark(work, cache, out):
    rows = read_jsonl(work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    retriever = Retriever(docs)
    variant = read_json(out / "frozen.json")["variant"]
    dense_tokenizer, dense_model = load_encoder(DENSE_MODEL, AutoModel)
    pair_tokenizer, pair_model = load_encoder(PAIR_MODEL, AutoModelForSequenceClassification)
    passages = [document_text(doc) for doc in docs]
    matrices = []
    last = 0
    for piece in sorted(cache.glob("dense.docs.*.npz")):
        with np.load(piece) as arrays:
            assert last == int(arrays["lo"])
            last = int(arrays["hi"])
            matrices.append(arrays["vectors"])
    assert last == len(docs)
    vectors = torch.from_numpy(np.concatenate(matrices)).to("cuda", dtype=torch.float32)
    heads = {cell: load_head(out, cell) for cell in ("A", "D")}

    def finish():
        torch.cuda.synchronize()
        return perf_counter()

    records = defaultdict(list)
    chosen = np.random.default_rng(650).choice(len(rows), 100, replace=False)
    for j, idx in enumerate(chosen):
        question = rows[idx]["question"]
        start = finish()
        q = dense_vectors([question], dense_tokenizer, dense_model, 1)
        q = torch.from_numpy(q).to("cuda", dtype=torch.float32)
        dense = (q @ vectors.T).topk(POOL).indices[0].cpu().tolist()
        weights = dict.fromkeys(sorted(set(tokens(question))), 1.0)
        raw = retriever.bm25.rank(weights)
        pool, paths = retriever.pool(variant, raw, dense, weights)
        sets = retriever.candidates(pool, raw, dense, paths)
        pool_end = finish()
        inputs = pair_tokenizer([question] * POOL, [passages[p] for p in pool], padding=True,
                                pad_to_multiple_of=8, truncation=True, max_length=PAIR_LIMIT,
                                return_tensors="pt").to("cuda")
        encoded = pair_model.bert(**inputs)
        logits = pair_model.classifier(encoded.pooler_output)
        features = torch.cat((encoded.last_hidden_state[:, 0], logits), dim=1)
        scores = logits.flatten().cpu().tolist()
        frozen = sorted(range(POOL), key=lambda i: (-scores[i], i))[:BUDGET]
        frozen_set = [pool[i] for i in frozen]
        if all(set(group) != set(frozen_set) for group in sets):
            sets[-1] = frozen_set
        local = {doc: i for i, doc in enumerate(pool)}
        positions = torch.tensor([[local[doc] for doc in group] for group in sets], device="cuda")
        encoder_end = finish()
        times = {"retrieval_and_sets": (pool_end - start) * 1000,
                 "pair_encoding": (encoder_end - pool_end) * 1000}
        for cell, head in heads.items():
            rank_start = finish()
            if cell == "A":
                per_doc = head.score_docs(features)
                scores = per_doc[positions].mean(dim=-1)
            else:
                scores = head(features[positions])
            scores.argmax().item()
            end = finish()
            times[f"{cell}_end_to_end"] = times["retrieval_and_sets"] + times["pair_encoding"] + (end - rank_start) * 1000
        if j >= 4:
            for name, ms in times.items():
                records[name].append(ms)
            records["encoded_tokens"].append(int(inputs.attention_mask.sum().item()))
            records["sets"].append(len(sets))

    result = {key: dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist())) for key, values in records.items()}
    result.update({"n": len(chosen) - 4, "hardware": torch.cuda.get_device_name(),
                   "variant": variant, "seed": 17, "warmup_queries": 4})
    write_json(out / "end_to_end_timing.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    benchmark(args.work, args.cache, args.out)
