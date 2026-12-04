"""Search the fixed MuSiQue corpus interactively with the trained set reranker."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification

from .data import document_text, read_json, read_jsonl, write_json
from .encode import dense_vectors, load_encoder
from .paths import OPTIONS, PathRetriever, query_weights
from .rank import EvidenceRanker, frozen_slot
from .settings import BUDGET, DENSE_MODEL, PAIR_LIMIT, PAIR_MODEL, POOL


class SearchEngine:
    def __init__(self, work, index_cache, checkpoint):
        self.docs = read_jsonl(work / "corpus.jsonl")
        self.texts = [document_text(doc) for doc in self.docs]
        self.retriever = PathRetriever(self.docs)
        vectors = []
        offset = 0
        for path in sorted(index_cache.glob("dense.docs.*.npz")):
            with np.load(path) as arrays:
                if offset != int(arrays["lo"]):
                    raise ValueError(f"Dense index shards do not line up at {path}")
                offset = int(arrays["hi"])
                vectors.append(arrays["vectors"])
        if offset != len(self.docs):
            raise ValueError(f"Dense index has {offset} entries for {len(self.docs)} passages")
        self.vectors = torch.from_numpy(np.concatenate(vectors)).to("cuda", dtype=torch.float32)
        self.dense_tok, self.dense_model = load_encoder(DENSE_MODEL, AutoModel)
        self.pair_tok, self.pair_model = load_encoder(PAIR_MODEL, AutoModelForSequenceClassification)
        state = torch.load(checkpoint, weights_only=True, map_location="cuda")
        if state["cell"] not in ("C", "D"):
            raise ValueError("Interactive search requires a joint C or D checkpoint")
        self.head = EvidenceRanker(True, state["features"]).to("cuda")
        self.head.load_state_dict(state["model"])
        self.head.eval()

    @torch.inference_mode()
    def search(self, query, variant):
        q = dense_vectors([query], self.dense_tok, self.dense_model, 1)
        vector = torch.from_numpy(q).to("cuda", dtype=torch.float32)
        dense = (vector @ self.vectors.T).topk(POOL).indices[0].cpu().tolist()
        weights = query_weights(query)
        raw = self.retriever.bm25.rank(weights)
        record = self.retriever.variants(raw, dense, weights, (variant,))[variant]
        pool = record["pool"]
        enc = self.pair_tok([query] * len(pool), [self.texts[doc] for doc in pool],
                            padding=True, pad_to_multiple_of=8, truncation=True,
                            max_length=PAIR_LIMIT, return_tensors="pt").to("cuda")
        hidden = self.pair_model.bert(**enc)
        logits = self.pair_model.classifier(hidden.pooler_output)
        features = torch.cat((hidden.last_hidden_state[:, 0], logits), dim=1)
        sets, _ = frozen_slot(pool, record["sets"], logits.flatten().cpu().tolist())
        positions = {doc: i for i, doc in enumerate(pool)}
        indices = torch.tensor([[positions[doc] for doc in group] for group in sets], device="cuda")
        top = int(self.head(features[indices]).argmax())
        result = sets[top]
        assert len(set(result)) == BUDGET
        return [{"title": self.docs[doc]["title"], "passage_id": self.docs[doc]["id"],
                 "pool_rank": positions[doc] + 1, "text": self.docs[doc]["text"]} for doc in result]


def benchmark(engine, work, out):
    queries = read_jsonl(work / "dev.queries.jsonl")
    rng = np.random.default_rng(1124)
    chosen = rng.choice(len(queries), size=68, replace=False)
    variants = {}
    for name in OPTIONS:
        ms = []
        for counter, i in enumerate(chosen):
            torch.cuda.synchronize()
            start = perf_counter()
            engine.search(queries[i]["question"], name)
            torch.cuda.synchronize()
            if counter >= 4:
                ms.append((perf_counter() - start) * 1000)
        variants[name] = dict(zip(("p50", "p95"), np.percentile(ms, (50, 95)).tolist(), strict=True))
    write_json(out, {"n": 64, "warmups": 4, "variants": variants,
                     "hardware": torch.cuda.get_device_name(), "unit": "milliseconds per question"})
    print(json.dumps(variants, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(".runtime/work"))
    parser.add_argument("--index-cache", type=Path, default=Path(".runtime/cache"))
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/runs/full-D-17/model.pt"))
    parser.add_argument("--query")
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    variant = read_json(args.frozen)["variant"]
    engine = SearchEngine(args.work, args.index_cache, args.checkpoint)

    def show(query):
        hits = engine.search(query, variant)
        print(json.dumps(hits, indent=2, ensure_ascii=False), flush=True)

    if args.benchmark:
        benchmark(engine, args.work, args.benchmark)
    elif args.query:
        show(args.query)
    else:
        print("Enter a question. An empty line ends the session.", flush=True)
        while True:
            try:
                query = input("question> ").strip()
            except EOFError:
                break
            if not query:
                break
            show(query)


if __name__ == "__main__":
    main()
