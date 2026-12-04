"""Interactive search and matched latency measurement for the locked literature pipeline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification

from .bridge_retriever import BRANCH_DEPTH, BridgeEncoder, anchors_for_query
from .data import document_text, read_json, read_jsonl, write_json
from .encode import dense_vectors, load_encoder
from .literature_embed import DEPTH, INSTRUCTION, doc_vectors, load as load_qwen, vectors
from .literature_lists import blend_features, methods
from .literature_rank import RANKERS, construct, path
from .literature_retrieval import BridgeIndex
from .paths import query_weights
from .rank import frozen_slot
from .settings import BUDGET, DENSE_MODEL, PAIR_LIMIT, PAIR_MODEL, POOL


class LiteratureSearch:
    def __init__(self, work, old_index, cache, out, previous):
        self.out, self.previous = out, previous
        self.docs = read_jsonl(work / "corpus.jsonl")
        self.text = [document_text(row) for row in self.docs]
        disk = doc_vectors(cache)
        self.bank = torch.from_numpy(disk).to("cuda")
        self.index = BridgeIndex(self.docs, disk.astype(np.float32))
        self.qtok, self.qmodel = load_qwen(out, cache_dir=cache / "hf" / "hub")
        self.ptok, self.pmodel = load_encoder(PAIR_MODEL, AutoModelForSequenceClassification)
        self.mtok, self.mini = load_encoder(DENSE_MODEL, AutoModel)
        legacy_parts = []
        for shard in sorted(old_index.glob("dense.docs.*.npz")):
            with np.load(shard) as z:
                legacy_parts.append(z["vectors"])
        self.old_bank = torch.from_numpy(np.concatenate(legacy_parts)).to("cuda", dtype=torch.float32)
        assert len(self.old_bank) == len(self.bank) == len(self.docs)
        self.legacy_name = read_json(previous / "frozen.json")["variant"]
        state = torch.load(out / "bridge_adapter.pt", map_location="cuda", weights_only=True)
        self.bridge = BridgeEncoder(state["dimension"]).to("cuda")
        self.bridge.load_state_dict(state["model"])
        self.bridge.eval()
        self.heads = {}

    def head(self, key):
        if key not in self.heads:
            pool, arch = key.split(":")
            weights = torch.load(path(self.out, self.previous, pool, arch, 17), map_location="cuda", weights_only=True)
            head = construct(arch, 385)
            head.load_state_dict(weights["model"])
            self.heads[key] = head.eval()
        return self.heads[key]

    @torch.inference_mode()
    def search(self, query, key):
        variant, arch = key.split(":")
        q = query_weights(query)
        raw = self.index.bm25.rank(q)
        qwen = None
        dense = []
        if variant != "legacy" or arch == "context":
            qwen = vectors([f"Instruct: {INSTRUCTION}\nQuery: {query}"], self.qtok, self.qmodel, 1)[0]
            query_cuda = torch.from_numpy(qwen).to("cuda")
            dense = (query_cuda @ self.bank.T).topk(DEPTH).indices.cpu().tolist()
        if variant == "legacy":
            text_emb = dense_vectors([query], self.mtok, self.mini, 1)[0]
            emb = torch.from_numpy(text_emb).to("cuda", dtype=torch.float32)
            original = (emb @ self.old_bank.T).topk(POOL).indices.cpu().tolist()
            result = self.index.variants(raw, original, q, (self.legacy_name,))[self.legacy_name]
        else:
            repeat = variant in ("dense_bridge", "both")
            anchors, routes = [], []
            if repeat:
                anchors = anchors_for_query(raw, dense, self.index.titles)
                aid = torch.tensor(anchors, device="cuda")
                history = self.bank[aid.clamp_min(0)].float() * (aid >= 0).unsqueeze(-1)
                states = self.bridge(query_cuda.float().expand_as(history), history).half()
                similarities = states @ self.bank.T
                take = aid >= 0
                similarities[torch.arange(len(aid), device="cuda")[take], aid[take]] = -torch.inf
                routes = similarities.topk(BRANCH_DEPTH).indices.cpu().tolist()
            initial = {"id": "interactive", "bm25": raw, "bm25_ms": 0.0}
            result = self.index.build(initial, query, dense, qwen.astype(np.float32), anchors,
                                      routes, (variant,))["variants"][variant]
        pool = result["pool"]
        enc = self.ptok([query] * len(pool), [self.text[doc] for doc in pool], padding=True,
                         pad_to_multiple_of=8, truncation=True, max_length=PAIR_LIMIT,
                         return_tensors="pt").to("cuda")
        encoded = self.pmodel.bert(**enc)
        logits = self.pmodel.classifier(encoded.pooler_output)
        feature = torch.cat((encoded.last_hidden_state[:, 0], logits), dim=-1)
        sets, _ = frozen_slot(pool, result["sets"], logits.flatten().cpu().tolist())
        offsets = {doc: i for i, doc in enumerate(pool)}
        selected = torch.tensor([[offsets[d] for d in group] for group in sets], device="cuda")
        model = self.head(key)
        if arch == "context":
            signals = blend_features(pool, {"bm25": raw, "qwen_dense": dense[:POOL]},
                                     self.index.bank, qwen.astype(np.float32))
            score, _ = model(feature[None], selected[None], torch.from_numpy(signals[None]).to("cuda"))
        else:
            score = model(feature[selected])
        answer = sets[int(score.argmax())]
        assert len(set(answer)) == BUDGET
        return [{"title": self.docs[d]["title"], "passage_id": self.docs[d]["id"], "pool_rank": offsets[d] + 1,
                 "text": self.docs[d]["text"]} for d in answer]


def benchmark(engine, work, out, chosen):
    queries = read_jsonl(work / "dev.queries.jsonl")
    sample = np.random.default_rng(1124).choice(len(queries), size=68, replace=False)
    systems = {}
    for method in dict.fromkeys(("legacy:paired", chosen)):
        engine.head(method)
        timings = []
        for counter, i in enumerate(sample):
            torch.cuda.synchronize()
            start = perf_counter()
            engine.search(queries[i]["question"], method)
            torch.cuda.synchronize()
            if counter >= 4:
                timings.append((perf_counter() - start) * 1000)
        systems[method] = dict(zip(("p50", "p95"), np.percentile(timings, [50, 95]).tolist(), strict=True))
    write_json(out, {"systems": systems, "queries": 64, "warmup": 4, "device": torch.cuda.get_device_name(),
                     "unit": "milliseconds per query"})
    print(json.dumps(systems, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("old_index", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--query")
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--system", help="pool:reranker; defaults to the calibration-selected system")
    a = p.parse_args()
    selected = a.system or read_json(a.out / "system_lock.json")["chosen"]
    available = {f"{pool}:{head}" for pool in methods(a.out) for head in RANKERS}
    if selected not in available:
        p.error(f"Unknown system {selected!r}; choose from {', '.join(sorted(available))}")
    engine = LiteratureSearch(a.work, a.old_index, a.cache, a.out, a.previous)
    if a.benchmark:
        benchmark(engine, a.work, a.benchmark, selected)
    elif a.query:
        print(json.dumps(engine.search(a.query, selected), ensure_ascii=False, indent=2), flush=True)
    else:
        print("Enter a question. An empty line exits.", flush=True)
        while True:
            try:
                q = input("question> ").strip()
            except EOFError:
                break
            if not q:
                break
            print(json.dumps(engine.search(q, selected), ensure_ascii=False, indent=2), flush=True)
