"""Replay the frozen retrieval recipe on published MuSiQue corpus scopes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from .bridge_retriever import BRANCH_DEPTH, anchors_for_query
from .data import normalize, read_json, read_jsonl, write_json, write_jsonl
from .encode import batches, write_npz
from .experiment import align
from .iterative_retrieval import load_bridge
from .literature_embed import DEPTH, doc_vectors
from .literature_retrieval import BridgeIndex
from .paths import query_weights


def published_scope(archive, official_work, official_cache, scratch, output, published=None):
    docs = read_jsonl(official_work / "corpus.jsonl")
    by_text = {(row["title"], row["text"]): i for i, row in enumerate(docs)}
    originals = read_jsonl(official_work / "dev.queries.jsonl")
    labels = read_jsonl(official_work / "dev.labels.jsonl")
    with ZipFile(archive) as release, release.open("data/musique_ans_v1.0_dev.jsonl") as data:
        rows = [json.loads(line) for line in data]
    assert all(a["question"] == b["question"] for a, b in align(originals, rows))

    if published is None:
        raw_docs = {(p["title"], p["paragraph_text"]) for r in rows for p in r["paragraphs"]}
        selected = list(range(len(originals)))
        source = "MuSiQue v1.0 official dev passage union"
    else:
        samples = read_json(published / "musique.json")
        published_docs = read_json(published / "musique_corpus.json")
        ids = {sample["id"]: sample["question"] for sample in samples}
        selected = [i for i, row in enumerate(originals) if row["id"] in ids]
        assert len(selected) == len(samples) == len(ids)
        assert all(ids[originals[i]["id"]] == originals[i]["question"] for i in selected)
        raw_docs = {(row["title"], row["text"]) for row in published_docs}
        source = "HippoRAG authors' published MuSiQue subset"

    allowed = sorted({by_text[(normalize(title), normalize(text))] for title, text in raw_docs})
    pool_ids = set(allowed)
    gold = [labels[i] for i in selected]
    assert all(set(row["gold"]) <= pool_ids for row in gold)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    shared_corpus = work / "corpus.jsonl"
    source_corpus = (official_work / "corpus.jsonl").resolve()
    if not shared_corpus.exists():
        shared_corpus.symlink_to(source_corpus)
    assert shared_corpus.resolve() == source_corpus
    write_jsonl(work / "dev.queries.jsonl", (originals[i] for i in selected))
    write_jsonl(work / "dev.labels.jsonl", gold)
    with np.load(official_cache / "dev.qwen.npz") as saved:
        assert len(saved["vectors"]) == len(originals)
        write_npz(scratch / "restricted_queries.npz", vectors=saved["vectors"][selected])
    write_json(output / "scope.json", {
        "source": source, "questions": len(selected), "raw_passages": len(raw_docs),
        "normalized_passages": len(allowed), "questions_by_hop": dict(Counter(r["hop"] for r in gold)),
        "query_ids_sha256": sha256("\n".join(originals[i]["id"] for i in selected).encode()).hexdigest(),
        "documents": allowed, "positions_in_full_dev": selected,
    })
    print(source, len(selected), len(raw_docs), len(allowed), flush=True)


def init_retrieval(index, lookup):
    global INDEX, DOC_IDS
    INDEX, DOC_IDS = index, lookup


def lexical(query):
    return INDEX.bm25.rank(query_weights(query["question"]))


def map_ids(ids):
    return [DOC_IDS[d] for d in ids]


def retrieve_one(item):
    row, raw, dense, vector, anchors, routes = item
    seed = {"id": row["id"], "bm25": raw, "bm25_ms": 0.0}
    rec = INDEX.build(seed, row["question"], dense, vector, anchors, routes, ("both",))
    result = rec["variants"]["both"]
    result["pool"] = map_ids(result["pool"])
    result["sets"] = [map_ids(p) for p in result["sets"]]
    rec["bm25"], rec["qwen_dense"] = map_ids(rec["bm25"]), map_ids(rec["qwen_dense"])
    return rec


@torch.inference_mode()
def search_all(queries, bank, adapter, forward):
    root_ranks = []
    for block in batches(len(queries), 48):
        scores = queries[block].half() @ bank.T
        root_ranks.extend(scores.topk(DEPTH, dim=-1).indices.cpu().tolist())
    anchors = forward(root_ranks)
    neighbors = []
    for block in batches(len(anchors), 24):
        roots = torch.tensor(anchors[block], dtype=torch.long, device="cuda")
        q = queries[block, None].expand(-1, roots.shape[1], -1)
        history = bank[roots.clamp_min(0)].float() * (roots >= 0).unsqueeze(-1)
        search = adapter(q, history).half().flatten(0, 1) @ bank.T
        flattened = roots.flatten()
        seen = flattened >= 0
        search[torch.arange(len(search), device="cuda")[seen], flattened[seen]] = -torch.inf
        block_ranks = search.topk(BRANCH_DEPTH, dim=-1).indices.reshape(len(q), roots.shape[1], -1)
        neighbors.extend(block_ranks.cpu().tolist())
    return root_ranks, anchors, neighbors


def retrieve(work, scratch, output, corpus_cache, old, workers):
    started = perf_counter()
    scope = read_json(output / "scope.json")
    lookup = scope["documents"]
    docs = read_jsonl(work / "corpus.jsonl")
    questions = read_jsonl(work / "dev.queries.jsonl")
    restricted = doc_vectors(corpus_cache)[lookup]
    bank = torch.from_numpy(restricted).to("cuda")
    index = BridgeIndex([docs[i] for i in lookup], restricted.astype(np.float32))
    adapter, _ = load_bridge(old / "bridge_adapter.pt")
    with np.load(scratch / "restricted_queries.npz") as data:
        vectors = data["vectors"].astype(np.float32)
    queries = torch.from_numpy(vectors).to("cuda")
    with mp.get_context("fork").Pool(workers, init_retrieval, (index, lookup)) as cpu:
        sparse = cpu.map(lexical, questions, chunksize=12)

        def select_anchors(ranks):
            return [anchors_for_query(raw, dense, index.titles) for raw, dense in zip(sparse, ranks, strict=True)]

        dense, anchors, routes = search_all(queries, bank, adapter, select_anchors)
        args = zip(questions, sparse, dense, vectors, anchors, routes, strict=True)
        write_jsonl(output / "dev.lit.retrieval.jsonl", cpu.imap(retrieve_one, args, chunksize=8))
    global_ranks = np.asarray(lookup, dtype=np.int32)[np.asarray(dense, dtype=np.int32)]
    write_npz(scratch / "dev.qwen.npz", vectors=vectors, ranks=global_ranks)
    print(f"Rebuilt {len(vectors)} frozen query lists over {len(lookup)} passages in {perf_counter()-started:.1f}s",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    manifest = commands.add_parser("scope")
    for name in ("archive", "official_work", "official_cache", "scratch", "output"):
        manifest.add_argument(name, type=Path)
    manifest.add_argument("--published", type=Path)
    build = commands.add_parser("retrieve")
    for name in ("work", "scratch", "output", "corpus_cache", "previous"):
        build.add_argument(name, type=Path)
    build.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "scope":
        published_scope(args.archive, args.official_work, args.official_cache,
                        args.scratch, args.output, args.published)
    else:
        retrieve(args.work, args.scratch, args.output, args.corpus_cache, args.previous, args.workers)
