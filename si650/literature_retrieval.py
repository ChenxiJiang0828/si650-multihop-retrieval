"""Ablate stronger embeddings, indexed title bridges, and fitted evidence-conditioned search."""

import argparse
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import read_json, read_jsonl, tokens, write_json, write_jsonl
from .experiment import align, candidate_table
from .literature_embed import doc_vectors
from .paths import PathRetriever, query_weights
from .retrieval import unique
from .settings import POOL


METHODS = ("legacy", "qwen", "title_links", "dense_bridge", "both")


class BridgeIndex(PathRetriever):
    def __init__(self, docs, bank):
        super().__init__(docs)
        self.bank = bank
        self.links_cache = {}
        self.article_docs = defaultdict(list)
        for i, title in enumerate(self.titles):
            if title:
                self.article_docs[title].append(i)
        labels = defaultdict(set)
        for title in self.article_docs:
            parts = tuple(title.split())
            if len(parts) > 9:
                continue
            if len(parts) == 1 and (len(title) < 3 or self.bm25.idf.get(title, 0.0) < 2.6):
                continue
            labels[parts].add(title)
        self.title_lookup = {}
        self.lengths = defaultdict(set)
        for parts, titles in labels.items():
            if len(titles) == 1:
                self.title_lookup[parts] = next(iter(titles))
                self.lengths[parts[0]].add(len(parts))
        self.lengths = {key: tuple(sorted(lengths, reverse=True)) for key, lengths in self.lengths.items()}

    def linked_titles(self, words, origin=""):
        options = {}
        for i, word in enumerate(words):
            for width in self.lengths.get(word, ()):
                phrase = tuple(words[i:i+width])
                target = self.title_lookup.get(phrase)
                if target and target != origin:
                    rank = sum(min(9.0, self.bm25.idf.get(w, 0.0)) for w in phrase) / len(phrase)
                    rank += 0.8 * min(4, len(phrase))
                    options[target] = max(rank, options.get(target, 0.0))
                    break
        return sorted(options, key=lambda title: (-options[title], title))[:10]

    def doc_links(self, doc):
        if doc not in self.links_cache:
            self.links_cache[doc] = self.linked_titles(tokens(self.docs[doc]["text"]), self.titles[doc])
        return self.links_cache[doc]

    def rank_by_title(self, titles, vector, exclude, limit):
        candidates = unique(doc for title in titles for doc in self.article_docs[title] if doc not in exclude)
        if not candidates:
            return []
        scores = (self.bank[candidates] @ vector).tolist()
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda v: (-v[0], v[1]))
        chosen, counts = [], defaultdict(int)
        for _, doc in ranked:
            title = self.titles[doc]
            if counts[title] < 2:
                chosen.append(doc)
                counts[title] += 1
            if len(chosen) == limit:
                break
        return chosen

    def title_routes(self, question, pool, vector):
        results = []
        direct = self.rank_by_title(self.linked_titles(tokens(question)), vector, set(), 8)
        if direct:
            results.append(((), direct))
        roots = []
        started = set()
        for doc in unique(direct[:2] + pool[:14]):
            if self.titles[doc] not in started:
                roots.append(doc)
                started.add(self.titles[doc])
            if len(roots) == 6:
                break
        continued = set(started)
        for i, root in enumerate(roots):
            order = self.rank_by_title(self.doc_links(root), vector, {root}, 12)
            if order:
                results.append(((root,), order))
            child = next((doc for doc in order[:5] if self.titles[doc] not in continued), None)
            if child is not None and i < 4:
                continued.add(self.titles[child])
                next_hop = self.rank_by_title(self.doc_links(child), vector, {root, child}, 8)
                if next_hop:
                    results.append(((root, child), next_hop))
        return results

    def merge(self, initial, branches):
        carry = {doc: 1.0 / (8 + i) for i, doc in enumerate(initial)}
        branch = defaultdict(float)
        rank = {doc: i for i, doc in enumerate(initial)}
        reserve = initial[:13]
        for path, seq, strength in branches:
            confidence = 1.0 if not path else 1 / (1 + min(rank.get(path[0], 30), 30) / 28)
            score = confidence * strength
            for i, doc in enumerate(seq):
                branch[doc] = max(branch[doc], score / (6 + i))
            if not path:
                reserve.extend(seq[:3])
            elif seq:
                reserve.append(seq[0])
        candidates = carry.keys() | branch.keys()

        def order(doc):
            return (-(carry.get(doc, 0.0) + branch.get(doc, 0.0)), doc)

        result = unique(reserve + sorted(candidates, key=order))[:POOL]
        return sorted(result, key=order)

    def build(self, row, question, dense, vector, anchors, learned, requested):
        raw = row["bm25"]
        q = query_weights(question)
        initial, lexical_routes = self.pool("hybrid2", raw, dense[:POOL], q)
        title = self.title_routes(question, initial, vector) if {"title_links", "both"}.intersection(requested) else []
        bridge = [((a,) if a >= 0 else (), docs) for a, docs in zip(anchors, learned, strict=True)]
        variants = {}
        if "legacy" in requested:
            old = row["variants"][LEGACY_VARIANT]
            variants["legacy"] = old
        for method in requested:
            if method == "legacy":
                continue
            start = perf_counter()
            moves = []
            if method in ("title_links", "both"):
                moves.extend((path, docs, 0.43) for path, docs in title)
            if method in ("dense_bridge", "both"):
                moves.extend((path, docs, (0.75 if not path else 0.52)) for path, docs in bridge)
            pool = self.merge(initial, moves) if moves else initial
            traces = lexical_routes + [(path, docs) for path, docs, _ in moves]
            standard = self.candidates(pool, raw, dense[:POOL], traces)
            proposal = self.coverage_candidates(pool, raw, dense[:POOL], traces, standard, q)
            variants[method] = {"pool": pool, "sets": proposal, "path_count": len(traces),
                                "cpu_ms": (perf_counter() - start) * 1e3}
        return {"id": row["id"], "bm25": raw, "bm25_ms": row["bm25_ms"],
                "variants": variants, "qwen_dense": dense[:POOL]}


def set_worker(index, methods, legacy):
    global ENGINE, OPTIONS, LEGACY_VARIANT
    ENGINE, OPTIONS, LEGACY_VARIANT = index, methods, legacy


def run_one(args):
    return ENGINE.build(*args, OPTIONS)


def retrieve(work, cache, out, old, split, requested, workers):
    start = perf_counter()
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    prior = read_jsonl(old / f"{split}.all.retrieval.jsonl")
    legacy = read_json(old / "frozen.json")["variant"]
    docs = read_jsonl(work / "corpus.jsonl")
    index = BridgeIndex(docs, doc_vectors(cache).astype(np.float32))
    with np.load(cache / f"{split}.qwen.npz") as file:
        vectors = file["vectors"].astype(np.float32)
        ranks = file["ranks"].tolist()
        dense_ms = float(file["ms_per_query"])
    with np.load(cache / f"{split}.bridge.npz") as file:
        anchors, routes = file["anchors"].tolist(), file["ranks"].tolist()
        bridge_ms = float(file["ms_per_query"])
    aligned = [(row, q["question"]) for row, q in align(prior, questions)]
    inputs = ((*pair, rank, v, roots, path) for pair, rank, v, roots, path in
              zip(aligned, ranks, vectors, anchors, routes, strict=True))
    with mp.get_context("fork").Pool(workers, set_worker, (index, requested, legacy)) as pool:
        write_jsonl(out / f"{split}.lit.retrieval.jsonl", pool.imap(run_one, inputs, chunksize=8))
    write_json(out / f"{split}_search_cost.json", {"queries": len(questions), "dense_batched_ms": dense_ms,
                                                 "bridge_batched_ms": bridge_ms, "wall_s": perf_counter()-start})
    print(f"{split}: {len(questions)} questions, {requested}, {perf_counter()-start:.1f}s", flush=True)


def calibrate(work, out):
    run = read_jsonl(out / "tune.lit.retrieval.jsonl")
    labels = read_jsonl(work / "tune.labels.jsonl")
    report = candidate_table(run, labels)

    def criterion(method):
        cell = report[method]
        equal_hop = sum(cell[h]["set_complete"] for h in ("2", "3", "4")) / 3
        return (equal_hop, cell["all"]["set_complete"], -METHODS.index(method))

    chosen = max(METHODS, key=criterion)
    lock = {"chosen": chosen, "selection_scope": "revision calibration groups",
            "criterion": "mean of per-hop complete-set coverage before the frozen passage-scoring slot",
            "coverage": report}
    write_json(out / "retrieval_lock.json", lock)
    for key, rows in report.items():
        formatted = [(h, round(cell["pool_complete"] * 100, 2), round(cell["set_complete"] * 100, 2))
                     for h, cell in rows.items()]
        print(f"{key}: {formatted}", flush=True)
    print(f"Selected on calibration: {chosen}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("retrieve", "calibrate"))
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("previous_artifacts", type=Path)
    p.add_argument("--split", choices=("train", "tune", "dev"), default="tune")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.stage == "retrieve":
        retrieve(a.work, a.cache, a.out, a.previous_artifacts, a.split, tuple(a.methods), a.workers)
    else:
        calibrate(a.work, a.out)
