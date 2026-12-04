"""Label-free sparse, dense, and iterative retrieval with bounded set enumeration."""

import argparse
from array import array
from collections import Counter, defaultdict
import json
import multiprocessing as mp
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from .data import document_text, read_json, read_jsonl, tokens, write_jsonl
from .settings import BUDGET, CANDIDATES, POOL, VARIANTS


ENTITY = re.compile(r"\b[A-Z][\w’'-]*(?:[ -]+(?:[A-Z][\w’'-]*|of|the|and|de|van)){0,5}\b")


class BM25:
    def __init__(self, docs):
        ids = defaultdict(lambda: array("i"))
        frequencies = defaultdict(lambda: array("H"))
        lengths = np.empty(len(docs), dtype=np.int32)
        for i, doc in enumerate(docs):
            terms = tokens(document_text(doc))
            lengths[i] = len(terms)
            for term, freq in Counter(terms).items():
                ids[term].append(i)
                frequencies[term].append(freq)
        norm = 1.2 * (1 - 0.75 + 0.75 * lengths / lengths.mean())
        self.n = len(docs)
        self.idf = {}
        self.postings = {}
        for term, posting in ids.items():
            doc_ids = np.asarray(posting, np.int32)
            tf = np.asarray(frequencies[term], np.float64)
            idf = np.log1p((self.n - len(doc_ids) + 0.5) / (len(doc_ids) + 0.5))
            self.idf[term] = float(idf)
            self.postings[term] = (doc_ids, idf * 2.2 * tf / (tf + norm[doc_ids]))

    def rank(self, weights, limit=POOL):
        scores = np.zeros(self.n)
        for term, weight in weights.items():
            if term in self.postings:
                doc_ids, contributions = self.postings[term]
                scores[doc_ids] += weight * contributions
        cutoff = np.partition(scores, -limit)[-limit]
        better = np.flatnonzero(scores > cutoff)
        tied = np.flatnonzero(scores == cutoff)[:limit - len(better)]
        retained = np.concatenate((better, tied))
        order = np.lexsort((retained, -scores[retained]))
        return retained[order].tolist()


def unique(items):
    return list(dict.fromkeys(items))


def fuse(rankings, limit):
    scores = defaultdict(float)
    for ranking, weight in rankings:
        for i, doc in enumerate(ranking):
            scores[doc] += weight / (8 + i)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:limit]


class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.titles = [" ".join(tokens(doc["title"])) for doc in docs]
        self.title_popularity = Counter(self.titles)
        self.expansion_cache = {}

    def expansions(self, doc):
        if doc not in self.expansion_cache:
            record = self.docs[doc]
            named = []
            for match in ENTITY.finditer(record["text"]):
                span = tuple(tokens(match.group()))
                key = " ".join(span)
                if span and key != self.titles[doc] and key in self.title_popularity:
                    named.append(span)
            named = list(dict.fromkeys(named))
            named.sort(key=lambda t: (-sum(self.bm25.idf.get(w, 0.0) for w in t) / len(t) - min(3, len(t)), t))
            keywords = sorted(set(tokens(record["text"])),
                              key=lambda t: (-min(9, self.bm25.idf.get(t, 0.0)), t))
            self.expansion_cache[doc] = named[:5], keywords[:24]
        return self.expansion_cache[doc]

    def query_expansion(self, query_words, anchor, alternate):
        names, keywords = self.expansions(anchor)
        unseen = [n for n in names if any(t not in query_words for t in n)]
        if unseen:
            chosen = list(unseen[alternate % len(unseen)])
        else:
            chosen = [t for t in keywords if len(t) > 2 and t not in query_words and not t.isdecimal()][:3]
        weights = dict(query_words)
        weights.update({t: 1.6 if t not in weights else 1.0 for t in chosen})
        return weights

    def traces(self, initial, query, depth):
        branches = []
        visited = set()
        titles = set()
        frontier = []
        for doc in initial:
            if self.titles[doc] not in titles:
                frontier.append((doc,))
                titles.add(self.titles[doc])
            if len(frontier) == 3:
                break
        for turn in range(depth):
            next_frontier = []
            for j, path in enumerate(frontier):
                anchor = path[-1]
                if anchor in visited:
                    continue
                visited.add(anchor)
                ranking = self.bm25.rank(self.query_expansion(query, anchor, 0), 20)
                ranking = [doc for doc in ranking if doc not in path]
                branches.append((path, ranking))
                better = next((doc for doc in ranking if doc not in visited
                               and self.titles[doc] not in titles), None)
                if better is not None:
                    next_frontier.append(path + (better,))
                    titles.add(self.titles[better])
                names, _ = self.expansions(anchor)
                if turn == 0 and j < 2 and len(names) > 1:
                    alternative = self.bm25.rank(self.query_expansion(query, anchor, 1), 20)
                    branches.append((path, [doc for doc in alternative if doc not in path]))
            frontier = next_frontier
        return branches

    def pool(self, chosen, raw, dense, query):
        if chosen == "bm25":
            return raw, []
        if chosen == "dense":
            return dense, []
        if chosen == "hybrid":
            return fuse(((raw, 1.0), (dense, 1.0)), POOL), []
        use_dense = chosen.startswith("hybrid")
        primary = fuse(((raw, 1.0), (dense, 1.0)), POOL) if use_dense else raw
        trace = self.traces(primary, query, int(chosen[-1]) - 1)
        score = defaultdict(float)
        bridge = defaultdict(float)
        for i, doc in enumerate(primary):
            score[doc] = 1.0 / (8 + i)
        for path, rank in trace:
            for i, doc in enumerate(rank):
                bridge[doc] = max(bridge[doc], 0.72 / (8 + i) / (1 + 0.16 * (len(path) - 1)))
        order = sorted(score.keys() | bridge.keys(), key=lambda doc: (-(score[doc] + bridge[doc]), doc))
        prefix = raw[:8] + (dense[:5] if use_dense else [])
        path_tops = [rank[0] for _, rank in trace if rank]
        retained = unique(prefix + path_tops + order)[:POOL]
        return sorted(retained, key=lambda doc: (-(score[doc] + bridge[doc]), doc)), trace

    def candidates(self, pool, raw, dense, traces):
        allowed = set(pool)
        seen = set()
        candidates = []

        def offer(prefix, ranking=pool):
            proposed = unique(d for d in [*prefix, *ranking, *pool] if d in allowed)[:BUDGET]
            signature = tuple(sorted(proposed))
            if signature not in seen:
                seen.add(signature)
                candidates.append(proposed)

        def diversify(prefix, ranking, penalty):
            selected = unique(d for d in prefix if d in allowed)[:BUDGET]
            remaining = unique(d for d in [*ranking, *pool] if d in allowed and d not in selected)
            title_counts = Counter(self.titles[doc] for doc in selected)
            ranks = {doc: i for i, doc in enumerate(remaining)}
            while len(selected) < BUDGET:
                chosen = min(remaining, key=lambda doc: ranks[doc] + penalty * title_counts[self.titles[doc]])
                remaining.remove(chosen)
                selected.append(chosen)
                title_counts[self.titles[chosen]] += 1
            offer(selected)

        offer(pool[:BUDGET])
        offer([], raw)
        offer([], dense)
        for penalty in (3, 10, 30):
            diversify([], pool, penalty)
        for path, rank in traces:
            diversify(list(path) + rank[:1], pool, 12)
        for path, rank in traces:
            offer(list(path) + rank[:2])
        for anchor in pool[2:13]:
            diversify([anchor], pool, 8)
        for pos, doc in enumerate(pool[5:]):
            incumbent = pool[:BUDGET].copy()
            incumbent[pos % BUDGET] = doc
            offer(incumbent)
            if len(candidates) >= CANDIDATES:
                break
        return candidates[:CANDIDATES]


def init_worker(retriever, variants):
    global RETRIEVER, METHODS
    RETRIEVER, METHODS = retriever, variants


def retrieve_one(item):
    query, dense, dense_ms = item
    start = perf_counter()
    weights = dict.fromkeys(sorted(set(tokens(query["question"]))), 1.0)
    raw = RETRIEVER.bm25.rank(weights)
    bm25_time = (perf_counter() - start) * 1000
    pools = {}
    for variant in METHODS:
        begin = perf_counter()
        pool, paths = RETRIEVER.pool(variant, raw, dense, weights)
        sets = RETRIEVER.candidates(pool, raw, dense, paths)
        wall = (perf_counter() - begin) * 1000
        upstream = (0.0 if variant == "dense" else bm25_time)
        upstream += dense_ms if variant.startswith(("dense", "hybrid")) else 0.0
        pools[variant] = {"pool": pool, "sets": sets, "cpu_ms": wall + upstream,
                          "path_count": len(paths)}
    return {"id": query["id"], "bm25": raw, "bm25_ms": bm25_time,
            "dense_ms": dense_ms, "variants": pools}


def retrieve(work, out, split, workers, mode, frozen=None):
    docs = read_jsonl(work / "corpus.jsonl")
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    dense_path = out / f"{split}.dense.npz"
    if dense_path.exists():
        with np.load(dense_path) as data:
            dense = data["ranks"].tolist()
            dense_ms = float(data["encoder_search_ms_per_query"])
    else:
        dense = [None] * len(queries)
        dense_ms = 0.0
    if frozen:
        frozen_variant = read_json(frozen)["variant"]
        variants = (frozen_variant,) if split == "train" else VARIANTS
    else:
        variants = VARIANTS
    if not dense_path.exists() and mode != "bm25":
        raise FileNotFoundError(dense_path)
    if mode == "bm25":
        variants = ("bm25",)
        dense = [[] for _ in queries]
        dense_ms = 0.0
    start = perf_counter()
    retriever = Retriever(docs)
    print(f"{split}: indexed {len(docs)} passages in {perf_counter() - start:.2f}s; variants {variants}", flush=True)
    with mp.get_context("fork").Pool(workers, init_worker, (retriever, variants)) as pool:
        stream = pool.imap(retrieve_one, ((q, d, dense_ms) for q, d in zip(queries, dense, strict=True)), chunksize=8)
        write_jsonl(out / f"{split}.{mode}.retrieval.jsonl", stream)
    print(json.dumps({"split": split, "variants": variants, "questions": len(queries),
                      "wall_seconds": perf_counter() - start}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("split", choices=("train", "tune", "dev"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mode", choices=("bm25", "all"), default="all")
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    retrieve(args.work, args.out, args.split, args.workers, args.mode, args.frozen)
