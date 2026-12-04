"""Compare forward and reverse title links for recovering missing evidence."""

import argparse
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import read_jsonl, write_json
from .experiment import align, candidate_table
from .literature_embed import doc_vectors
from .literature_retrieval import BridgeIndex
from .multibridge_retrieve import interleave
from .settings import POOL


ADDITIONS = 8
ROOTS = 8
CHILDREN = 5


class ArticleNeighbors(BridgeIndex):
    def __init__(self, docs, bank):
        super().__init__(docs, bank)
        self.incoming = defaultdict(list)
        for doc in range(len(docs)):
            for title in self.doc_links(doc):
                self.incoming[title].append(doc)

    def around(self, doc, reverse):
        if reverse:
            incoming = self.incoming[self.titles[doc]]
            return incoming if len(incoming) <= 500 else []
        return [child for title in self.doc_links(doc) for child in self.article_docs[title]]

    def ranked(self, source, query, reverse):
        origin = self.titles[source]
        ids = list(dict.fromkeys(d for d in self.around(source, reverse) if self.titles[d] != origin))
        if not ids:
            return []
        key = .84 * query + .16 * self.bank[source]
        relevance = self.bank[ids] @ key
        order = np.argsort(-relevance, kind="stable")[:CHILDREN + 4]
        return [(ids[j], float(relevance[j])) for j in order]


def setup(index):
    global INDEX
    INDEX = index


def explore(item):
    row, incumbent, query = item
    base = row["variants"]["both"]
    pool = base["pool"]
    pinned = set(incumbent["set"])
    seeds = []
    seen_titles = set()
    for doc in dict.fromkeys([*incumbent["set"], *pool[:16]]):
        title = INDEX.titles[doc]
        if title and title not in seen_titles:
            seeds.append(doc)
            seen_titles.add(title)
        if len(seeds) == ROOTS:
            break
    forward = defaultdict(float)
    backward = defaultdict(float)
    for root in seeds:
        for reverse, target in ((False, forward), (True, backward)):
            for child, weight in INDEX.ranked(root, query, reverse):
                target[child] = max(target[child], weight)
    head = sorted(set(forward) | set(backward), key=lambda d: (-max(forward.get(d, 0), backward.get(d, 0)), d))[:6]
    deep = defaultdict(float)
    for child in head:
        for reverse in (False, True):
            for doc, weight in INDEX.ranked(child, query, reverse):
                deep[doc] = max(deep[doc], weight)
    bank = set(pool)

    def order(candidates):
        return sorted((d for d in candidates if d not in bank), key=lambda d: (-candidates[d], d))

    comparison = {"prior": base}
    for name, candidates in {
        "links_forward": order(forward),
        "links_bidirectional": interleave([order(forward), order(backward), order(deep)]),
    }.items():
        new = candidates[:ADDITIONS]
        evicted = set([d for d in reversed(pool) if d not in pinned][:len(new)])
        remaining = [d for d in pool if d not in evicted]
        merged = [*remaining[:18], *new, *remaining[18:]]
        assert len(set(merged)) == POOL
        keep = [g for g in base["sets"] if set(g).issubset(merged)]
        comparison[name] = {**base, "pool": merged, "sets": keep or [incumbent["set"]]}
    return {"id": row["id"], "variants": comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "reference", "incumbent", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    started = perf_counter()
    split = "tune"
    docs = read_jsonl(args.work / "corpus.jsonl")
    index = ArticleNeighbors(docs, doc_vectors(args.cache).astype(np.float32))
    comparison = read_jsonl(args.reference / f"{split}.lit.retrieval.jsonl")
    incumbent = read_jsonl(args.incumbent)
    with np.load(args.cache / f"{split}.qwen.npz") as source:
        q = source["vectors"].astype(np.float32)
    with mp.get_context("fork").Pool(args.workers, setup, (index,)) as workers:
        rows = list(workers.imap(explore, ((r, s, v) for (r, s), v in zip(align(comparison, incumbent), q, strict=True)),
                                 chunksize=8))
    result = candidate_table(rows, read_jsonl(args.work / f"{split}.labels.jsonl"))
    write_json(args.output, {"settings": {"additions": ADDITIONS, "roots": ROOTS, "workers": args.workers},
                             "results": result, "seconds": perf_counter() - started})
    print("LINKS_PILOT_COMPLETE", {k: {h: v[h]["pool_complete"] for h in ("all","3","4")} for k,v in result.items()},
          flush=True)


if __name__ == "__main__":
    main()

