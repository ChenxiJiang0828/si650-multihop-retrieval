"""Compare multi-path retrieval and coverage-aware set search at fixed budgets."""

import argparse
from collections import defaultdict
from itertools import combinations
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import document_text, read_json, read_jsonl, tokens, write_json, write_jsonl
from .experiment import candidate_table
from .retrieval import Retriever, fuse, unique
from .settings import BUDGET, CANDIDATES, POOL


OPTIONS = ("hybrid2", "hybrid2-coverage", "paths", "paths-coverage")
POSITION_PAIRS = tuple(combinations(range(BUDGET), 2))


class PathRetriever(Retriever):
    def __init__(self, docs):
        super().__init__(docs)
        self.term_cache = {}

    def terms(self, doc):
        if doc not in self.term_cache:
            self.term_cache[doc] = set(tokens(document_text(self.docs[doc])))
        return self.term_cache[doc]

    def branch_search(self, path, question, alternate):
        weights = self.query_expansion(question, path[-1], alternate)
        asked = set(question)
        seen_titles = set().union(*(set(self.titles[doc].split()) for doc in path))
        for word in asked & seen_titles:
            weights[word] *= 0.5
        return [doc for doc in self.bm25.rank(weights, 20) if doc not in path]

    def path_pool(self, question, raw, dense):
        initial = fuse(((raw, 1.0), (dense, 1.0)), POOL)
        roots = []
        root_titles = set()
        for doc in unique(initial[:3] + raw[:5] + dense[:5] + initial[:12]):
            if self.titles[doc] not in root_titles:
                roots.append(doc)
                root_titles.add(self.titles[doc])
            if len(roots) == 5:
                break

        routes = []
        continuations = []
        for root_no, root in enumerate(roots):
            routes_to_try = 2 if root_no < 3 and len(self.expansions(root)[0]) > 1 else 1
            for alternate in range(routes_to_try):
                branch = (root,)
                found = self.branch_search(branch, question, alternate)
                routes.append((branch, found))
                used_titles = {self.titles[root]}
                for rank, doc in enumerate(found[:7]):
                    title = self.titles[doc]
                    if title in used_titles:
                        continue
                    used_titles.add(title)
                    continuations.append((rank + root_no * 0.3 + alternate * 0.2, (root, doc)))
                    if len(used_titles) == 3:
                        break

        visited = set()
        root_usage = defaultdict(int)
        for _, path in sorted(continuations):
            root, endpoint = path
            title = self.titles[endpoint]
            if title in visited or root_usage[root] >= 2:
                continue
            visited.add(title)
            root_usage[root] += 1
            routes.append((path, self.branch_search(path, question, 0)))
            if len(visited) == 5:
                break

        score = defaultdict(float)
        for rank, doc in enumerate(initial):
            score[doc] += 1.0 / (8 + rank)
        branch_scores = defaultdict(list)
        for path, ranking in routes:
            for rank, doc in enumerate(ranking):
                branch_scores[doc].append((0.78 if len(path) == 1 else 0.65) / (7 + rank))
        for doc, scores in branch_scores.items():
            scores.sort(reverse=True)
            score[doc] += scores[0] + (0.25 * scores[1] if len(scores) > 1 else 0.0)

        # Preserve independent answers before filling the remaining budget with route-aware scores.
        nominated = initial[:10] + raw[:5] + dense[:5] + roots
        nominated += [ranking[0] for _, ranking in routes if ranking]
        order = sorted(score, key=lambda doc: (-score[doc], doc))
        allowed = unique(nominated + order)[:POOL]
        return sorted(allowed, key=lambda doc: (-score[doc], doc)), routes

    def coverage_candidates(self, pool, raw, dense, routes, initial, question):
        index = {doc: i for i, doc in enumerate(pool)}
        importance = 1.2 / np.sqrt(1 + np.arange(POOL))
        for order in (raw, dense):
            for rank, doc in enumerate(order):
                if doc in index:
                    importance[index[doc]] += 0.14 / np.sqrt(rank + 1)
        terms = sorted(question, key=lambda term: (-self.bm25.idf.get(term, 0.0), term))[:12]
        coverage = np.asarray([[term in self.terms(doc) for term in terms] for doc in pool], dtype=bool)
        term_weights = np.asarray([self.bm25.idf.get(term, 0.0) for term in terms])
        term_weights /= max(term_weights.sum(), 1.0)
        duplicates = np.equal.outer([self.titles[i] for i in pool], [self.titles[i] for i in pool])
        links = np.zeros((POOL, POOL))
        templates = []
        for path, order in routes:
            roots = [index[doc] for doc in path if doc in index]
            for rank, doc in enumerate(order[:7]):
                if doc in index and index[doc] not in roots:
                    child = index[doc]
                    for parent in roots:
                        links[parent, child] = max(links[parent, child], 1 / (1 + rank / 3))
                        links[child, parent] = links[parent, child]
                    if roots and rank < 3:
                        templates.append(tuple(sorted((roots[-1], child))))
            if len(roots) > 1:
                templates.append(tuple(sorted(roots[-2:])))
        # Try anchor pairs from separated rank bands, plus links supplied by search routes.
        templates.extend((a, b) for a, b in zip(range(2, 18), range(23, 55, 2), strict=True))
        templates = unique(templates)
        proposals = [tuple(sorted(index[doc] for doc in row)) for row in initial[:8]]
        prefix_groups = [np.arange(POOL, dtype=np.int16)[:, None]]
        if templates:
            prefix_groups.append(np.asarray(templates, dtype=np.int16))

        for choices in prefix_groups:
            while choices.shape[1] < BUDGET:
                used = coverage[choices].any(axis=1)
                marginal = ((~used) * term_weights) @ coverage.T
                affinity = links[choices].max(axis=1)
                overlap = duplicates[choices].sum(axis=1)
                values = importance + 0.85 * marginal + 0.55 * affinity - 0.25 * overlap
                values[np.arange(len(choices))[:, None], choices] = -np.inf
                choices = np.column_stack((choices, values.argmax(axis=1)))
            proposals.extend(tuple(sorted(map(int, row))) for row in choices)

        proposals = unique(proposals)
        if len(proposals) < CANDIDATES:
            proposals = unique(proposals + [tuple(sorted(index[doc] for doc in row)) for row in initial])
        options = np.asarray(proposals)
        left, right = np.asarray(POSITION_PAIRS).T
        a, b = options[:, left], options[:, right]
        quality = importance[options].mean(axis=1) + 0.19 * links[a, b].sum(axis=1)
        quality += 0.42 * (coverage[options].any(axis=1) @ term_weights)

        chosen = list(range(4))
        eligible = np.ones(len(options), dtype=bool)
        eligible[chosen] = False
        seen_docs = np.bincount(options[chosen].ravel(), minlength=POOL)
        seen_pairs = np.zeros((POOL, POOL), dtype=np.int32)
        np.add.at(seen_pairs, (a[chosen], b[chosen]), 1)

        while len(chosen) < CANDIDATES:
            new_docs = (1 + seen_docs[options]) ** -0.65
            new_pairs = (1 + seen_pairs[a, b]) ** -0.65
            utility = 0.42 * quality + 0.78 * new_docs.mean(axis=1) + 0.38 * new_pairs.mean(axis=1)
            utility[~eligible] = -np.inf
            pick = int(utility.argmax())
            eligible[pick] = False
            chosen.append(pick)
            seen_docs[options[pick]] += 1
            np.add.at(seen_pairs, (a[pick], b[pick]), 1)
        # Keep the pool order inside sets. The trained heads operate on an unordered set.
        return [[pool[i] for i in options[j]] for j in chosen]

    def variants(self, raw, dense, question, requested):
        results = {}
        for name in ("hybrid2", "paths"):
            only = name + "-coverage"
            if name not in requested and only not in requested:
                continue
            start = perf_counter()
            if name == "hybrid2":
                pool, paths = self.pool(name, raw, dense, question)
            else:
                pool, paths = self.path_pool(question, raw, dense)
            pool_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            old_sets = self.candidates(pool, raw, dense, paths)
            old_ms = (perf_counter() - start) * 1000
            if name in requested:
                results[name] = {"pool": pool, "sets": old_sets,
                                 "cpu_ms": pool_ms + old_ms, "path_count": len(paths)}
            if only in requested:
                start = perf_counter()
                spread = self.coverage_candidates(pool, raw, dense, paths, old_sets, question)
                results[only] = {"pool": pool, "sets": spread, "path_count": len(paths),
                                 "cpu_ms": pool_ms + old_ms + (perf_counter() - start) * 1000}
        return results


def query_weights(question):
    return dict.fromkeys(sorted(set(tokens(question))), 1.0)


def init_worker(engine, variants):
    global ENGINE, REQUESTED
    ENGINE, REQUESTED = engine, variants


def retrieve_one(item):
    query, dense, dense_ms = item
    start = perf_counter()
    weights = query_weights(query["question"])
    raw = ENGINE.bm25.rank(weights)
    bm25_ms = (perf_counter() - start) * 1000
    variants = ENGINE.variants(raw, dense, weights, REQUESTED)
    for record in variants.values():
        record["cpu_ms"] += bm25_ms + dense_ms
    return {"id": query["id"], "bm25": raw, "bm25_ms": bm25_ms,
            "dense_ms": dense_ms, "variants": variants}


def retrieve(work, out, split, workers, only):
    requested = tuple(only) if only else OPTIONS
    docs = read_jsonl(work / "corpus.jsonl")
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    with np.load(out / f"{split}.dense.npz") as data:
        dense = data["ranks"].tolist()
        dense_ms = float(data["encoder_search_ms_per_query"])
    engine = PathRetriever(docs)
    start = perf_counter()
    with mp.get_context("fork").Pool(workers, init_worker, (engine, requested)) as pool:
        jobs = ((q, d, dense_ms) for q, d in zip(queries, dense, strict=True))
        write_jsonl(out / f"{split}.all.retrieval.jsonl", pool.imap(retrieve_one, jobs, chunksize=8))
    print(f"{split}: {len(queries)} questions, {requested}, {perf_counter()-start:.1f}s", flush=True)


def freeze(work, out):
    report = score(work, out, "tune")
    pools = ("hybrid2", "paths")
    best_pool = max(pools, key=lambda method: (
        sum(report[method][h]["pool_complete"] for h in ("3", "4")) / 2,
        report[method]["all"]["pool_complete"],
        -pools.index(method)))
    candidates = best_pool, best_pool + "-coverage"
    chosen = max(candidates, key=lambda method: (
        sum(report[method][h]["set_complete"] for h in ("2", "3", "4")) / 3,
        report[method]["all"]["set_complete"],
        -candidates.index(method)))
    write_json(out / "frozen.json", {"variant": chosen, "pool": best_pool,
                                    "rule": "pool: mean 3/4-hop pool completeness; sets: mean hop set completeness; ties: overall then v1",
                                    "selection_split": "group-disjoint calibration within official train",
                                    "pilot": report})
    print(f"Frozen before assessment: {chosen}", flush=True)


def score(work, out, split):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    retrieval = read_jsonl(out / f"{split}.all.retrieval.jsonl")
    report = candidate_table(retrieval, labels)
    write_json(out / f"{split}_coverage.json", report)
    for name, stats in report.items():
        counts = [(hop, round(row["pool_complete"] * 100, 2), round(row["set_complete"] * 100, 2))
                  for hop, row in stats.items()]
        print(name, counts, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "freeze", "score"))
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("train", "tune", "dev", "official_dev"), default="tune")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--only", nargs="+", choices=OPTIONS)
    args = parser.parse_args()
    if args.stage == "retrieve":
        retrieve(args.work, args.out, args.split, args.workers, args.only)
    elif args.stage == "freeze":
        freeze(args.work, args.out)
    else:
        score(args.work, args.out, args.split)
