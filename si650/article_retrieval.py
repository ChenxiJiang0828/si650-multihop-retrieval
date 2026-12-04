"""Coarse-to-fine article retrieval and query-aware cross-article expansion."""

import argparse
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, candidate_table, slices, summarize, support_metrics
from .literature_embed import doc_vectors
from .literature_retrieval import BridgeIndex
from .paths import query_weights
from .retrieval import unique
from .settings import POOL, SEEDS


MODES = ("coarse", "linked")
NEW_TITLES = 10
NEIGHBOR_LIMIT = 48


class ArticleIndex(BridgeIndex):
    def __init__(self, docs, bank):
        super().__init__(docs, bank)
        self.groups = list(self.article_docs.values())
        self.name_to_group = {title: i for i, title in enumerate(self.article_docs)}
        self.doc_to_group = [self.name_to_group.get(title, -1) for title in self.titles]
        pooled = np.stack([bank[group].mean(axis=0) for group in self.groups])
        self.centroids = pooled / np.linalg.norm(pooled, axis=-1, keepdims=True).clip(1e-6)
        self.edges = []

    def install_edges(self, mentions):
        graph = [dict() for _ in self.groups]
        for doc, named_titles in enumerate(mentions):
            article = self.doc_to_group[doc]
            if article == -1:
                continue
            for title in named_titles:
                target = self.name_to_group[title]
                graph[article].setdefault(target, (doc, 1.0))
                # The target can contain evidence that refers back to the seed.
                graph[target].setdefault(article, (doc, 0.8))
        degree_scale = (1 + np.asarray([len(row) for row in graph])) ** -0.14
        for neighbors in graph:
            ranked = sorted(neighbors, key=lambda dst: (-neighbors[dst][1] * degree_scale[dst], dst))
            dsts = np.asarray(ranked[:NEIGHBOR_LIMIT], dtype=np.int32)
            witness = np.asarray([neighbors[dst][0] for dst in dsts], dtype=np.int32)
            strength = np.asarray([neighbors[dst][1] * degree_scale[dst] for dst in dsts], dtype=np.float32)
            self.edges.append((dsts, witness, strength))

    def article_passage(self, article, vector, question_terms, existing):
        candidates = self.groups[article]
        values = self.bank[candidates] @ vector
        overlap = [sum(w for term, w in question_terms if term in self.terms(doc)) for doc in candidates]
        order = np.argsort(-(values + 0.10 * np.asarray(overlap)), kind="stable")
        return next((candidates[i] for i in order if candidates[i] not in existing), candidates[order[0]])

    def traverse(self, roots, vector):
        frontier = [(self.doc_to_group[d], (d,), 1 / (1 + 0.1 * i)) for i, d in enumerate(roots)]
        found = {}
        for depth in (0, 1):
            following = []
            for origin, path, reliability in frontier:
                if origin < 0:
                    continue
                articles, witnesses, strengths = self.edges[origin]
                if len(articles) == 0:
                    continue
                match = 0.58 * (self.centroids[articles] @ vector) + 0.42 * (self.bank[witnesses] @ vector)
                priority = strengths * (0.20 + match.clip(0.0, 1.0)) * reliability
                for index in np.argsort(-priority, kind="stable")[:4]:
                    destination = int(articles[index])
                    if destination in {self.doc_to_group[d] for d in path}:
                        continue
                    witness = int(witnesses[index])
                    score = float(priority[index])
                    prior = found.get(destination)
                    if prior is None or score > prior[0]:
                        found[destination] = (score, path)
                    if depth == 0:
                        child = witness if self.doc_to_group[witness] == destination else self.groups[destination][0]
                        following.append((destination, (*path, child), score * 1.6))
            frontier = sorted(following, key=lambda item: (-item[2], item[0]))[:8]
        return found

    def broaden(self, old, query, vector, coarse, anchors, dense_routes, modes):
        prior = old["variants"]["both"]
        original = prior["pool"]
        raw, dense = old["bm25"], old["qwen_dense"]
        weights = query_weights(query)
        informative = sorted(weights, key=lambda w: (-self.bm25.idf.get(w, 0.0), w))[:12]
        idf = [max(0.0, self.bm25.idf.get(w, 0.0)) for w in informative]
        terms = list(zip(informative, (s / max(sum(idf), 1) for s in idf), strict=True))
        occupied = {self.doc_to_group[d] for d in original}
        direct = [int(i) for i in coarse if i not in occupied]
        initial, lexical = self.pool("hybrid2", raw, dense, weights)
        base_routes = lexical + self.title_routes(query, initial, vector)
        base_routes += [((a,) if a >= 0 else (), rows) for a, rows in zip(anchors, dense_routes, strict=True)]
        seeds = {}
        for d in original[:28]:
            seeds.setdefault(self.doc_to_group[d], d)
        linked = self.traverse(list(seeds.values())[:10], vector) if "linked" in modes else {}
        results = {"reference": prior}
        for mode in modes:
            start = perf_counter()
            chosen, traces = [], []
            if mode == "linked":
                ordered = sorted(linked, key=lambda dst: (-linked[dst][0], dst))
                chosen = [dst for dst in ordered if dst not in occupied][:7]
            chosen = unique(chosen + direct)[:NEW_TITLES]
            added = [self.article_passage(dst, vector, terms, set(original)) for dst in chosen]
            for dst, d in zip(chosen, added, strict=True):
                path = linked[dst][1] if mode == "linked" and dst in linked else ()
                traces.append((path, [d]))
            pool = original[:20]
            remaining = original[20:POOL - len(added)]
            for i, doc in enumerate(added):
                pool.extend(remaining[i*3:(i+1)*3])
                pool.append(doc)
            pool.extend(remaining[len(added)*3:])
            assert len(set(pool)) == len(pool) == POOL
            routes = base_routes + traces
            standard = self.candidates(pool, raw, dense, routes)
            sets = self.coverage_candidates(pool, raw, dense, routes, standard, weights)
            results[mode] = {"pool": pool, "sets": sets, "new_articles": len(added),
                             "cpu_ms": (perf_counter() - start) * 1000}
        return {"id": old["id"], "bm25": raw, "bm25_ms": old["bm25_ms"],
                "qwen_dense": dense, "variants": results}


def init_worker(index, modes):
    global INDEX, MODES_RUN
    INDEX, MODES_RUN = index, modes


def mention_lookup(doc):
    return INDEX.doc_links(doc)


def one(item):
    return INDEX.broaden(*item, MODES_RUN)


@torch.inference_mode()
def prototypes(index, vectors):
    bank = torch.from_numpy(index.centroids).to("cuda", dtype=torch.float16)
    queries = torch.from_numpy(vectors).to("cuda", dtype=torch.float16)
    result = []
    for block in batches(len(queries), 48):
        result.extend((queries[block] @ bank.T).topk(96, dim=-1).indices.cpu().tolist())
    return result


def rebuild(work, cache, old, output, split, modes, workers):
    started = perf_counter()
    docs = read_jsonl(work / "corpus.jsonl")
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    earlier = read_jsonl(old / f"{split}.lit.retrieval.jsonl")
    index = ArticleIndex(docs, doc_vectors(cache).astype(np.float32))
    if "linked" in modes:
        with mp.get_context("fork").Pool(workers, init_worker, (index, modes)) as workers_pool:
            mentions = workers_pool.map(mention_lookup, range(len(docs)), chunksize=256)
        index.install_edges(mentions)
    with np.load(cache / f"{split}.qwen.npz") as data:
        vectors = data["vectors"].astype(np.float32)
    if len(vectors) != len(questions):
        raise ValueError("Embedding and question counts differ")
    coarse = prototypes(index, vectors)
    with np.load(cache / f"{split}.bridge.npz") as data:
        anchors, neighbors = data["anchors"].tolist(), data["ranks"].tolist()
    pairs = ((r, q["question"]) for r, q in align(earlier, questions))
    args = ((*p, v, coarse_row, a, b) for p, v, coarse_row, a, b in
            zip(pairs, vectors, coarse, anchors, neighbors, strict=True))
    with mp.get_context("fork").Pool(workers, init_worker, (index, modes)) as pool:
        records = list(pool.imap(one, args, chunksize=8))
    for method in modes:
        write_jsonl(output / method / f"{split}.lit.retrieval.jsonl",
                    ({**r, "variants": {"both": r["variants"][method]}} for r in records))
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    metrics = candidate_table(records, labels)
    for method, summary in metrics.items():
        matches = []
        for row, label in align(records, labels):
            needed = {index.titles[d] for d in label["gold"]}
            retrieved = {index.titles[d] for d in row["variants"][method]["pool"]}
            matches.append([float(needed <= retrieved)])
        titles = summarize(np.asarray(matches), labels, ("title_complete",))
        for key in summary:
            summary[key].update(titles[key])
    write_json(output / f"{split}_upstream.json", {"systems": metrics, "article_count": len(index.groups),
                                                   "edges": sum(len(row[0]) for row in index.edges),
                                                   "elapsed_s": perf_counter()-started})
    for mode, data in metrics.items():
        print(mode, [(h, round(s["pool_complete"]*100, 2), round(s["title_complete"]*100, 2),
                      round(s["set_complete"]*100, 2)) for h, s in data.items()], flush=True)


def assess(work, previous, output, split, modes):
    names = ["reference", *modes]
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    gold = [set(row["gold"]) for row in labels]
    variants, baseline = {}, None
    for name in names:
        source = previous if name == "reference" else output / name
        seed = []
        for s in SEEDS:
            records = read_jsonl(source / f"{split}.blend.{s}.jsonl")
            seed.append([support_metrics(g, r["set"]) for g, (r, _) in zip(gold, align(records, labels), strict=True)])
        outcomes = np.asarray(seed).mean(0)
        if baseline is None:
            baseline = outcomes
        variants[name] = {
            "metrics": summarize(outcomes, labels, ("complete", "recall", "f1")),
            "paired": {h: paired_interval(outcomes-baseline, labels, mask) for h, mask in slices(labels).items()
                       if mask.any()},
        }
        print(name, variants[name]["metrics"]["all"], flush=True)
    write_json(output / f"{split}_article_results.json", {"systems": variants})
    if split == "tune":
        minimum = variants["reference"]["metrics"]["all"]["complete"]
        eligible = [name for name in names if variants[name]["metrics"]["all"]["complete"] >= minimum]

        def priority(method):
            rows = variants[method]["metrics"]
            return (sum(rows[str(i)]["complete"] for i in (2, 3, 4))/3,
                    rows["all"]["complete"], rows["all"]["recall"])

        chosen = max(eligible, key=priority)
        write_json(output / "article_lock.json", {"chosen": chosen, "eligible": eligible,
                    "rule": "calibration macro Complete@5 with overall at least the reference"})
        print(f"Article experiment selected: {chosen}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("retrieve", "assess"))
    for arg in ("work", "cache", "previous", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "retrieve":
        rebuild(args.work, args.cache, args.previous, args.out, args.split, args.modes, args.workers)
    else:
        assess(args.work, args.previous, args.out, args.split, args.modes)
