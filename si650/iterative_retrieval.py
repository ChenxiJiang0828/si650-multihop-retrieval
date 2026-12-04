"""Compare two- and three-anchor dense continuation under the same result-pool budget."""

import argparse
from itertools import combinations
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .bridge_retriever import BridgeEncoder, NEGATIVES, TEMPERATURE
from .data import read_jsonl, write_json, write_jsonl
from .encode import batches, write_npz
from .experiment import align, candidate_table
from .literature_embed import doc_vectors
from .literature_retrieval import BridgeIndex
from .paths import query_weights
from .retrieval import unique
from .settings import POOL


HISTORY_VARIANTS = ("both", "transfer_two", "trained_two", "trained_three")
VARIANTS = (*HISTORY_VARIANTS, "latent")
SEED = 112407
BATCH = 256
EPOCHS = 5
PATHS = 10
DEEP_PATHS = 5
DEPTH = 16
KEEP = 24


def history_vector(bank, ids):
    valid = (ids >= 0).unsqueeze(-1)
    return F.normalize((bank[ids.clamp_min(0)].float() * valid).sum(-2), dim=-1)


def load_bridge(path):
    state = torch.load(path, weights_only=True, map_location="cuda")
    model = BridgeEncoder(state["dimension"]).to("cuda")
    model.load_state_dict(state["model"])
    return model.eval(), state["dimension"]


def fit_data(work, previous, cache):
    labels = read_jsonl(work / "train.labels.jsonl")
    records = read_jsonl(previous / "train.lit.retrieval.jsonl")
    with np.load(cache / "train.qwen.npz") as arrays:
        rankings = arrays["ranks"].tolist()
        queries = arrays["vectors"].astype(np.float32)
    qids, histories, docs, targets, valid = [], [], [], [], []
    for i, ((row, label), ranking) in enumerate(zip(align(records, labels), rankings, strict=True)):
        required = label["gold"]
        present = set(required)
        pooled = row["variants"]["both"]["pool"]
        negatives = unique(d for ds in zip(pooled, ranking) for d in ds if d not in present)[:NEGATIVES]
        assert len(negatives) == NEGATIVES
        passages = required + negatives
        padded = passages + [-1] * (4 + NEGATIVES - len(passages))
        clean = [subset for depth in range(2, len(required)) for subset in combinations(required, depth)]
        noisy = [(d, negatives[(i + 3 * k) % 12]) for k, d in enumerate(required)]
        for anchors in clean + noisy:
            excluded = set(anchors)
            qids.append(i)
            histories.append([*anchors, *([-1] * (3 - len(anchors)))])
            docs.append(padded)
            targets.append([d in present and d not in excluded for d in padded])
            valid.append([d >= 0 and d not in excluded for d in padded])
    arrays = (queries, qids, histories, docs, targets, valid)
    return [torch.as_tensor(np.asarray(a), device="cuda") for a in arrays]


def fit(work, cache, previous, out):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    bank = torch.from_numpy(doc_vectors(cache)).to("cuda")
    query, qids, histories, docs, targets, valid = fit_data(work, previous, cache)
    model, dimension = load_bridge(previous / "bridge_adapter.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.01)
    losses, updates = [], 0
    start = perf_counter()
    model.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(qids))
        scores = []
        for batch in batches(len(order), BATCH):
            idx = order[batch]
            history = history_vector(bank, histories[idx])
            transformed = model(query[qids[idx]], history)
            candidates = bank[docs[idx].clamp_min(0)].float()
            logits = (candidates @ transformed[:, :, None]).squeeze(-1) / TEMPERATURE
            support = targets[idx]
            gain = logits.masked_fill(~support, 0).sum(-1) / support.sum(-1)
            loss = (torch.logsumexp(logits.masked_fill(~valid[idx], -torch.inf), dim=-1) - gain).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            updates += 1
            scores.append(float(loss.detach()))
        losses.append(float(np.mean(scores)))
        print(f"History adapter epoch {epoch+1}/{EPOCHS}: {losses[-1]:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "history_bridge.part"
    torch.save({"model": model.state_dict(), "dimension": dimension}, pending)
    pending.replace(out / "history_bridge.pt")
    write_json(out / "history_fit.json", {
        "fit_questions": len(query), "states": len(qids), "epochs": EPOCHS, "batch": BATCH,
        "updates": updates, "seed": SEED, "losses": losses, "seconds": perf_counter()-start,
    })


def seed_pairs(anchors, routes, titles, pool):
    rank = {doc: i for i, doc in enumerate(pool)}
    paths = {}
    for parent_rank, (root, next_docs) in enumerate(zip(anchors[1:], routes[1:], strict=True)):
        children = set()
        for child_rank, child in enumerate(next_docs[:12]):
            title = titles[child]
            if title == titles[root] or title in children:
                continue
            children.add(title)
            key = tuple(sorted((root, child)))
            value = (child_rank + 0.35 * parent_rank + 0.025 * rank.get(child, POOL), (root, child))
            paths[key] = min(paths.get(key, value), value)
            if len(children) == 2:
                break
    ordered = [path for _, path in sorted(paths.values())]
    if not ordered:
        ordered = [(pool[0], pool[1])]
    return (ordered + [ordered[0]] * PATHS)[:PATHS]


def seed_triples(paths, routes, titles):
    sequences = []
    for path, ranking in zip(paths, routes, strict=True):
        used = {titles[i] for i in path}
        for doc in ranking:
            if titles[doc] not in used:
                sequences.append((*path, doc))
                break
    sequences = unique(sequences)
    if not sequences:
        sequences = [(*paths[0], -1)]
    return (sequences + [sequences[0]] * DEEP_PATHS)[:DEEP_PATHS]


@torch.inference_mode()
def search(model, bank, query, paths):
    hits = []
    for block in batches(len(query), 24):
        anchors = torch.from_numpy(paths[block]).to("cuda")
        q = query[block, None].expand(-1, anchors.shape[1], -1)
        transformed = model(q, history_vector(bank, anchors)).half()
        scores = transformed.flatten(0, 1) @ bank.T
        visited = anchors.flatten(0, 1)
        # Replace the padding by an already excluded document before scattering.
        excluded = torch.where(visited >= 0, visited, visited[:, :1])
        scores.scatter_(1, excluded, -torch.inf)
        order = scores.topk(DEPTH, dim=-1).indices.reshape(len(anchors), anchors.shape[1], DEPTH)
        hits.append(order.cpu().numpy().astype(np.int32))
    return np.concatenate(hits)


def route_search(work, cache, prior_cache, previous, out, split, variants):
    start = perf_counter()
    docs = read_jsonl(work / "corpus.jsonl")
    titles = [row["title"].casefold() for row in docs]
    records = read_jsonl(previous / f"{split}.lit.retrieval.jsonl")
    with np.load(prior_cache / f"{split}.qwen.npz") as arrays:
        query = torch.from_numpy(arrays["vectors"].astype(np.float32)).to("cuda")
    with np.load(prior_cache / f"{split}.bridge.npz") as arrays:
        paths = np.asarray([seed_pairs(anchors, routes, titles, row["variants"]["both"]["pool"])
                            for anchors, routes, row in zip(arrays["anchors"].tolist(), arrays["ranks"].tolist(),
                                                            records, strict=True)])
    bank = torch.from_numpy(doc_vectors(prior_cache)).to("cuda")
    output = {"pairs": paths}
    if "transfer_two" in variants:
        model, _ = load_bridge(previous / "bridge_adapter.pt")
        output["transfer_two"] = search(model, bank, query, paths)
    if {"trained_two", "trained_three"}.intersection(variants):
        model, _ = load_bridge(out / "history_bridge.pt")
        output["trained_two"] = search(model, bank, query, paths)
        if "trained_three" in variants:
            triples = np.asarray([seed_triples(p, order.tolist(), titles)
                                  for p, order in zip(paths.tolist(), output["trained_two"], strict=True)])
            output["triples"] = triples
            output["trained_three"] = search(model, bank, query, triples)
    write_npz(cache / f"{split}.history.npz", **output)
    print(f"{split}: searched {len(query)} questions with {variants} in {perf_counter()-start:.1f}s", flush=True)


def merge_pool(original, routes):
    initial = {d: 1 / (8 + i) for i, d in enumerate(original)}
    positions = {d: i for i, d in enumerate(original)}
    added, endpoints = {}, []
    for path, neighbors in routes:
        anchor = min((positions.get(d, POOL) for d in path), default=0)
        confidence = 0.65 + 0.35 / (1 + anchor / 8)
        weight = (0.54 if len(path) <= 2 else 0.41) * confidence
        for rank, doc in enumerate(neighbors):
            added[doc] = max(added.get(doc, 0), weight / (7 + rank))
        next_doc = next((d for d in neighbors[:4] if d not in initial), None)
        if next_doc is not None:
            endpoints.append(next_doc)
    candidates = initial.keys() | added.keys()

    def key(d):
        return -(initial.get(d, 0) + added.get(d, 0)), d

    reserved = sorted(unique(endpoints), key=key)[:6]
    selected = unique(original[:KEEP] + reserved + sorted(candidates, key=key))[:POOL]
    return sorted(selected, key=key), len(candidates)


def init_worker(index, variants):
    global ENGINE, REQUESTED
    ENGINE, REQUESTED = index, variants


def rebuild_one(item):
    question, row, dense, vector, anchors, leading, pairs, triples, routes = item
    raw = row["bm25"]
    original = row["variants"]["both"]
    result = {}
    if "both" in REQUESTED:
        result["both"] = original
    q = query_weights(question["question"])
    initial, lexical = ENGINE.pool("hybrid2", raw, dense, q)
    traces = lexical + ENGINE.title_routes(question["question"], initial, vector)
    traces += [((a,) if a >= 0 else (), docs) for a, docs in zip(anchors, leading, strict=True)]
    for name in REQUESTED:
        if name == "both":
            continue
        start = perf_counter()
        if name == "latent":
            extra = [((), seq) for seq in routes[name]]
        elif name == "trained_three":
            extra = list(zip(pairs, routes["trained_two"], strict=True))
            extra.extend((tuple(d for d in path if d >= 0), seq)
                         for path, seq in zip(triples, routes[name], strict=True))
        else:
            extra = list(zip(pairs, routes[name], strict=True))
        pool, offered = merge_pool(original["pool"], extra)
        followed = traces + extra
        simple = ENGINE.candidates(pool, raw, dense, followed)
        sets = ENGINE.coverage_candidates(pool, raw, dense, followed, simple, q)
        result[name] = {"pool": pool, "sets": sets, "redirects": len(extra), "pre_pool_size": offered,
                        "cpu_ms": (perf_counter()-start) * 1000}
    return {"id": row["id"], "bm25": raw, "bm25_ms": row["bm25_ms"],
            "qwen_dense": dense, "variants": result}


def rebuild(work, cache, prior_cache, previous, out, split, variants, workers):
    start = perf_counter()
    rows = read_jsonl(previous / f"{split}.lit.retrieval.jsonl")
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    index = BridgeIndex(read_jsonl(work / "corpus.jsonl"), doc_vectors(prior_cache).astype(np.float32))
    with np.load(prior_cache / f"{split}.qwen.npz") as data:
        vector, dense = data["vectors"].astype(np.float32), data["ranks"][:, :POOL].tolist()
    with np.load(prior_cache / f"{split}.bridge.npz") as data:
        anchors, leading = data["anchors"].tolist(), data["ranks"].tolist()
    with np.load(cache / f"{split}.history.npz") as data:
        pairs = [list(map(tuple, group)) for group in data["pairs"].tolist()]
        triples = data["triples"].tolist() if "triples" in data else [[] for _ in pairs]
        routes = {k: data[k].tolist() for k in VARIANTS[1:] if k in data}
    args = ((*pair, d, v, a, lead, p, t, {k: r[i] for k, r in routes.items()})
            for i, (pair, d, v, a, lead, p, t) in enumerate(zip(
                align(queries, rows), dense, vector, anchors, leading, pairs, triples, strict=True)))
    with mp.get_context("fork").Pool(workers, init_worker, (index, variants)) as pool:
        write_jsonl(out / f"{split}.lit.retrieval.jsonl", pool.imap(rebuild_one, args, chunksize=8))
    print(f"{split}: materialized {len(rows)} pools per arm in {perf_counter()-start:.1f}s", flush=True)


def summarize_pools(work, out, split):
    rows = read_jsonl(out / f"{split}.lit.retrieval.jsonl")
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    results = candidate_table(rows, labels)
    base = results["both"]["all"]["pool_complete"]
    eligible = [k for k in results if results[k]["all"]["pool_complete"] >= base]
    selected = max(eligible, key=lambda k: (sum(results[k][str(h)]["pool_complete"] for h in (2, 3, 4)),
                                            results[k]["all"]["pool_complete"], -VARIANTS.index(k)))
    write_json(out / f"{split}_history_results.json", {"selected": selected, "systems": results})
    for key, result in results.items():
        print(key, [(h, round(v["pool_complete"]*100, 2), round(v["set_complete"]*100, 2))
                    for h, v in result.items()], flush=True)
    print(f"Selected retrieval arm: {selected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "search", "rebuild", "grade"))
    for option in ("work", "cache", "prior_cache", "previous", "out"):
        parser.add_argument(option, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--variants", nargs="+", default=list(HISTORY_VARIANTS), choices=VARIANTS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.work, args.prior_cache, args.previous, args.out)
    elif args.stage == "search":
        route_search(args.work, args.cache, args.prior_cache, args.previous, args.out, args.split, args.variants)
    elif args.stage == "rebuild":
        rebuild(args.work, args.cache, args.prior_cache, args.previous, args.out, args.split, args.variants, args.workers)
    else:
        summarize_pools(args.work, args.out, args.split)
