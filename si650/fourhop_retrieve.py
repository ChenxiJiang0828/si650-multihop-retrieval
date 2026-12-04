"""Retrieve and verify the individual relations in a question trace."""

import argparse
from itertools import islice
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive_retrieval import DEPTH, fused_ranks, phrase
from .data import document_text, read_json, read_jsonl, write_json, write_jsonl
from .encode import batches, bounds
from .experiment import align, candidate_table
from .frontier_relation import TARGET_INSTRUCTION
from .iterative_qwen import QwenScores
from .literature_embed import INSTRUCTION, doc_vectors, load, vectors
from .multibridge_retrieve import interleave, worker_setup
from .paths import PathRetriever, query_weights
from .settings import BUDGET, CANDIDATES, POOL


TARGET_LIMIT = 8
NEW_PER_SLOT = 3
BEAM_WIDTH = 40


def sparse_dense(slot, nearest):
    from .multibridge_retrieve import INDEX, LEXICAL, SCOPE

    sparse = LEXICAL.rank(query_weights(slot["search"]))
    if SCOPE is not None:
        sparse = [SCOPE[d] for d in sparse]
    return fused_ranks(sparse, nearest, INDEX, phrase(slot["anchor_text"]))


def shortlist(item):
    row, prior, nearest = item
    slots = []
    for slot, ranking in zip(row["slots"], nearest, strict=True):
        order = sparse_dense(slot, ranking)
        targets = list(dict.fromkeys([*order[:TARGET_LIMIT], *prior["set"]]))
        if slot["anchor"] is not None and slot["anchor"] not in targets:
            targets.append(slot["anchor"])
        slots.append({**slot, "targets": targets})
    return {"id": row["id"], "slots": slots}


@torch.inference_mode()
def search(work, slots_file, incumbent, cache, metadata, output, scope, workers):
    started = perf_counter()
    slots = read_jsonl(slots_file)
    previous = read_jsonl(incumbent)
    docs = read_jsonl(work / "corpus.jsonl")
    eligible = read_json(scope)["documents"] if scope else None
    queries = [f"Instruct: {INSTRUCTION}\nQuery: {s['search']}" for r in slots for s in r["slots"]]
    ranks = []
    if queries:
        tokenizer, model = load(metadata, cache_dir=cache / "hf/hub")
        embedded = vectors(queries, tokenizer, model, 64)
        bank = doc_vectors(cache)
        tensor = torch.from_numpy(bank if eligible is None else bank[eligible]).to("cuda")
        scope_map = np.asarray(eligible if eligible is not None else np.arange(len(docs)))
        for block in batches(len(embedded), 64):
            logits = torch.from_numpy(embedded[block]).to("cuda") @ tensor.T
            ranks.extend(scope_map[logits.topk(DEPTH, dim=-1).indices.cpu().numpy()].tolist())
        del model, tensor, bank
    replay = iter(ranks)
    per_question = [list(islice(replay, len(row["slots"]))) for row in slots]
    for _ in align(slots, previous):
        pass
    index = PathRetriever(docs)
    lexical = index.bm25 if eligible is None else PathRetriever([docs[i] for i in eligible]).bm25
    with mp.get_context("fork").Pool(workers, worker_setup, (index, lexical, eligible)) as pool:
        rows = list(pool.imap(shortlist, zip(slots, previous, per_question, strict=True), chunksize=12))
    if eligible is not None:
        bank_ids = set(eligible)
        if any(doc not in bank_ids for r in rows for s in r["slots"] for doc in s["targets"]):
            raise ValueError("A trace candidate escaped the declared index")
    write_jsonl(output / "trace.shortlist.jsonl", rows)
    profile = {"questions": len(rows), "slot_queries": len(queries),
               "relation_pairs": sum(len(s["targets"]) for r in rows for s in r["slots"]),
               "indexed_documents": len(docs) if eligible is None else len(eligible),
               "seconds": perf_counter() - started}
    write_json(output / "search.json", profile)
    print("TRACE_SEARCH_COMPLETE", profile, flush=True)


def verify_pairs(work, search_file, receipt, output, shard, shards, batch, reuse):
    rows = read_jsonl(search_file)
    docs = [document_text(r) for r in read_jsonl(work / "corpus.jsonl")]
    start, stop = bounds(len(rows), shard, shards)
    part = rows[start:stop]
    cached = {}
    settings = read_json(receipt)
    if reuse is not None:
        profiles = [read_json(p) for p in sorted(reuse.glob("verification.*.json"))]
        if not profiles or any(p["model"] != settings or p["instruction"] != TARGET_INSTRUCTION for p in profiles):
            raise ValueError("Trace verification settings differ from the stored scores")
        cached = {r["id"]: {s["search"]: s["logits"] for s in r["slots"]}
                  for path in sorted(reuse.glob("verified.*.jsonl")) for r in read_jsonl(path)}
    pairs, locations = [], []
    reused = 0
    for row in part:
        history = cached.get(row["id"], {})
        for slot in row["slots"]:
            slot["logits"] = {}
            known = history.get(slot["search"], {})
            for doc in slot["targets"]:
                key = str(doc)
                if key in known:
                    slot["logits"][key] = known[key]
                    reused += 1
                else:
                    pairs.append(f"<Instruct>: {TARGET_INSTRUCTION}\n<Query>: {slot['search']}\n<Document>: {docs[doc]}")
                    locations.append((slot["logits"], key))
    started = perf_counter()
    if pairs:
        scores = QwenScores(receipt).score(pairs, batch)
        for (target, doc), score in zip(locations, scores, strict=True):
            target[doc] = float(score)
    write_jsonl(output / f"verified.{shard:02d}.jsonl", part)
    write_json(output / f"verification.{shard:02d}.json",
               {"questions": len(part), "pairs": len(pairs) + reused, "reused_pairs": reused,
                "seconds": perf_counter() - started, "model": settings, "instruction": TARGET_INSTRUCTION})


def supported(slot):
    ranks = {doc: rank for rank, doc in enumerate(slot["targets"])}
    return sorted(((int(doc), float(np.tanh(logit / 4))) for doc, logit in slot["logits"].items() if logit > 0),
                  key=lambda item: (-item[1], ranks[item[0]], item[0]))


def fit_pool(prior, refs, slots):
    protected = set().union(*refs)
    protected.update(slot["anchor"] for slot in slots if slot["anchor"] is not None)
    missing = sorted(protected - set(prior))
    old = set(prior) | protected
    additions = interleave([[doc for doc, _ in supported(slot) if doc not in old][:NEW_PER_SLOT] for slot in slots])
    inserted = [*missing, *additions]
    evict = set([doc for doc in reversed(prior) if doc not in protected][:len(inserted)])
    keep = [doc for doc in prior if doc not in evict]
    pool = keep[:18] + inserted + keep[18:]
    if len(set(pool)) != POOL or len(pool) != POOL or not protected.issubset(pool):
        raise ValueError("The enlarged trace pool must retain the incumbent sets within 60 passages")
    return pool, inserted


def joint_proposals(pool, slots, incumbent):
    positions = {d: i for i, d in enumerate(pool)}
    beams = {(frozenset(), frozenset()): 0.0}
    for slot in slots:
        targets = [(d, val) for d, val in supported(slot) if d in positions][:4]
        next_beams = dict(beams)
        for (docs, used), score in beams.items():
            for target, value in targets:
                if target in used:
                    continue
                anchor = slot["anchor"]
                selected = docs | {target} if anchor is None else docs | {target, anchor}
                if len(selected) > BUDGET:
                    continue
                key = (selected, used | {target})
                merit = score + value + .04 * (1 - positions[target] / POOL)
                next_beams[key] = max(merit, next_beams.get(key, 0.))
        order = sorted(next_beams, key=lambda k: (-next_beams[k], tuple(sorted(k[0])), tuple(sorted(k[1]))))
        beams = {k: next_beams[k] for k in order[:BEAM_WIDTH]}
    proposals = []
    for chosen, _ in beams:
        if not chosen:
            continue
        for fill in (incumbent, pool):
            group = list(dict.fromkeys([*sorted(chosen), *fill]))[:BUDGET]
            proposals.append(tuple(sorted(group)))
    return list(dict.fromkeys(proposals))


def build(work, split, reference, signals, previous, method, output):
    baseline = read_jsonl(reference / f"{split}.lit.retrieval.jsonl")
    verified = [r for path in sorted(signals.glob("verified.*.jsonl")) for r in read_jsonl(path)]
    rows = list(align(baseline, verified))
    from .settings import SEEDS

    ref_sets = [[r["set"] for _, r in align(baseline, read_jsonl(previous / f"{split}.{method}.{seed}.jsonl"))]
                for seed in SEEDS]
    records, routes = [], []
    for (before, trace), refs in zip(rows, zip(*ref_sets, strict=True), strict=True):
        base = before["variants"]["both"]
        slots = [s for s in trace["slots"] if supported(s)]
        pool, added = fit_pool(base["pool"], refs, slots)
        bank = set(pool)
        retained = [tuple(sorted(g)) for g in base["sets"] if set(g).issubset(bank)]
        joint = joint_proposals(pool, slots, refs[0])
        guides = interleave([joint, retained])
        seed_orders = [(b, a) for a, b in zip(pool[:10], pool[10:20], strict=True)]
        fallback = [tuple(sorted(list(dict.fromkeys([a, b, *refs[0]]))[:BUDGET])) for a,b in seed_orders]
        fallback += [tuple(sorted(pool[i:i+BUDGET])) for i in range(POOL-BUDGET+1)]
        groups = list(dict.fromkeys([*(tuple(sorted(g)) for g in refs), *guides, *fallback]))[:CANDIDATES]
        if len(groups) != CANDIDATES or any(len(set(g)) != BUDGET or not set(g).issubset(bank) for g in groups):
            raise ValueError("The trace ranker requires 32 valid five-passage proposals")
        state = {**base, "pool": pool, "sets": [list(g) for g in groups]}
        records.append({**before, "variants": {"both": state}})
        routes.append({"id": before["id"], "slots": slots, "added": added, "guided_proposals": len(joint)})
    write_jsonl(output / f"{split}.lit.retrieval.jsonl", records)
    write_jsonl(output / "trace.routes.jsonl", routes)
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    table = [{"id": a["id"], "variants": {"prior": a["variants"]["both"], "traced": b["variants"]["both"]}}
             for a, b in align(baseline, records)]
    profile = {"coverage": candidate_table(table, labels), "pool_additions": sum(len(r["added"]) for r in routes),
               "questions_with_a_positive_slot": sum(bool(r["slots"]) for r in routes)}
    write_json(output / "trace.pool.json", profile)
    print("TRACE_POOL_COMPLETE", {name:{hop: (v["pool_complete"],v["set_complete"])
                                      for hop,v in values.items()} for name,values in profile["coverage"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    search_parser = subparsers.add_parser("search")
    for flag in ("work", "slots", "incumbent", "cache", "metadata", "output"):
        search_parser.add_argument(flag, type=Path)
    search_parser.add_argument("--scope", type=Path)
    search_parser.add_argument("--workers", type=int, default=8)
    score_parser = subparsers.add_parser("score")
    for flag in ("work", "shortlist", "receipt", "output"):
        score_parser.add_argument(flag, type=Path)
    score_parser.add_argument("--shard", type=int, required=True)
    score_parser.add_argument("--shards", type=int, required=True)
    score_parser.add_argument("--batch", type=int, default=64)
    score_parser.add_argument("--reuse", type=Path)
    build_parser = subparsers.add_parser("build")
    for flag in ("work", "reference", "signals", "previous", "output"):
        build_parser.add_argument(flag, type=Path)
    build_parser.add_argument("--split", default="tune")
    build_parser.add_argument("--method", required=True)
    args = parser.parse_args()
    if args.stage == "search":
        search(args.work, args.slots, args.incumbent, args.cache, args.metadata, args.output, args.scope, args.workers)
    elif args.stage == "score":
        verify_pairs(args.work, args.shortlist, args.receipt, args.output, args.shard, args.shards, args.batch, args.reuse)
    else:
        build(args.work, args.split, args.reference, args.signals, args.previous, args.method, args.output)

