"""Retrieve up to two grounded relations and propose sets addressing both."""

import argparse
from itertools import combinations, zip_longest
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive_retrieval import DEPTH, fused_ranks, phrase
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, candidate_table
from .literature_embed import INSTRUCTION, doc_vectors, load, vectors
from .paths import PathRetriever, query_weights
from .settings import BUDGET, CANDIDATES, POOL, SEEDS


def interleave(lists):
    return list(dict.fromkeys(d for row in zip_longest(*lists) for d in row if d is not None))


def worker_setup(index, lexical, scope):
    global INDEX, LEXICAL, SCOPE
    INDEX, LEXICAL, SCOPE = index, lexical, scope


def shortlist(old, prior, rankings, active):
    pool = old["pool"]
    existing = set(pool)
    fresh = interleave([[d for d in ranking if d not in existing][:4] for ranking in rankings])
    pinned = set().union(*prior)
    remove = set([d for d in reversed(pool) if d not in pinned][:len(fresh)])
    remaining = [d for d in pool if d not in remove]
    edited = remaining[:18]
    for i, d in enumerate(fresh):
        edited.extend([d, *remaining[18+i*3:18+(i+1)*3]])
    edited.extend(remaining[18+len(fresh)*3:])
    if len(edited) != POOL or len(set(edited)) != POOL:
        raise ValueError("Multibridge search must preserve the 60-passage budget")
    bank = set(edited)
    anchors = {b["anchor"] for b in active}
    targets = [[d for d in r if d in bank and d not in prior[0] and d not in anchors][:6] for r in rankings]
    return edited, targets, fresh


def candidate_sets(previous, source, pool, prior, actions, nominations):
    pool_set = set(pool)
    incumbent = prior[0]
    positions = {doc: i for i, doc in enumerate(pool)}
    existing = [tuple(sorted(s)) for s in source["sets"] if set(s) <= pool_set]
    anchors = {step["anchor"] for step in actions}

    def replace(removed, inserted):
        return tuple(sorted([d for d in incumbent if d not in removed] + list(inserted)))

    single = []
    for action, options in zip(actions, nominations, strict=True):
        evict = sorted((d for d in incumbent if d != action["anchor"]), key=positions.__getitem__, reverse=True)
        single.append([replace((doc,), (new,)) for new in options[:4] for doc in evict])
    joint = []
    if len(actions) == 2:
        evict = sorted((d for d in incumbent if d not in anchors), key=positions.__getitem__, reverse=True)
        for r in combinations(evict, 2):
            joint.extend(replace(r, (a, b)) for a in nominations[0][:3] for b in nominations[1][:3] if a != b)
    variant = [tuple(sorted(s)) for s in prior] + existing[:8] + interleave([joint, *single]) + existing[8:]
    choices = list(dict.fromkeys(variant))[:CANDIDATES]
    if len(choices) < CANDIDATES:
        fallback = INDEX.candidates(pool, previous["bm25"], previous["qwen_dense"][:POOL], [])
        choices = list(dict.fromkeys([*choices, *(tuple(sorted(s)) for s in fallback)]))[:CANDIDATES]
    if len(choices) != CANDIDATES or any(len(set(s)) != BUDGET or not set(s) <= pool_set for s in choices):
        raise ValueError("Multibridge candidate generation must return 32 valid sets")
    return [list(s) for s in choices]


def repair(item):
    before, action, refs, dense = item
    branches = action["branches"]
    if not branches:
        return before, {"id": before["id"], "branches": [], "added": []}
    started = perf_counter()
    ranked = []
    for query, nearest in zip(branches, dense, strict=True):
        lexical = LEXICAL.rank(query_weights(query["search"]))
        if SCOPE is not None:
            lexical = [SCOPE[d] for d in lexical]
        ranked.append(fused_ranks(lexical, nearest, INDEX, phrase(query["anchor_text"])))
    old = before["variants"]["both"]
    pool, nominations, additions = shortlist(old, refs, ranked, branches)
    if not any(nominations):
        return before, {"id": before["id"], "branches": [], "added": []}
    choices = candidate_sets(before, old, pool, refs, branches, nominations)
    selected = [{**b, "targets": t} for b, t in zip(branches, nominations, strict=True)]
    new = {**old, "pool": pool, "sets": choices, "cpu_ms": 1000 * (perf_counter()-started)}
    return {**before, "variants": {"both": new}}, {"id": before["id"], "branches": selected, "added": additions}


@torch.inference_mode()
def retrieve(work, previous, baseline, mode, actions, scope, packed, metadata, split, workers, output):
    started = perf_counter()
    old = read_jsonl(previous / f"{split}.lit.retrieval.jsonl")
    planned = read_jsonl(actions)
    align(old, planned)
    docs = read_jsonl(work / "corpus.jsonl")
    eligible = read_json(scope)["documents"] if scope else None
    if eligible is not None and (len(set(eligible)) != len(eligible) or min(eligible) < 0 or max(eligible) >= len(docs)):
        raise ValueError("Indexed scope must contain distinct valid corpus indices")
    references = [[rec["set"] for _, rec in align(old, read_jsonl(baseline / f"{split}.{mode}.{seed}.jsonl"))]
                  for seed in SEEDS]
    references.extend([rec["set"] for _, rec in align(old, read_jsonl(previous / f"{split}.second_100.{seed}.jsonl"))]
                      for seed in SEEDS)
    queries, indices = [], []
    for i, row in enumerate(planned):
        for b in row["branches"]:
            queries.append(f"Instruct: {INSTRUCTION}\nQuery: {b['search']}")
            indices.append(i)
    found = [[] for _ in old]
    if queries:
        tok, model = load(metadata, cache_dir=packed / "hf/hub")
        search = vectors(queries, tok, model, 64)
        corpus = doc_vectors(packed)
        bank = torch.from_numpy(corpus if eligible is None else corpus[eligible]).to("cuda")
        for block in batches(len(search), 48):
            x = torch.from_numpy(search[block]).to("cuda")
            ranks = (x @ bank.T).topk(DEPTH, dim=-1).indices.cpu().tolist()
            for ix, row in zip(indices[block], ranks, strict=True):
                found[ix].append(row if eligible is None else [eligible[d] for d in row])
    feed = zip(old, planned, zip(*references, strict=True), found, strict=True)
    index = PathRetriever(docs)
    lexical = index.bm25 if eligible is None else PathRetriever([docs[i] for i in eligible]).bm25
    with mp.get_context("fork").Pool(workers, worker_setup, (index, lexical, eligible)) as executor:
        results, evidence = zip(*executor.imap(repair, feed, chunksize=8), strict=True)
    if eligible is not None:
        index = set(eligible)
        if any(set(r["variants"]["both"]["pool"]) - index for r in results):
            raise ValueError("Multi-bridge retrieval escaped the declared index")
    write_jsonl(output / f"{split}.lit.retrieval.jsonl", results)
    write_jsonl(output / f"{split}.multibridge_routes.jsonl", evidence)
    for branch in (0, 1):
        def records():
            for row in evidence:
                values = row["branches"]
                yield {"id": row["id"], **(values[branch] if branch < len(values) else {"targets": []})}
        write_jsonl(output / f"{split}.branch{branch}.jsonl", records())
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    comparison = [{"id": a["id"], "variants": {"previous": a["variants"]["both"], "new": b["variants"]["both"]}}
                  for a,b in align(old,results)]
    values = candidate_table(comparison, labels)
    profile = {"questions": len(results), "queries_with_actions": len(set(indices)), "queries": len(queries),
               "new_passages": sum(len(row["added"]) for row in evidence), "indexed_documents": len(eligible or docs),
               "coverage": values, "seconds": perf_counter()-started}
    write_json(output / "retrieval_profile.json", profile)
    print({m: {k: v[k]["pool_complete"] for k in ("all","2","3","4")} for m,v in values.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","previous","baseline","actions","cache","metadata","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--mode",required=True)
    p.add_argument("--split",default="tune")
    p.add_argument("--scope",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    retrieve(a.work,a.previous,a.baseline,a.mode,a.actions,a.scope,a.cache,a.metadata,a.split,a.workers,a.output)
