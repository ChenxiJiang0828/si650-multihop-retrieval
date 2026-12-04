"""Retrieve one missing relation from an intermediate entity in the evidence."""

import argparse
from collections import Counter, defaultdict
import multiprocessing as mp
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .aggregate import paired_interval
from .data import document_text, read_json, read_jsonl, tokens, write_json, write_jsonl
from .encode import batches, bounds, local_model_options
from .experiment import align, candidate_table, slices, summarize, support_metrics
from .literature_embed import INSTRUCTION, doc_vectors, load, vectors
from .paths import PathRetriever, query_weights
from .settings import BUDGET, CANDIDATES, POOL, READER_DOC_LIMIT, READER_MODEL, SEEDS


NEW_PASSAGES = 8
DEPTH = 48
MAX_NEW_TOKENS = 64
PLANNER = (
    "You decide whether to retrieve one more Wikipedia passage for a multi-hop question. "
    "If the passages support every link needed for the answer, write only READY. "
    "Otherwise find an intermediate name, place, organization, or other exact name in the passages. "
    "Use it to ask one standalone fact question for the missing link. "
    "Copy the name exactly from a passage and include it in your question. "
    "Output two lines only: ANCHOR: the copied name, then SEARCH: the standalone question. "
    "If you cannot find a grounded name for a useful search, write only SKIP."
)
EXAMPLE = "Passages:\n[1] Isha Rao designed Copper Hall as the city's first concert venue."
EXAMPLE_QUESTION = "\n\nQuestion: Where was the architect who designed Copper Hall born?"
DEMONSTRATIONS = [
    {"role": "user", "content": EXAMPLE + EXAMPLE_QUESTION},
    {"role": "assistant", "content": "ANCHOR: Isha Rao\nSEARCH: In which city was Isha Rao born?"},
    {"role": "user", "content": EXAMPLE + "\n[2] Isha Rao was born in Jaipur and studied architecture."
     + EXAMPLE_QUESTION},
    {"role": "assistant", "content": "READY"},
]
ANCHOR_LINE = re.compile(r"(?im)^\s*anchor\s*:\s*(\S[^\n]*)")
QUERY_LINE = re.compile(r"(?im)^\s*search\s*:\s*(\S[^\n]*)")


def phrase(text):
    return " ".join(tokens(text))


def mentions(text, anchor):
    return f" {anchor} " in f" {phrase(text)} "


def parse(content, passages):
    text = content.strip()
    upper = text.upper().rstrip(".")
    if upper in ("READY", "SKIP"):
        return {"status": upper.lower()}
    found, requested = ANCHOR_LINE.search(text), QUERY_LINE.search(text)
    if found is None or requested is None:
        return {"status": "format"}
    anchor = found[1].strip(" \t'\"*")
    query = requested[1].strip(" \t'\"*")
    literal = phrase(anchor)
    if len(literal) < 3 or len(tokens(anchor)) > 12 or len(tokens(query)) > 32 or not mentions(query, literal):
        return {"status": "inconsistent", "anchor_text": anchor, "search": query}
    matched = next((doc for doc, text in passages if mentions(text, literal)), None)
    if matched is None:
        return {"status": "ungrounded", "anchor_text": anchor, "search": query}
    return {"status": "planned", "anchor": matched, "anchor_text": anchor, "search": query}


@torch.inference_mode()
def plan(work, reference, output, model_config, hf_cache, split, shard, shards, batch_size,
         reference_mode="blend", prior_routes=None):
    started = perf_counter()
    docs = read_jsonl(work / "corpus.jsonl")
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    evidence = read_jsonl(reference / f"{split}.{reference_mode}.{SEEDS[0]}.jsonl")
    lo, hi = bounds(len(questions), shard, shards)
    items = align(questions, evidence)[lo:hi]
    history = ([r.get("search", "") for _, r in align(questions, read_jsonl(prior_routes))][lo:hi]
               if prior_routes else [""] * len(items))
    config = read_json(model_config)
    options = {"revision": config["revision"], "local_files_only": True, "cache_dir": hf_cache}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], padding_side="left", **options)
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float16,
                                                  attn_implementation="sdpa", **options).to("cuda").eval()
    reference_tokenizer = AutoTokenizer.from_pretrained(READER_MODEL, **local_model_options(READER_MODEL))
    needed = {d for _, record in items for d in record["set"]}
    content = {}
    for d in sorted(needed):
        value = document_text(docs[d])
        ids = reference_tokenizer.encode(value, add_special_tokens=False)
        content[d] = reference_tokenizer.decode(ids[:READER_DOC_LIMIT], skip_special_tokens=True) if len(ids) > READER_DOC_LIMIT else value
    evidence_rows, prompts = [], []
    for (query, record), prior_search in zip(items, history, strict=True):
        passages = [(d, content[d]) for d in sorted(record["set"], key=lambda d: docs[d]["id"])]
        evidence_rows.append(passages)
        formatted = "\n\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(passages, start=1))
        user = f"Passages:\n{formatted}\n\nQuestion: {query['question']}"
        if prior_search:
            user += (f"\n\nEarlier search: {prior_search}\nIf a gap remains, search for a "
                     "different missing relation supported by a name in the current passages.")
        messages = [{"role": "system", "content": PLANNER}, *DEMONSTRATIONS, {"role": "user", "content": user}]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    encoded = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
    rows = [None] * len(prompts)
    for block in batches(len(order), batch_size):
        indices = order[block]
        batch = tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, pad_to_multiple_of=8,
                              padding=True, return_tensors="pt").to("cuda")
        prediction = model.generate(**batch, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                    pad_token_id=tokenizer.pad_token_id)
        strings = tokenizer.batch_decode(prediction[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, string in zip(indices, strings, strict=True):
            decision = parse(string, evidence_rows[i])
            if decision["status"] == "planned" and set(tokens(decision["search"])) == set(tokens(history[i])):
                decision["status"] = "repeated"
            rows[i] = {"id": items[i][0]["id"], **decision, "raw": string.strip()}
        if block.start and block.start % (batch_size * 20) == 0:
            print(f"Planner shard {shard}: {block.start}/{len(order)}", flush=True)
    write_jsonl(output / f"plan.{shard:02d}.jsonl", rows)
    profile = {"shard": shard, "shards": shards, "range": [lo, hi], "questions": len(rows),
               "statuses": Counter(r["status"] for r in rows), "seconds": perf_counter()-started,
               "peak_mib": torch.cuda.max_memory_allocated()/2**20, "revision": config["revision"],
               "reference_mode": reference_mode, "uses_earlier_search": prior_routes is not None}
    write_json(output / f"plan_profile.{shard:02d}.json", profile)
    print(profile, flush=True)


def fused_ranks(raw, dense, index, anchor):
    scores = defaultdict(float)
    for order in (raw, dense):
        for i, doc in enumerate(order[:DEPTH]):
            scores[int(doc)] += 1 / (12 + i)
    return sorted(scores, key=lambda d: (-(scores[d] + 0.025 * mentions(index.docs[d]["title"], anchor)), d))


def proposals(index, old, initial, protected, order, anchor):
    base_pool = initial["pool"]
    pool_set = set(base_pool)
    new = [d for d in order if d not in pool_set][:NEW_PASSAGES]
    pinned = set().union(*protected)
    drop = set([d for d in reversed(base_pool) if d not in pinned][:len(new)])
    remain = [d for d in base_pool if d not in drop]
    pool = remain[:18]
    for i, d in enumerate(new):
        pool.append(d)
        pool.extend(remain[18+i*3:18+(i+1)*3])
    pool.extend(remain[18+len(new)*3:])
    if len(pool) != POOL or len(set(pool)) != POOL:
        raise ValueError("Adaptive pool must contain sixty distinct documents")
    allowed = set(pool)
    targets = [d for d in order if d in allowed and d not in protected[0]][:6]
    if not targets:
        return initial, [], []
    result, seen = [], set()

    def push(group):
        signature = tuple(sorted(group))
        if len(result) < CANDIDATES and signature not in seen and set(group) <= allowed:
            seen.add(signature)
            result.append(list(group))

    for group in protected:
        push(group)
    for doc in targets[:4]:
        for position, prev in enumerate(protected[0]):
            if prev != anchor:
                push([doc if j == position else d for j, d in enumerate(protected[0])])
    for group in initial["sets"]:
        push(group)
    if len(result) < CANDIDATES:
        for group in index.candidates(pool, old["bm25"], old["qwen_dense"][:POOL], [((anchor,), targets)]):
            push(group)
    if len(result) != CANDIDATES or any(len(set(row)) != BUDGET for row in result):
        raise ValueError("Adaptive proposal construction must return 32 five-passage sets")
    return {**initial, "pool": pool, "sets": result}, targets, new


def worker_index(index, lexical, eligible):
    global INDEX, LEXICAL, ELIGIBLE
    INDEX, LEXICAL, ELIGIBLE = index, lexical, eligible


def repair(item):
    old, state, protected, ranks = item
    if state["status"] != "planned":
        return old, {"id": old["id"], "searched": False, "targets": [], "added": []}
    start = perf_counter()
    lexical = LEXICAL.rank(query_weights(state["search"]))
    if ELIGIBLE is not None:
        lexical = [ELIGIBLE[doc] for doc in lexical]
    candidates = fused_ranks(lexical, ranks, INDEX, phrase(state["anchor_text"]))
    arm, targets, added = proposals(INDEX, old, old["variants"]["both"], protected, candidates, state["anchor"])
    arm = {**arm, "cpu_ms": (perf_counter()-start)*1e3}
    return {**old, "variants": {"both": arm}}, {
        "id": old["id"], "searched": True, "anchor": state["anchor"], "targets": targets,
        "added": added, "search": state["search"],
    }


@torch.inference_mode()
def retrieve(work, old, reference, output, plans, embedding, cache, split, workers, scope=None,
             reference_mode="blend"):
    started = perf_counter()
    before = read_jsonl(old / f"{split}.lit.retrieval.jsonl")
    routes = [row for p in sorted(plans.glob("plan.*.jsonl")) for row in read_jsonl(p)]
    align(before, routes)
    docs = read_jsonl(work / "corpus.jsonl")
    eligible = read_json(scope)["documents"] if scope is not None else None
    if eligible is not None and (len(set(eligible)) != len(eligible) or
                                 any(i < 0 or i >= len(docs) for i in eligible)):
        raise ValueError("Indexed scope must contain distinct corpus indices")
    seed_rows = [read_jsonl(reference / f"{split}.{reference_mode}.{s}.jsonl") for s in SEEDS]
    for rows in seed_rows:
        align(before, rows)
    protected = [[row["set"] for row in group] for group in zip(*seed_rows, strict=True)]
    active = [i for i, row in enumerate(routes) if row["status"] == "planned"]
    by_query = [None] * len(routes)
    if active:
        tok, model = load(embedding, cache_dir=cache/"hf/hub")
        embeddings = vectors([f"Instruct: {INSTRUCTION}\nQuery: {routes[i]['search']}" for i in active], tok, model, 64)
        vectors_by_doc = doc_vectors(cache)
        bank = torch.from_numpy(vectors_by_doc if eligible is None else vectors_by_doc[eligible]).to("cuda")
        for block in batches(len(active), 48):
            values = torch.from_numpy(embeddings[block]).to("cuda")
            result = (values @ bank.T).topk(DEPTH, dim=-1).indices.cpu().tolist()
            for i, row in zip(active[block], result, strict=True):
                by_query[i] = row if eligible is None else [eligible[j] for j in row]
    index = PathRetriever(docs)
    lexical = index.bm25 if eligible is None else PathRetriever([docs[i] for i in eligible]).bm25
    items = zip(before, routes, protected, by_query, strict=True)
    with mp.get_context("fork").Pool(workers, worker_index, (index, lexical, eligible)) as cpu:
        records, trace = zip(*cpu.imap(repair, items, chunksize=8), strict=True)
    if eligible is not None:
        allowed = set(eligible)
        if any(set(r["variants"]["both"]["pool"]) - allowed for r in records):
            raise AssertionError("Repaired retrieval escaped its declared corpus scope")
    write_jsonl(output / f"{split}.lit.retrieval.jsonl", records)
    write_jsonl(output / f"{split}.adaptive_routes.jsonl", trace)
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    alternatives = [{"id": b["id"], "variants": {"original": b["variants"]["both"], "adaptive": a["variants"]["both"]}}
                    for b, a in align(before, records)]
    outcome = candidate_table(alternatives, labels)
    write_json(output / "upstream.json", {"statuses": Counter(r["status"] for r in routes),
                                          "queries": len(routes), "searched": len(active),
                                          "new_passages": sum(len(r["added"]) for r in trace),
                                          "candidate_metrics": outcome, "elapsed_s": perf_counter()-started,
                                          "indexed_passages": len(docs) if eligible is None else len(eligible)})
    print({m: {h: r["pool_complete"] for h, r in result.items()} for m, result in outcome.items()},
          len(active), len(routes), flush=True)


def grade(work, reference, output, split, modes):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    route = read_jsonl(output / f"{split}.adaptive_routes.jsonl")
    align(labels, route)
    names = ("complete", "recall", "f1")
    systems, base = {}, None
    for mode in ("original", *modes):
        location, file_mode = (reference, "blend") if mode == "original" else (output, mode)
        groups = []
        for seed in SEEDS:
            rows = read_jsonl(location / f"{split}.{file_mode}.{seed}.jsonl")
            groups.append([support_metrics(set(l["gold"]), r["set"]) for l, r in align(labels, rows)])
        values = np.asarray(groups).mean(0)
        if base is None:
            base = values
        systems[mode] = {"metrics": summarize(values, labels, names),
                         "paired": {h: paired_interval(values-base, labels, mask, names)
                                    for h, mask in slices(labels).items() if mask.any()}}
        print(mode, systems[mode]["metrics"]["all"], flush=True)
    write_json(output / "results.json", {"systems": systems, "seeds": SEEDS})
    if split == "tune":
        minimum = systems["original"]["metrics"]["all"]["complete"]
        eligible = [m for m, cell in systems.items() if cell["metrics"]["all"]["complete"] >= minimum]

        def priority(mode):
            cell = systems[mode]["metrics"]
            return np.mean([cell[str(h)]["complete"] for h in (2, 3, 4)]), cell["all"]["complete"], cell["all"]["recall"]

        selected = max(eligible, key=priority)
        write_json(output / "retrieval_lock.json", {"chosen": selected, "eligible": eligible,
                   "selection": "mean complete across hop counts, with overall Complete@5 at least the original"})
        print("Adaptive retrieval selected", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "retrieve", "grade"))
    for name in ("work", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--hf-cache", type=Path)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--reference-mode", default="blend")
    parser.add_argument("--prior-routes", type=Path)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", nargs="+", default=("blend", "anchored_blend"))
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.reference, args.output, args.model, args.hf_cache, args.split,
             args.shard, args.shards, args.batch, args.reference_mode, args.prior_routes)
    elif args.stage == "retrieve":
        retrieve(args.work, args.prior, args.reference, args.output, args.plans, args.embeddings,
                 args.cache, args.split, args.workers, args.scope, args.reference_mode)
    else:
        grade(args.work, args.reference, args.output, args.split, args.modes)
