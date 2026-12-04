"""Evaluate candidate ceilings and build matched ranking pairs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import numpy as np

from .data import read_json, read_jsonl, tokens, write_json, write_jsonl
from .settings import BUDGET, POOL, SEEDS, VARIANTS


def support_metrics(gold, retrieved):
    hits = len(gold.intersection(retrieved))
    return [float(hits == len(gold)), hits / len(gold), 2 * hits / (len(gold) + len(retrieved))]


def align(records, labels):
    pairs = list(zip(records, labels, strict=True))
    if any(row["id"] != label["id"] for row, label in pairs):
        raise ValueError("Query order differs between records and labels")
    return pairs


def candidate_status(gold, pool, candidates):
    if len(pool) != len(set(pool)) or any(len(group) != BUDGET or len(set(group)) != BUDGET
                                         or not set(group) <= set(pool) for group in candidates):
        raise ValueError("Candidate sets must have five distinct members of the pool")
    pool_ok = gold.issubset(pool)
    set_ok = pool_ok and any(gold.issubset(group) for group in candidates)
    return int(pool_ok), int(set_ok)


def slices(labels):
    hop = np.array([row["hop"] for row in labels])
    return {"all": np.ones(len(labels), dtype=bool), **{str(i): hop == i for i in (2, 3, 4)}}


def summarize(values, labels, names):
    return {key: {"questions": int(mask.sum()), **dict(zip(names, values[mask].mean(axis=0).tolist(), strict=True))}
            for key, mask in slices(labels).items() if mask.any()}


def candidate_table(retrieval, labels):
    report = {}
    for method in retrieval[0]["variants"]:
        results = []
        for row, label in align(retrieval, labels):
            gold = set(label["gold"])
            record = row["variants"][method]
            pool, sets = record["pool"], record["sets"]
            small = candidate_status(gold, pool, sets[:16])
            full = candidate_status(gold, pool, sets)
            results.append([*support_metrics(gold, sets[0]), *full, small[1],
                            len(gold.intersection(pool)) / len(gold), len(sets), record["cpu_ms"]])
        names = ("complete", "recall", "f1", "pool_complete", "set_complete", "set16_complete",
                 "pool_recall", "sets_mean", "upstream_ms_per_query")
        report[method] = summarize(np.asarray(results), labels, names)
    return report


def freeze(work, out):
    records = read_jsonl(out / "tune.all.retrieval.jsonl")
    labels = read_jsonl(work / "tune.labels.jsonl")
    report = candidate_table(records, labels)
    short_mask = [i for i, label in enumerate(labels) if label["hop"] <= 3]
    eligible_scores = candidate_table([records[i] for i in short_mask], [labels[i] for i in short_mask])
    chosen = max(VARIANTS, key=lambda method: (eligible_scores[method]["all"]["set_complete"],
                                                eligible_scores[method]["all"]["pool_complete"],
                                                -VARIANTS.index(method)))
    selected = eligible_scores[chosen]["all"]
    opportunities = round(selected["questions"] * selected["set_complete"])
    record = {"variant": chosen, "selection_split": "internal 2/3-hop tune",
              "rule": "maximize Set Complete@32, then Pool Complete@60, then fixed variant order",
              "selection": selected, "complete_candidate_questions": opportunities,
              "selection_scope": "held-out official dev is excluded",
              "pilot": report}
    write_json(out / "frozen.json", record)
    print(json.dumps({"selected": chosen, "eligible": selected,
                      "four_hop_tune": report[chosen].get("4")}, indent=2), flush=True)


def baseline(work, out):
    saved = out / "dev.bm25.retrieval.jsonl"
    rows = read_jsonl(saved if saved.exists() else out / "dev.all.retrieval.jsonl")
    labels = read_jsonl(work / "dev.labels.jsonl")
    with (work / "corpus.jsonl").open(encoding="utf-8") as stream:
        n_docs = sum(1 for _ in stream)
    systems = {"BM25": [], "Random-Corpus": [], "Random-BM25Pool": []}
    samples = []
    rng = {name: [random.Random(seed) for seed in SEEDS] for name in systems if name != "BM25"}
    top60 = []
    for row, label in align(rows, labels):
        gold = set(label["gold"])
        raw = row["bm25"]
        choices = {"BM25": [raw[:BUDGET]],
                   "Random-Corpus": [g.sample(range(n_docs), BUDGET) for g in rng["Random-Corpus"]],
                   "Random-BM25Pool": [g.sample(raw, BUDGET) for g in rng["Random-BM25Pool"]]}
        for method, ranked in choices.items():
            systems[method].append(np.mean([support_metrics(gold, chosen) for chosen in ranked], axis=0))
        top60.append(float(gold.issubset(raw)))
        samples.append({"id": row["id"], "predictions": choices})
    summary = {method: summarize(np.asarray(values), labels, ("complete", "recall", "f1")) for method, values in systems.items()}
    summary["pool60"] = summarize(np.asarray(top60)[:, None], labels, ("complete",))
    summary["bm25_latency_ms"] = dict(zip(("p50", "p95"), np.percentile([r["bm25_ms"] for r in rows], [50, 95]).tolist()))
    write_json(out / "baseline.json", summary)
    write_jsonl(out / "baseline.predictions.jsonl", samples)
    print(json.dumps(summary["BM25"], indent=2), flush=True)


def get_replacement(wanted, pool, preferred, rank, lengths, excluded, rng):
    candidates = [doc for doc in pool if doc not in excluded]
    if not candidates:
        raise ValueError("Candidate pool is exhausted")
    matched = sorted(candidates, key=lambda doc: (
        math.fabs(math.log((lengths[doc] + 1) / (lengths[wanted] + 1))) +
        0.32 * rank[doc] / POOL + 0.22 * (doc not in preferred), rank[doc]))
    return rng.choice(matched[:min(3, len(matched))])


def mining(label, pool, lengths, split):
    rng = random.Random(f"si650:650:{label['id']}")
    gold = set(label["gold"])
    preferred = set(label["local_negatives"])
    last = label["last"]
    middle = sorted(gold - {last})
    nongold = [doc for doc in pool if doc not in gold]
    native = [doc for doc in nongold if doc in preferred]
    # Use only the available hard retrieval pool, favoring known non-supports.
    fillers_from = (native + [doc for doc in nongold if doc not in preferred])[:12]
    rank = {doc: i for i, doc in enumerate(pool)}
    rows = []
    audit = []

    def construct(slot, drop, positive, excluded=None):
        available = set(positive) | gold | (excluded or set())
        negative = positive.copy()
        for doc in drop:
            replacement = get_replacement(doc, nongold, preferred, rank, lengths, available, rng)
            negative[negative.index(doc)] = replacement
            available.add(replacement)
            audit.append({"kind": slot, "known_nonsupport": replacement in preferred,
                          "rank": rank[replacement] + 1,
                          "length_ratio": (lengths[replacement] + 1) / (lengths[doc] + 1)})
        assert len(set(negative)) == BUDGET and gold - set(negative) == set(drop)
        return negative

    for index in range(4 if split == "train" else 1):
        fillers = rng.sample(fillers_from, BUDGET - len(gold))
        positive = sorted(gold) + fillers
        rng.shuffle(positive)
        intermediate = rng.choice(middle)
        if split == "train":
            replacement_target = last if index == 3 else intermediate
            additional = rng.choice(sorted(gold - {replacement_target}))
            regular = construct("regular", [replacement_target, additional], positive)
            missing = construct("missing", [replacement_target], positive)
            rows.append({"positive": positive, "regular": regular, "missing": missing})
        else:
            rows.append({"positive": positive, "middle": construct("middle", [intermediate], positive),
                         "terminal": construct("terminal", [last], positive)})
    return rows, audit


def plan(work, out, role_pairs=False):
    corpus = read_jsonl(work / "corpus.jsonl")
    words = [tokens(d["title"] + " " + d["text"]) for d in corpus]
    lengths = [len(row) for row in words]
    del corpus
    if role_pairs:
        from .role_pairs import cue_documents, mine_revision

        texts = [" " + " ".join(row) + " " for row in words]
    del words
    chosen = read_json(out / "frozen.json")["variant"]
    feature_plan = []
    audit_by = {}
    details = Counter()
    for split in ("train", "tune", "dev"):
        queries = read_jsonl(work / f"{split}.queries.jsonl")
        labels = read_jsonl(work / f"{split}.labels.jsonl")
        retrieval = read_jsonl(out / f"{split}.all.retrieval.jsonl")
        payload, audits = [], []
        for (query, row), (retrieved, label) in zip(align(queries, retrieval), align(retrieval, labels), strict=True):
            assert row is retrieved
            pool = row["variants"][chosen]["pool"]
            if role_pairs and split == "train":
                sets = row["variants"][chosen]["sets"]
                pairs, audit, origins = mine_revision(label, pool, lengths, sets, texts)
                details.update(origins)
            else:
                pairs, audit = mining(label, pool, lengths, split)
            packet = {"id": query["id"], "pairs": pairs}
            if split == "train":
                packet["hop"] = label["hop"]
            if role_pairs and split != "train":
                [pair] = pairs
                cue = cue_documents(label, set(pair["positive"]) | set(pair["middle"]), texts)
                packet["middle_cue_preserved"] = bool(cue & set(pair["positive"]) and cue & set(pair["middle"]))
            payload.append(packet)
            needed = set(doc for pair in pairs for group in pair.values() for doc in group)
            if split != "train":
                needed.update(pool)
            if role_pairs and split == "dev":
                for variant in row["variants"].values():
                    needed.update(variant["pool"])
            feature_plan.append({"id": query["id"], "split": split, "question": query["question"],
                                 "docs": sorted(needed)})
            audits.extend(audit)
        write_jsonl(out / f"{split}.pairs.jsonl", payload)
        audit_by[split] = {}
        for kind in sorted({entry["kind"] for entry in audits}):
            notes = [entry for entry in audits if entry["kind"] == kind]
            audit_by[split][kind] = {
                "substitutions": len(notes), "known_local_nonsupport_fraction": np.mean([n["known_nonsupport"] for n in notes]),
                "rank_median": np.median([n["rank"] for n in notes]),
                "median_abs_log_length_ratio": np.median([abs(math.log(n["length_ratio"])) for n in notes]),
                "length_ratio_quartiles": np.percentile([n["length_ratio"] for n in notes], [25, 50, 75]).tolist(),
            }
    write_jsonl(out / "feature_plan.jsonl", feature_plan)
    write_json(out / "pair_audit.json", audit_by)
    if role_pairs:
        write_json(out / "role_pair_audit.json", dict(details))
    print(f"Encoded feature plan: {len(feature_plan)} questions, {sum(len(r['docs']) for r in feature_plan)} query-passage pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "freeze", "plan"))
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role-pairs", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.out, role_pairs=args.role_pairs)
    else:
        {"baseline": baseline, "freeze": freeze}[args.stage](args.work, args.out)


if __name__ == "__main__":
    main()
