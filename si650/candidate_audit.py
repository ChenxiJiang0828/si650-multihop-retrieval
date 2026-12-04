"""Explain stage failures and match prediction transitions across proposal generators."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics

from .data import read_jsonl, write_json
from .experiment import align
from .settings import SEEDS


def stage_counts(work, artifacts):
    labels = read_jsonl(work / "dev.labels.jsonl")
    candidates = read_jsonl(artifacts / "dev.candidates.jsonl")
    counts = defaultdict(Counter)
    for row, label in align(candidates, labels):
        gold, pool = set(label["gold"]), set(row["pool"])
        offered = set().union(*row["sets"])
        if not gold.issubset(pool):
            stage = "pool_missing"
        elif not gold.issubset(offered):
            stage = "paragraph_never_proposed"
        elif not any(gold.issubset(group) for group in row["sets"]):
            stage = "no_complete_combination"
        else:
            stage = "complete_combination_available"
        for hop in ("all", str(label["hop"])):
            counts[hop]["questions"] += 1
            counts[hop][stage] += 1
            if len(gold - pool) == 1:
                counts[hop]["only_final_support_missing" if label["last"] in gold - pool
                            else "one_intermediate_support_missing"] += 1
    return counts


def transitions(work, artifacts):
    labels = read_jsonl(work / "dev.labels.jsonl")
    stored = read_jsonl(artifacts / "dev.candidates.jsonl")
    alternatives = read_jsonl(artifacts / "dev.all.retrieval.jsonl")
    choices = {variant: [read_jsonl(artifacts / "locked_scoring" / f"{variant}-{seed}.jsonl") for seed in SEEDS]
               for variant in ("hybrid2", "hybrid2-coverage")}
    for group in (stored, alternatives, *(r for arr in choices.values() for r in arr)):
        align(group, labels)
    counts = defaultdict(Counter)
    for i, label in enumerate(labels):
        gold = set(label["gold"])
        record = stored[i]
        other = alternatives[i]["variants"]["hybrid2"]
        assert other["pool"] == record["pool"]
        earlier = other["sets"].copy()
        frozen = set(record["frozen_independent"])
        if not any(frozen == set(s) for s in earlier):
            earlier[-1] = list(frozen)
        available_old = any(gold.issubset(s) for s in earlier)
        available_new = any(gold.issubset(s) for s in record["sets"])
        name = ("both" if available_old else "revision_only") if available_new else (
                "original_only" if available_old else "neither")
        for hop in ("all", str(label["hop"])):
            counts[hop][f"{name}_questions"] += 1
            for seed in range(len(SEEDS)):
                old = gold.issubset(choices["hybrid2"][seed][i]["set"])
                new = gold.issubset(choices["hybrid2-coverage"][seed][i]["set"])
                assert (not old or available_old) and (not new or available_new)
                counts[hop][f"{name}_complete_original_across_seeds"] += int(old)
                counts[hop][f"{name}_complete_revision_across_seeds"] += int(new)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--transitions", action="store_true")
    args = parser.parse_args()
    values = {"stages": stage_counts(args.work, args.artifacts)}
    if args.transitions:
        values["transitions"] = transitions(args.work, args.artifacts)
    write_json(args.output, values)
    print(dict(values["stages"]["all"]), flush=True)
