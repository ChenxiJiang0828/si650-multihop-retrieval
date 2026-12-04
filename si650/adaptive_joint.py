"""Measure the frozen retrieval and reader interventions in a paired 2x2 study."""

import argparse
from pathlib import Path

import numpy as np

from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .literature_reader import shard_outputs
from .reader import score
from .settings import BUDGET, SEEDS


METRICS = ("em", "f1")


def plan(work, base, mapping, retrieval, mode, output):
    queries = read_jsonl(work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    original = read_jsonl(base / "reader.inputs.jsonl")
    if mapping:
        indices = [r["wide"] for r, _ in align(read_jsonl(mapping), queries)]
    else:
        indices = range(len(queries))
    repaired = read_jsonl(retrieval / f"dev.{mode}.{SEEDS[0]}.jsonl")
    pairs, calls = [], []
    for (question, evidence), previous in zip(align(queries, repaired), indices, strict=True):
        old = original[previous]
        if old["idx"] != previous or old["question"] != question["question"]:
            raise ValueError(f"Cached reader input differs for {question['id']}")
        new = sorted(evidence["set"], key=lambda d: docs[d]["id"])
        if len(set(new)) != BUDGET:
            raise ValueError(f"Expected five distinct passages for {question['id']}")
        changed = new != old["docs"]
        pairs.append({"id": question["id"], "original": previous, "repaired": len(calls) if changed else None})
        if changed:
            calls.append({"idx": len(calls), "question": question["question"], "docs": new})
    write_jsonl(output / "mapping.jsonl", pairs)
    write_jsonl(output / "reader.inputs.jsonl", calls)
    print(f"{len(calls)} changed five-passage inputs among {len(queries)} matched questions", flush=True)


def evaluate(work, original, adapted, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    maps = align(read_jsonl(output / "mapping.jsonl"), labels)
    bases = {"original": shard_outputs(original), "adapted": shard_outputs(adapted)}
    new = {key: shard_outputs(output / key) for key in bases}
    values = {"original": [], "retrieval": [], "reader": [], "joint": []}
    for row, label in maps:
        i, j = row["original"], row["repaired"]
        base = bases["original"][i]
        lora = bases["adapted"][i]
        answers = (base, new["original"][j] if j is not None else base,
                   lora, new["adapted"][j] if j is not None else lora)
        gold = [label["answer"], *label["aliases"]]
        for key, answer in zip(values, answers, strict=True):
            values[key].append(score(answer, gold))
    values = {name: np.asarray(outcomes) for name, outcomes in values.items()}
    paired = {}
    comparisons = [("retrieval", "original"), ("reader", "original"), ("joint", "original"),
                   ("joint", "reader"), ("joint", "retrieval")]
    for after, before in comparisons:
        change = values[after] - values[before]
        paired[f"{after}_vs_{before}"] = {h: paired_interval(change, labels, mask, METRICS)
                                        for h, mask in slices(labels).items() if mask.any()}
    results = {name: summarize(outcomes, labels, METRICS) for name, outcomes in values.items()}
    write_json(output / "results.json", {"systems": results, "paired": paired, "seed": SEEDS[0],
               "changed_evidence": sum(r["repaired"] is not None for r, _ in maps)})
    print({name: r["all"] for name, r in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--mode")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--adapted", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.base, args.mapping, args.retrieval, args.mode, args.output)
    else:
        evaluate(args.work, args.original, args.adapted, args.output)
