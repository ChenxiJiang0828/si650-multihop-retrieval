"""Select answer formatting on the established calibration queries."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np

from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .literature_reader import shard_outputs
from .reader import score


QUOTAS = {2: 204, 3: 116, 4: 40}
SAMPLE_SEED = 4416
READERS = ("flan", "span", "reasoned")


def plan(work, retrieved, output):
    by_hop = defaultdict(list)
    labels = read_jsonl(work / "tune.labels.jsonl")
    queries = read_jsonl(work / "tune.queries.jsonl")
    rows = read_jsonl(retrieved / "tune.blend.17.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    align(queries, rows)
    for i, (_, label) in enumerate(align(queries, labels)):
        by_hop[label["hop"]].append(i)
    rng = random.Random(SAMPLE_SEED)
    indexes = sorted(i for hop, quota in QUOTAS.items() for i in rng.sample(by_hop[hop], quota))
    plan_rows = [{"idx": idx, "question": queries[i]["question"],
                  "docs": sorted(rows[i]["set"], key=lambda doc: docs[doc]["id"])}
                 for idx, i in enumerate(indexes)]
    for method in READERS:
        write_jsonl(output / method / "reader.inputs.jsonl", plan_rows)
    write_jsonl(output / "labels.jsonl", (labels[i] for i in indexes))
    write_json(output / "scope.json", {"sample_seed": SAMPLE_SEED, "questions": len(indexes), "hops": QUOTAS,
                                       "finetuning": False})


def grade(output):
    labels = read_jsonl(output / "labels.jsonl")
    names = ("em", "f1")
    outcomes, results = {}, {}
    for mode in READERS:
        answers = shard_outputs(output / mode)
        if len(answers) != len(labels):
            raise ValueError(f"{mode} has incomplete predictions")
        scores = np.asarray([score(answers[i], [row["answer"], *row["aliases"]])
                             for i, row in enumerate(labels)])
        outcomes[mode] = scores
        results[mode] = summarize(scores, labels, names)
    paired = {mode: {h: paired_interval(scores-outcomes["flan"], labels, mask, names)
                     for h, mask in slices(labels).items() if mask.any()}
              for mode, scores in outcomes.items()}
    chosen = max(READERS, key=lambda mode: (results[mode]["all"]["f1"], results[mode]["all"]["em"]))
    write_json(output / "format_results.json", {"systems": results, "paired": paired, "chosen": chosen,
                                                "criterion": "calibration answer F1, then exact match"})
    print("Reader calibration", {mode: cells["all"] for mode, cells in results.items()}, chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    parser.add_argument("work", type=Path)
    parser.add_argument("retrieved", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.retrieved, args.output)
    else:
        grade(args.output)
