"""Score whether a nominated paragraph answers the generated sub-question."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .aggregate import paired_interval
from .data import document_text, read_json, read_jsonl, write_json, write_jsonl
from .encode import bounds
from .experiment import align, slices, summarize, support_metrics
from .iterative_qwen import ANCHORED, RELATION, QwenScores
from .settings import SEEDS


TARGET_INSTRUCTION = "Find a passage that directly answers this sub-question about the named entity and stated relation."


def score_routes(work, routes, receipt, output, shard, shards, batch):
    rows = read_jsonl(routes)
    docs = read_jsonl(work / "corpus.jsonl")
    lo, hi = bounds(len(rows), shard, shards)
    pairs, locations = [], []
    scores = [{"id": row["id"], "logits": {}} for row in rows[lo:hi]]
    for i, row in enumerate(rows[lo:hi]):
        for doc in row["targets"]:
            pairs.append(f"<Instruct>: {TARGET_INSTRUCTION}\n<Query>: {row['search']}\n<Document>: {document_text(docs[doc])}")
            locations.append((i, doc))
    start = perf_counter()
    if pairs:
        values = QwenScores(receipt).score(pairs, batch)
        for (i, d), value in zip(locations, values, strict=True):
            scores[i]["logits"][str(d)] = float(value)
    write_jsonl(output / f"targets.{shard:02d}.jsonl", scores)
    write_json(output / f"target_profile.{shard:02d}.json",
               {"pairs": len(pairs), "questions": hi-lo, "seconds": perf_counter()-start,
                "model": read_json(receipt), "instruction": TARGET_INSTRUCTION})


def compare(work, anchor, relative, output, split, lock):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    metrics = ("complete", "recall", "f1")
    values = {}
    for method, folder in ((ANCHORED, anchor), (RELATION, relative)):
        arrays = []
        for seed in SEEDS:
            rankings = read_jsonl(folder / f"{split}.{method}.{seed}.jsonl")
            arrays.append([support_metrics(set(l["gold"]), r["set"]) for l, r in align(labels, rankings)])
        values[method] = np.asarray(arrays).mean(0)
    summaries = {name: summarize(p, labels, metrics) for name, p in values.items()}
    before, after = summaries[ANCHORED], summaries[RELATION]
    delta = values[RELATION] - values[ANCHORED]
    intervals = {h: paired_interval(delta, labels, m, metrics) for h, m in slices(labels).items() if m.any()}
    result = {"systems": summaries, "paired": intervals}
    if split == "tune":
        macro = lambda cells: np.mean([cells[str(h)]["complete"] for h in (2, 3, 4)])
        chosen = RELATION if (after["all"]["complete"] >= before["all"]["complete"]
                              and macro(after) > macro(before)) else ANCHORED
        write_json(lock, {"chosen": chosen,
                          "criterion": "higher hop-macro Complete@5 with overall at least the anchored reference"})
        result["chosen"] = chosen
    write_json(output, result)
    print({name: s["all"] for name, s in summaries.items()}, intervals["all"]["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "compare"))
    for name in ("work", "source", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=96)
    args = parser.parse_args()
    if args.stage == "score":
        score_routes(args.work, args.source, args.receipt, args.output, args.shard, args.shards, args.batch)
    else:
        compare(args.work, args.source, args.receipt, args.output, args.split, args.lock)
