"""Isolate passage length and relation reranking with two factual replays."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .frontier_grade import predictions
from .reader import score


def plan(base, replay, output):
    original = read_jsonl(base / "reader.inputs.jsonl")
    updated = read_jsonl(replay / "reader.inputs.jsonl")
    position = read_jsonl(replay / "delta.mapping.jsonl")
    changed = [row for row in position if row["changed_documents"]]
    for name, panel, key in (("length_only", original, "prior_idx"), ("relation_only", updated, "new_idx")):
        rows = [panel[row[key]] for row in changed]
        write_jsonl(output / name / "reader.inputs.jsonl", ({**row, "idx": i} for i, row in enumerate(rows)))
    write_jsonl(output / "mapping.jsonl", ({"id": row["id"], "idx": i} for i, row in enumerate(changed)))
    print(f"Paired ablation replays {len(changed)} changed sets out of {len(position)}", flush=True)


def grade(work, base, replay, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    before = [r["answer"] for _, r in align(labels, read_jsonl(base / "selected.predictions.jsonl"))]
    both = [r["answer"] for _, r in align(labels, read_jsonl(replay / "selected.predictions.jsonl"))]
    mapping = {r["id"]: r["idx"] for r in read_jsonl(output / "mapping.jsonl")}
    arms = {"original": before, "combined": both}
    for name, reference in (("length_only", both), ("relation_only", before)):
        records = predictions(output / name / "generations" / "short") if mapping else {}
        if set(records) != set(mapping.values()):
            raise ValueError(f"Incomplete ablation arm {name}")
        arms[name] = [records[mapping[row["id"]]]["answer"] if row["id"] in mapping else answer
                      for row, answer in zip(labels, reference, strict=True)]
    scores = {name: np.asarray([score(answer, [row["answer"], *row["aliases"]])
                               for row, answer in zip(labels, answers, strict=True)]) for name, answers in arms.items()}
    reference = slices(labels)["all"]
    pairs = (("length_only", "original"), ("relation_only", "original"),
             ("combined", "length_only"), ("combined", "relation_only"))
    summaries = {name: summarize(values, labels, METRICS) for name, values in scores.items()}
    effect = {f"{a}_vs_{b}": paired_interval(scores[a] - scores[b], labels, reference, METRICS) for a, b in pairs}
    write_json(output / "results.json", {"systems": summaries, "paired": effect, "sets_changed": len(mapping)})
    for name, values in summaries.items():
        print(name, values["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    for name in ("work", "base", "replay", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.base, args.replay, args.output)
    else:
        grade(args.work, args.base, args.replay, args.output)
