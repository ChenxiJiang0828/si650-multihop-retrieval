"""Compare the locked pipeline with the original evidence using the same frozen reader."""

import argparse
from pathlib import Path

import numpy as np

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .reader import score


def plan(work, run, previous, out, system):
    method, head = system.split(":")
    chosen = read_jsonl(run / "dev_predictions" / f"{method}-{head}-17.jsonl")
    old_plan = read_jsonl(previous / "reader.inputs.jsonl")
    old_map = read_jsonl(previous / "reader.mapping.jsonl")
    questions = read_jsonl(work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    for seq in (chosen, old_map):
        align(questions, seq)

    new_rows, mapping = [], []
    for query, candidate, old in zip(questions, chosen, old_map, strict=True):
        current = sorted(candidate["set"], key=lambda i: docs[i]["id"])
        found = next((i for i in set(old["systems"].values()) if old_plan[i]["docs"] == current), None)
        if found is not None:
            assert query["question"] == old_plan[found]["question"]
            origin, index = "previous", found
        else:
            origin, index = "new", len(new_rows)
            new_rows.append({"idx": index, "question": query["question"], "docs": current})
        mapping.append({"id": query["id"], "baseline": old["systems"]["D"], "origin": origin, "index": index})
    write_jsonl(out / "reader.inputs.jsonl", new_rows)
    write_jsonl(out / "reader_comparison.jsonl", mapping)
    print(f"{len(new_rows)} new reader inputs among {len(mapping)} questions", flush=True)


def shard_outputs(folder):
    files = sorted(folder.glob("reader.predictions.*.jsonl"))
    return {row["idx"]: row["answer"] for p in files for row in read_jsonl(p)}


def grade(work, previous, out, key):
    labels = read_jsonl(work / "dev.labels.jsonl")
    ref, current = shard_outputs(previous), shard_outputs(out)
    mappings = read_jsonl(out / "reader_comparison.jsonl")
    baseline_scores, selected_scores = [], []
    for row, label in align(mappings, labels):
        gold = [label["answer"], *label["aliases"]]
        old = ref[row["baseline"]]
        new = (ref if row["origin"] == "previous" else current)[row["index"]]
        baseline_scores.append(score(old, gold))
        selected_scores.append(score(new, gold))
    baseline = np.asarray(baseline_scores)
    candidate = np.asarray(selected_scores)
    expected = read_json(previous / "reader_results.json")["systems"]["D"]["all"]
    assert np.allclose(baseline.mean(0), (expected["em"], expected["f1"]), rtol=0, atol=1e-8)
    names = ("em", "f1")
    output = {"system": key, "retrieval_seed": 17,
              "baseline": summarize(baseline, labels, names),
              "new": summarize(candidate, labels, names),
              "new_inputs": len(current),
              "paired": {h: paired_interval(candidate-baseline, labels, mask, names)
                         for h, mask in slices(labels).items() if mask.any()}}
    write_json(out / "reader_results.json", output)
    print(output["baseline"]["all"], output["new"]["all"], output["paired"]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "grade"))
    p.add_argument("work", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    key = read_json(a.run / "system_lock.json")["chosen"]
    if a.stage == "plan":
        plan(a.work, a.run, a.previous, a.out, key)
    else:
        grade(a.work, a.previous, a.out, key)
