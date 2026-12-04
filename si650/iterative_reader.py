"""Measure fixed-reader answer quality after the retrieval configuration has been frozen."""

import argparse
from pathlib import Path

import numpy as np

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .literature_reader import shard_outputs
from .reader import score


def plan(work, assessment, out, source_readers, chosen):
    folders = [folder for folder in source_readers if (folder / "reader.inputs.jsonl").is_file()]
    cache = {}
    for folder in folders:
        saved = shard_outputs(folder)
        for row in read_jsonl(folder / "reader.inputs.jsonl"):
            if row["idx"] in saved:
                cache.setdefault((row["question"], tuple(row["docs"])), saved[row["idx"]])
    questions = read_jsonl(work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    records = {"reference": "both-reference", "locked": chosen.replace(":", "-")}
    outputs = {key: read_jsonl(assessment / f"dev.{name}.17.jsonl") for key, name in records.items()}
    for rows in outputs.values():
        align(rows, questions)
    new, seen, mapping = [], {}, []
    for i, query in enumerate(questions):
        current = {}
        for key, rows in outputs.items():
            passage_ids = tuple(sorted(rows[i]["set"], key=lambda idx: docs[idx]["id"]))
            signature = query["question"], passage_ids
            if signature in cache:
                current[key] = {"cached_answer": cache[signature]}
            else:
                if signature not in seen:
                    seen[signature] = len(new)
                    new.append({"idx": len(new), "question": query["question"], "docs": passage_ids})
                current[key] = {"idx": seen[signature]}
        mapping.append({"id": query["id"], "systems": current})
    write_jsonl(out / "reader.inputs.jsonl", new)
    write_jsonl(out / "reader_mapping.jsonl", mapping)
    print(f"{len(new)} fresh reader calls for {len(mapping)} matched questions", flush=True)


def grade(work, out, chosen):
    labels = read_jsonl(work / "dev.labels.jsonl")
    aligned = align(read_jsonl(out / "reader_mapping.jsonl"), labels)
    answers = shard_outputs(out)
    if len(answers) != len(read_jsonl(out / "reader.inputs.jsonl")):
        raise ValueError("Saved reader outputs do not cover the input plan")
    report = {"system": chosen, "retrieval_seed": 17, "new_reader_inputs": len(answers), "systems": {}}
    names = ("em", "f1")
    raw = {}
    for key in ("reference", "locked"):
        scores = []
        for row, label in aligned:
            index = row["systems"][key]
            text = index["cached_answer"] if "cached_answer" in index else answers[index["idx"]]
            scores.append(score(text, [label["answer"], *label["aliases"]]))
        raw[key] = np.asarray(scores)
        report["systems"][key] = summarize(raw[key], labels, names)
    change = raw["locked"] - raw["reference"]
    report["paired"] = {h: paired_interval(change, labels, mask, names)
                        for h, mask in slices(labels).items() if mask.any()}
    write_json(out / "reader_results.json", report)
    print({key: row["all"] for key, row in report["systems"].items()}, report["paired"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    for arg in ("work", "assessment", "lock", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--source-readers", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    chosen = read_json(args.lock)["chosen"]
    if args.stage == "plan":
        plan(args.work, args.assessment, args.out, args.source_readers, chosen)
    else:
        grade(args.work, args.out, chosen)
