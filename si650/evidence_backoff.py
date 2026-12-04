"""Ask another reader when the first answer is absent from the visible text."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .frontier_grade import predictions
from .frontier_reader import reader_texts
from .reader import normalized, score


CAP = 384


def is_visible(answer, docs, texts):
    value = normalized(answer)
    return bool(value and any(f" {value} " in texts[d] for d in docs))


def context(work, panel):
    inputs = read_jsonl(panel / "reader.inputs.jsonl")
    mapping = read_jsonl(panel / "mapping.jsonl")
    if any(r["idx"] != i or m["idx"] != i for i, (r, m) in enumerate(zip(inputs, mapping, strict=True))):
        raise ValueError("Panel inputs and question IDs are not aligned")
    docs = read_jsonl(work / "corpus.jsonl")
    texts = {d: f" {normalized(text)} " for d, text in reader_texts(docs, inputs, CAP).items()}
    return inputs, mapping, texts


def plan(work, panel, primary, output):
    inputs, mapping, texts = context(work, panel)
    if primary.is_dir():
        rows = predictions(primary)
        if set(rows) != set(range(len(mapping))):
            raise ValueError("Primary reader does not cover the panel")
        base = [rows[m["idx"]]["answer"] for m in mapping]
    else:
        base = [r["answer"] for _, r in align(mapping, read_jsonl(primary))]
    prompted, traces = [], []
    for row, m, answer in zip(inputs, mapping, base, strict=True):
        idx = None
        if not is_visible(answer, row["docs"], texts):
            idx = len(prompted)
            prompted.append({**row, "idx": idx})
        traces.append({"id": m["id"], "fallback_idx": idx, "answer": answer})
    write_jsonl(output / "requests" / "reader.inputs.jsonl", prompted)
    write_jsonl(output / "primary.jsonl", traces)
    print(f"Fallback prompted on {len(prompted)} of {len(inputs)} questions", flush=True)


def grade(work, panel, output, split):
    inputs, mapping, texts = context(work, panel)
    traces = [r for _, r in align(mapping, read_jsonl(output / "primary.jsonl"))]
    required = {r["fallback_idx"] for r in traces if r["fallback_idx"] is not None}
    fallback = predictions(output / "generations" / "short") if required else {}
    if set(fallback) != required:
        raise ValueError("Fallback predictions do not cover every prompted question")
    labels = {r["id"]: r for r in read_jsonl(work / f"{split}.labels.jsonl")}
    selected, a, b, used, used_labels = [], [], [], 0, []
    for row, trace in zip(inputs, traces, strict=True):
        label = labels[trace["id"]]
        used_labels.append(label)
        answer = trace["answer"]
        replacement = fallback.get(trace["fallback_idx"])
        revised = answer
        if replacement and replacement["valid"] and is_visible(replacement["answer"], row["docs"], texts):
            revised = replacement["answer"]
            used += 1
        accepted = [label["answer"], *label["aliases"]]
        a.append(score(answer, accepted))
        b.append(score(revised, accepted))
        selected.append({"id": label["id"], "answer": revised})
    before, after = np.asarray(a), np.asarray(b)
    paired = {h: paired_interval(after - before, used_labels, mask, METRICS)
              for h, mask in slices(used_labels).items() if mask.any()}
    result = {"primary": summarize(before, used_labels, METRICS),
              "fallback": summarize(after, used_labels, METRICS),
              "paired": paired, "model_calls": len(required), "accepted": used}
    if split == "tune":
        f1 = paired["all"]["f1"]
        result["advance"] = f1["delta"] >= .003 and f1["ci95"][0] > 0
        result["advance_rule"] = "gain at least 0.3 F1 points with a positive paired 95% interval"
    write_json(output / "results.json", result)
    write_jsonl(output / "selected.predictions.jsonl", selected)
    print(result["primary"]["all"], result["fallback"]["all"], result["paired"]["all"]["f1"],
          len(required), used, result.get("advance"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    for name in ("work", "panel", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--split", default="tune")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.panel, args.primary, args.output)
    else:
        grade(args.work, args.panel, args.output, args.split)
