"""Measure reduced planning budgets by replaying saved per-question decisions."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS as ANSWER_METRICS
from .aggregate import paired_interval
from .continuation import METRICS, metrics
from .data import read_jsonl, write_json
from .experiment import align, slices, summarize
from .reader import score
from .settings import SEEDS


def assess(work, routes, first, extra, result, split, name, answer_dirs=None):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    old = [[p["set"] for _, p in align(labels, read_jsonl(first / f"{split}.relation_blend.{s}.jsonl"))]
           for s in SEEDS]
    second = [[p["set"] for _, p in align(labels, read_jsonl(extra / f"{split}.{name}.{s}.jsonl"))]
              for s in SEEDS]
    trace = [r for _, r in align(labels, read_jsonl(routes))]
    scores = [r for p in sorted((first / "step_scores").glob("targets.*.jsonl")) for r in read_jsonl(p)]
    align(labels, scores)
    seen, positive = [], []
    for previous, r, s in zip(old[0], trace, scores, strict=True):
        targets = set(previous).intersection(r["targets"])
        condition = r.get("anchor") in previous
        seen.append(condition and bool(targets))
        positive.append(condition and any(s["logits"].get(str(d), 0) > 0 for d in targets))
    base = metrics(labels, old)
    masks = slices(labels)
    out = {"questions": len(labels), "reference": summarize(base, labels, METRICS), "policies": {}}
    if answer_dirs:
        answers = [[a["answer"] for _, a in align(labels, read_jsonl(folder / "selected.predictions.jsonl"))]
                   for folder in answer_dirs]
        references = [[label["answer"], *label["aliases"]] for label in labels]
        answer_old, answer_second = [np.asarray([score(pred, gold) for pred, gold in zip(a, references, strict=True)])
                                     for a in answers]
    for policy, eligible in (("all", [True] * len(labels)), ("first_target_present", seen),
                             ("first_target_positive", positive)):
        rows = [[b if call else a for a, b, call in zip(p, u, eligible, strict=True)]
                for p, u in zip(old, second, strict=True)]
        values = metrics(labels, rows)
        cells = {"planning_calls": sum(eligible),
                 "retrieval": summarize(values, labels, METRICS),
                 "retrieval_change": {h: paired_interval(values - base, labels, m, METRICS) for h, m in masks.items()}}
        if answer_dirs:
            performance = np.where(np.asarray(eligible)[:, None], answer_second, answer_old)
            cells["answer"] = summarize(performance, labels, ANSWER_METRICS)
            cells["answer_change"] = paired_interval(performance - answer_old, labels, masks["all"], ANSWER_METRICS)
        out["policies"][policy] = cells
    write_json(result, out)
    print({name: (cell["planning_calls"], cell["retrieval"]["all"]["complete"])
           for name,cell in out["policies"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "routes", "first", "extra", "result"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--mode", default="second_100")
    parser.add_argument("--split", default="tune")
    parser.add_argument("--answers", nargs=2, type=Path)
    a = parser.parse_args()
    assess(a.work, a.routes, a.first, a.extra, a.result, a.split, a.mode, a.answers)
