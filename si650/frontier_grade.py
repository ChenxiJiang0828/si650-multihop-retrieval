"""Compare frozen reader policies on an identical five-passage panel."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .frontier_reader import reader_texts
from .literature_reader import shard_outputs
from .paper_reader import ANSWER_LINE
from .reader import normalized, score
from .settings import READER_DOC_LIMIT


def predictions(folder):
    rows = [r for p in sorted(folder.glob("reader.predictions.*.jsonl")) for r in read_jsonl(p)]
    result = {r["idx"]: r for r in rows}
    if len(result) != len(rows) or not result:
        raise ValueError(f"Missing or repeated predictions in {folder}")
    return result


def evaluate(work, panel, reference, options, output, split, indexed, qwen4, incumbent, lock, freeze, compare_to):
    membership = read_jsonl(panel / "mapping.jsonl")
    prompts = read_jsonl(panel / "reader.inputs.jsonl")
    by_id = {r["id"]: r for r in read_jsonl(work / f"{split}.labels.jsonl")}
    labels = [by_id[r["id"]] for r in membership]
    if any(r["idx"] != i or m["idx"] != i for i, (r, m) in enumerate(zip(prompts, membership, strict=True))):
        raise ValueError("Panel mapping differs from the reader inputs")
    ref = shard_outputs(reference)
    ids = [r["prior_idx"] if indexed else r["idx"] for r in membership]
    answers = {"adapted": [ref[i] for i in ids]}
    docs = read_jsonl(work / "corpus.jsonl")
    clips = {}
    candidates = {}
    if qwen4:
        former = predictions(qwen4)
        candidates["previous"] = ([former[i] for i in ids], READER_DOC_LIMIT)
    if incumbent:
        supplied = {r["id"]: r["answer"] for r in read_jsonl(incumbent)}
        answers["previous"] = [supplied[r["id"]] for r in membership]
    for label, folder in options:
        records = predictions(folder)
        if set(records) != set(range(len(prompts))):
            raise ValueError(f"Candidate {label} does not cover the entire panel")
        profiles = [read_json(p) for p in sorted(folder.glob("reader.profile.*.json"))]
        limits = {r["doc_limit"] for r in profiles}
        if len(limits) != 1 or sum(r["questions"] for r in profiles) != len(prompts):
            raise ValueError(f"Unmatched reader profiles for {label}")
        candidates[label] = ([records[i] for i in range(len(prompts))], limits.pop())
    gates = Counter()
    for name, (rows, limit) in candidates.items():
        if limit not in clips:
            clips[limit] = {d: f" {normalized(text)} " for d, text in reader_texts(docs, prompts, limit).items()}
        original = [r["answer"] for r in rows]
        grounded = []
        for row, prompt, fallback in zip(rows, prompts, answers["adapted"], strict=True):
            value = normalized(row["answer"])
            valid = row.get("valid", bool(ANSWER_LINE.search(row.get("raw", ""))))
            found = bool(value and valid and any(f" {value} " in clips[limit][d] for d in prompt["docs"]))
            grounded.append(row["answer"] if found else fallback)
            gates[name] += int(found)
        if name == "previous":
            answers[name] = grounded
        else:
            answers[name] = original
            answers[f"{name}_grounded"] = grounded
    values = {name: np.asarray([score(a, [r["answer"], *r["aliases"]])
                               for a, r in zip(scores, labels, strict=True)])
              for name, scores in answers.items()}
    summaries = {name: summarize(v, labels, METRICS) for name, v in values.items()}
    all_mask = slices(labels)["all"]
    prior = compare_to or ("previous" if "previous" in values else "adapted")
    if prior not in values:
        raise ValueError(f"Comparison reference {prior} is missing")
    intervals = {name: paired_interval(value, labels, all_mask, METRICS) for name, value in values.items()}
    paired = {name: {key: paired_interval(v - values[prior], labels, mask, METRICS)
                     for key, mask in slices(labels).items() if mask.any()}
              for name, v in values.items() if name != prior}
    ranked = sorted(summaries, key=lambda name: (summaries[name]["all"]["f1"], summaries[name]["all"]["em"]),
                    reverse=True)
    chosen = None
    if freeze:
        if split != "tune" or lock is None:
            raise ValueError("Reader selection requires a calibration split and a lock path")
        chosen = ranked[0]
        write_json(lock, {"chosen": chosen, "calibration_questions": len(labels), "criterion": "Answer F1 then EM"})
    elif lock is not None:
        chosen = read_json(lock)["chosen"]
        if chosen not in values:
            raise ValueError(f"Selected reader {chosen} is missing")
    write_json(output, {"systems": summaries, "paired": paired, "intervals": intervals, "prior": prior,
                        "ranked": ranked, "grounded_choices": gates, "chosen": chosen})
    if chosen is not None:
        write_jsonl(output.with_name("selected.predictions.jsonl"),
                    ({"id": m["id"], "answer": a} for m, a in zip(membership, answers[chosen], strict=True)))
    for name in ranked:
        print(name, summaries[name]["all"], flush=True)
    if chosen is not None:
        print("Selected", chosen, intervals[chosen]["f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("work", "panel", "reference", "output"):
        parser.add_argument(value, type=Path)
    parser.add_argument("--split", choices=("tune", "dev"), default="tune")
    parser.add_argument("--indexed-reference", action="store_true")
    parser.add_argument("--former-qwen", type=Path)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--compare-to", help="Use an evaluated candidate as the paired comparison reference")
    parser.add_argument("--candidate", nargs=2, action="append", default=[], metavar=("NAME", "DIR"))
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    options = [(name, Path(folder)) for name, folder in args.candidate]
    evaluate(args.work, args.panel, args.reference, options, args.output, args.split,
             args.indexed_reference, args.former_qwen, args.incumbent, args.lock, args.freeze, args.compare_to)

