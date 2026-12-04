"""Recompute only answers whose five presented passages actually changed."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .frontier_grade import predictions
from .frontier_reader import reader_texts
from .reader import score
from .settings import BUDGET, READER_DOC_LIMIT


def plan(work, base, output, retrieval, limit, initial_limit=READER_DOC_LIMIT):
    question_ids = read_jsonl(base / "mapping.jsonl")
    original = read_jsonl(base / "reader.inputs.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    if retrieval is not None:
        ranked = [r for _, r in align(question_ids, read_jsonl(retrieval))]
        next_sets = [sorted(r["set"], key=lambda d: docs[d]["id"]) for r in ranked]
    else:
        next_sets = [row["docs"] for row in original]
    if any(len(set(group)) != BUDGET for group in next_sets):
        raise ValueError("Replay requires five distinct passages per question")
    old_text = new_text = None
    if limit != initial_limit:
        old_text = reader_texts(docs, original, initial_limit)
        new_text = reader_texts(docs, [{"docs": v} for v in next_sets], limit)
    changed, mapping = [], []
    for i, (q, row, group) in enumerate(zip(question_ids, original, next_sets, strict=True)):
        if row["idx"] != i or q["idx"] != i:
            raise ValueError("Cached panel order differs")
        different_set = row["docs"] != group
        longer = not different_set and old_text is not None and any(old_text[d] != new_text[d] for d in group)
        mapping.append({"id": q["id"], "prior_idx": i,
                        "new_idx": len(changed) if different_set or longer else None,
                        "changed_documents": different_set, "changed_passage_text": longer})
        if different_set or longer:
            changed.append({"idx": len(changed), "question": row["question"], "docs": group})
    write_jsonl(output / "reader.inputs.jsonl", changed)
    write_jsonl(output / "delta.mapping.jsonl", mapping)
    write_json(output / "panel.json", {"questions": len(mapping), "recomputed": len(changed),
                                       "passage_token_cap": limit, "retrieval": str(retrieval) if retrieval else None})
    print(f"Recomputing {len(changed)} of {len(mapping)} reader inputs", flush=True)


def diagnostics(base, output, mapping, original, replacement, before, after):
    same_inputs = predictions(base / "qwen35b" / "short")
    raw_before = [same_inputs[r["prior_idx"]] for _, r in mapping]
    if any(original[label["id"]] != p["answer"] for (label, _), p in zip(mapping, raw_before, strict=True)):
        raise ValueError("Stored primary answers differ from the replay control")
    raw_after = [replacement[r["new_idx"]] if r["new_idx"] is not None else p
                 for (_, r), p in zip(mapping, raw_before, strict=True)]
    fields = ("input_tokens", "output_tokens")
    tokens = {name: {f"mean_{key}": sum(p[key] for p in rows) / len(rows) for key in fields}
              for name, rows in (("initial", raw_before), ("new", raw_after))}
    buckets = {"changed_set": np.asarray([r["changed_documents"] for _, r in mapping]),
               "longer_only": np.asarray([r["changed_passage_text"] for _, r in mapping]),
               "unchanged": np.asarray([r["new_idx"] is None for _, r in mapping])}
    panel = read_json(output / "panel.json")
    if panel["retrieval"]:
        rankings = read_jsonl(Path(panel["retrieval"]))
        complete = np.asarray([set(label["gold"]).issubset(r["set"])
                               for label, r in align([label for label, _ in mapping], rankings)])
        buckets.update({"all_annotated_passages": complete, "missing_annotated_passages": ~complete})
    return {"tokens_per_question": tokens, "slices": {
        name: {"questions": int(mask.sum()),
               "initial": dict(zip(METRICS, before[mask].mean(axis=0).tolist(), strict=True)),
               "new": dict(zip(METRICS, after[mask].mean(axis=0).tolist(), strict=True))}
        for name, mask in buckets.items() if mask.any()
    }}


def grade(work, base, output, answer_dir, prior_reference, prompt_profile=True):
    labels = read_jsonl(work / "dev.labels.jsonl")
    mapping = align(labels, read_jsonl(output / "delta.mapping.jsonl"))
    initial = {r["id"]: r["answer"] for r in read_jsonl(base / "selected.predictions.jsonl")}
    replacement = predictions(answer_dir) if any(r["new_idx"] is not None for _, r in mapping) else {}
    answers = [(l["id"], initial[l["id"]], replacement[r["new_idx"]]["answer"]
                if r["new_idx"] is not None else initial[l["id"]]) for l, r in mapping]
    older = {r["id"]: r["answer"] for r in read_jsonl(prior_reference)} if prior_reference else None
    a, b, earlier = [], [], []
    for label, (qid, old, new) in zip(labels, answers, strict=True):
        references = [label["answer"], *label["aliases"]]
        a.append(score(old, references))
        b.append(score(new, references))
        if older is not None:
            earlier.append(score(older[qid], references))
    before, after = np.asarray(a), np.asarray(b)
    masks = {h: m for h, m in slices(labels).items() if m.any()}
    paired = {h: paired_interval(after-before, labels, m, METRICS) for h, m in masks.items()}
    result = {"initial": summarize(before, labels, METRICS), "new": summarize(after, labels, METRICS),
              "paired": paired, "interval": paired_interval(after, labels, masks["all"], METRICS)}
    if prompt_profile:
        result["diagnostics"] = diagnostics(base, output, mapping, initial, replacement, before, after)
    if earlier:
        result["versus_previous_system"] = {h: paired_interval(after - np.asarray(earlier), labels, m, METRICS)
                                            for h, m in masks.items()}
    write_json(output / "results.json", result)
    write_jsonl(output / "selected.predictions.jsonl", ({"id": q, "answer": new} for q, _, new in answers))
    print(result["initial"]["all"], result["new"]["all"], result["paired"]["all"]["f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    for name in ("work", "base", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--answer-dir", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--doc-limit", type=int, default=READER_DOC_LIMIT)
    parser.add_argument("--base-doc-limit", type=int, default=READER_DOC_LIMIT)
    parser.add_argument("--skip-prompt-profile", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.base, args.output, args.retrieval, args.doc_limit, args.base_doc_limit)
    else:
        grade(args.work, args.base, args.output, args.answer_dir, args.previous, not args.skip_prompt_profile)
