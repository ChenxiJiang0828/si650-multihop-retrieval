"""Evaluate evidence ordering and align the public LogicRAG reader benchmark."""

import argparse
from pathlib import Path

import numpy as np

from .aggregate import paired_interval
from .data import normalize, read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .iterative_qwen import METHOD, load_scores
from .literature_reader import shard_outputs
from .reader import score


NAMES = ("em", "f1")


def audit_logicrag(benchmark, output):
    logic = read_json(benchmark / "logicrag_musique.json")
    hippo = read_json(benchmark / "musique.json")
    assert {r["id"]: r["question"] for r in logic} == {r["id"]: r["question"] for r in hippo}
    assert len(logic) == len(hippo) == 1000

    def passages(rows):
        return {(normalize(title), normalize(text)) for title, text in rows}

    raw_logic_docs = {(p["title"], p["paragraph_text"]) for row in logic for p in row["paragraphs"]}
    hippo_docs = read_json(benchmark / "musique_corpus.json")
    assert passages(raw_logic_docs) == passages((p["title"], p["text"]) for p in hippo_docs)
    write_json(output / "logicrag_scope.json", {
        "questions": len(logic), "raw_logicrag_passages": len(raw_logic_docs),
        "raw_hipporag_passages": len(hippo_docs), "logicrag_source": (benchmark / "logicrag_source.txt").read_text().strip(),
        "matching_question_ids_and_text": True, "matching_normalized_title_text_passages": True,
    })


def plan_sample(work, candidates, output, benchmark):
    audit_logicrag(benchmark, output)
    docs = read_jsonl(work / "corpus.jsonl")
    chosen = read_jsonl(candidates / "dev.blend.17.jsonl")
    questions = read_jsonl(work / "dev.queries.jsonl")
    rows = [{"idx": i, "question": query["question"], "docs": sorted(row["set"], key=lambda d: docs[d]["id"])}
            for i, (query, row) in enumerate(align(questions, chosen))]
    write_jsonl(output / "reader.inputs.jsonl", rows)


def ordered_rows(output, reference, labels, candidates, pair_dir, split, indexes):
    inputs = read_jsonl(reference / "reader.inputs.jsonl")
    rows = read_jsonl(candidates / f"{split}.lit.candidates.jsonl")
    scores = load_scores(pair_dir, rows)
    lookup = {row["id"]: i for i, row in enumerate(rows)}
    trials = []
    for i, (label, index) in enumerate(zip(labels, indexes, strict=True)):
        item = inputs[index]
        if item["idx"] != index:
            raise ValueError("Reader indices differ from input row positions")
        source = lookup[label["id"]]
        passage_scores = dict(zip(rows[source]["methods"][METHOD]["pool"], scores[source], strict=True))
        new_order = sorted(item["docs"], key=lambda doc: -passage_scores[doc])
        trials.append({**item, "idx": i, "docs": new_order})
    write_jsonl(output / "reader.inputs.jsonl", trials)
    num_changed = sum(r["docs"] != inputs[i]["docs"] for r, i in zip(trials, indexes, strict=True))
    print(f"Reordered the same evidence for {num_changed}/{len(trials)} questions", flush=True)


def measure(output, labels, options):
    values = {}
    for name, (folder, indexes) in options.items():
        predictions = shard_outputs(folder)
        if len(predictions) != len(read_jsonl(folder / "reader.inputs.jsonl")):
            raise ValueError(f"Incomplete reader outputs in {folder}")
        values[name] = np.asarray([score(predictions[i], [r["answer"], *r["aliases"]])
                                   for r, i in zip(labels, indexes, strict=True)])
    results = {m: summarize(v, labels, NAMES) for m, v in values.items()}
    baseline = next(iter(values))
    paired = {m: {s: paired_interval(v - values[baseline], labels, mask, NAMES)
                  for s, mask in slices(labels).items() if mask.any()}
              for m, v in values.items() if m != baseline}
    chosen = max(results, key=lambda key: (results[key]["all"]["f1"], results[key]["all"]["em"]))
    write_json(output / "results.json", {"systems": results, "reference": baseline, "paired": paired, "best_f1": chosen})
    print({k: v["all"] for k, v in results.items()}, flush=True)


def run(args):
    if args.scope == "sampled":
        if args.stage == "plan":
            plan_sample(args.work, args.candidates, args.output, args.pairs)
        else:
            labels = read_jsonl(args.work / "dev.labels.jsonl")
            measure(args.output, labels, {m: (args.output / m, range(len(labels))) for m in ("flan", "reasoned")})
        return

    reference = args.reader / "flan"
    if args.scope == "calibration":
        labels = read_jsonl(args.reader / "labels.jsonl")
        indexes = list(range(len(labels)))
        split = "tune"
    else:
        labels = read_jsonl(args.work / "dev.labels.jsonl")
        mapping = read_jsonl(args.reader / "mapping.jsonl")
        indexes = [r[args.scope] for r, _ in align(mapping, labels)]
        split = "dev"
    if args.stage == "plan":
        ordered_rows(args.output, reference, labels, args.candidates, args.pairs, split, indexes)
    else:
        measure(args.output, labels, {"original": (reference, indexes),
                                     "support_first": (args.output, range(len(labels)))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    parser.add_argument("scope", choices=("calibration", "wide", "dev", "sampled"))
    for name in ("work", "reader", "candidates", "pairs", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
