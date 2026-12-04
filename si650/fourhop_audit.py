"""Attribute four-hop gains to newly retrieved or newly selected evidence."""

import argparse
from collections import Counter
from pathlib import Path

from .data import read_jsonl, write_json
from .experiment import align
from .reader import score


def load_aligned(records, path):
    return [r for _, r in align(records, read_jsonl(path))]


def audit(work, reference, traced, prior, candidate, reference_answers, candidate_answers, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    query = load_aligned(labels, work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    older = load_aligned(labels, prior)
    later = load_aligned(labels, candidate)
    before = load_aligned(labels, reference / "dev.lit.retrieval.jsonl")
    after = load_aligned(labels, traced / "dev.lit.retrieval.jsonl")
    trace = load_aligned(labels, traced / "trace.routes.jsonl")
    old_answers = {r["id"]: r["answer"] for r in read_jsonl(reference_answers)}
    new_answers = {r["id"]: r["answer"] for r in read_jsonl(candidate_answers)}
    values = {key: Counter() for key in ("2", "3", "4", "all")}
    incomplete = {"prior": Counter(), "traced": Counter()}
    examples = []
    for gold, q, old, new, pools_old, pools_new, action in zip(
        labels, query, older, later, before, after, trace, strict=True
    ):
        hop = str(gold["hop"])
        required = set(gold["gold"])
        old_pool = set(pools_old["variants"]["both"]["pool"])
        new_pool = set(pools_new["variants"]["both"]["pool"])
        old_set, new_set = set(old["set"]), set(new["set"])
        recovered = (required & new_set) - old_pool
        improved_complete = required.issubset(new_set) and not required.issubset(old_set)
        degraded_complete = required.issubset(old_set) and not required.issubset(new_set)
        old_answer, new_answer = (table[q["id"]] for table in (old_answers, new_answers))
        refs = [gold["answer"], *gold["aliases"]]
        f1_old, f1_new = score(old_answer, refs)[1], score(new_answer, refs)[1]
        measured = {
            "questions": 1,
            "changed_set": old_set != new_set,
            "complete_gain": improved_complete,
            "complete_loss": degraded_complete,
            "new_annotated_evidence_from_outside_old_pool": bool(recovered),
            "answer_passage_gain": gold["last"] in new_set and gold["last"] not in old_set,
            "answer_passage_loss": gold["last"] in old_set and gold["last"] not in new_set,
            "f1_gain": f1_new > f1_old,
            "f1_loss": f1_new < f1_old,
        }
        for name in (hop, "all"):
            values[name].update(measured)
        if hop != "4":
            continue
        incomplete["prior"][len(required - old_pool)] += 1
        incomplete["traced"][len(required - new_pool)] += 1
        if old_set == new_set or (not recovered and not improved_complete and not degraded_complete):
            continue
        examples.append({
            "question": q["question"], "prior_answer": old_answer, "traced_answer": new_answer,
            "reference": gold["answer"], "f1_delta": f1_new - f1_old,
            "recovered_titles": [docs[d]["title"] for d in sorted(recovered)],
            "previous_supports": len(required & old_set), "traced_supports": len(required & new_set),
            "matched_searches": [s["search"] for s in action["slots"]
                                 if any(float(s["logits"].get(str(d), 0.)) > 0 for d in recovered)],
        })
    better = sorted((r for r in examples if r["f1_delta"] > 0),
                    key=lambda r: (r["traced_supports"], len(r["recovered_titles"]), r["f1_delta"]), reverse=True)
    worse = sorted((r for r in examples if r["f1_delta"] < 0), key=lambda r:r["f1_delta"])
    write_json(output, {"counts": values, "four_hop_missing_in_pool": incomplete,
                        "four_hop_cases_improved": better[:5], "four_hop_cases_degraded": worse[:5]})
    print("TRACE_AUDIT", dict(values["4"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "reference", "traced", "prior", "candidate",
                 "reference_answers", "candidate_answers", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.work, args.reference, args.traced, args.prior, args.candidate,
          args.reference_answers, args.candidate_answers, args.output)

