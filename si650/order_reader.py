"""Put a retrieved evidence link together without changing the five passages."""

import argparse
from pathlib import Path

from .data import read_jsonl, write_json, write_jsonl
from .experiment import align
from .iterative_qwen import METHOD, load_scores


def plan(panel, prior, relation, output, split, only_links=False):
    rows = read_jsonl(panel / "reader.inputs.jsonl")
    mapping = read_jsonl(panel / "mapping.jsonl")
    candidates = read_jsonl(prior / f"{split}.lit.candidates.jsonl")
    whole_question = load_scores(prior / "qwen" / split, candidates)
    target_scores = [r for path in sorted((relation / "step_scores").glob("targets.*.jsonl")) for r in read_jsonl(path)]
    routes = read_jsonl(prior / f"{split}.adaptive_routes.jsonl")
    align(candidates, target_scores)
    align(candidates, routes)
    lookup = {row["id"]: i for i, row in enumerate(candidates)}
    outputs = {"control": [], "bridge_first": [], "bridge_last": []}
    kept = []
    linked = 0
    for row, ref in zip(rows, mapping, strict=True):
        if row["idx"] != ref["idx"]:
            raise ValueError("Reader panel differs from its query mapping")
        i = lookup[ref["id"]]
        docs = row["docs"]
        anchor = routes[i].get("anchor")
        logits = target_scores[i]["logits"]
        targets = [doc for doc in docs if doc != anchor and logits.get(str(doc), 0) > 0]
        if anchor in docs and targets:
            preferred = [anchor, max(targets, key=lambda doc: logits[str(doc)])]
            linked += 1
        elif only_links:
            continue
        else:
            scores = dict(zip(candidates[i]["methods"][METHOD]["pool"], whole_question[i], strict=True))
            preferred = [max(docs, key=scores.__getitem__)]
        remaining = [d for d in docs if d not in preferred]
        if only_links and docs == remaining + preferred:
            continue
        idx = len(kept)
        kept.append({**ref, "idx": idx})
        outputs["control"].append({**row, "idx": idx})
        outputs["bridge_first"].append({**row, "idx": idx, "docs": preferred + remaining})
        outputs["bridge_last"].append({**row, "idx": idx, "docs": remaining + preferred})
    for name, ordered in outputs.items():
        write_jsonl(output / name / "reader.inputs.jsonl", ordered)
        write_jsonl(output / name / "mapping.jsonl", kept)
    write_json(output / "ordering.json", {"questions": len(rows), "selected": len(kept), "anchor_and_target": linked,
                                         "otherwise": "highest whole-question Qwen reranker score"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "prior", "relation", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--only-links", action="store_true")
    args = parser.parse_args()
    plan(args.panel, args.prior, args.relation, args.output, args.split, args.only_links)
