"""Fit the same pool context head on changed proposals and an exact-match objective."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import read_json, read_jsonl, write_json
from .encode import write_npz
from .iterative_sets import candidate_lists, load_packed, score_lists, summarize_predictions
from .literature_rank import loss_function, train


CHOICES = ("reference", "marginal_soft", "original_exact", "marginal_exact")


def exact_loss(scores, supports, data, section):
    hits = data["hits"][section].float()
    size = data["size"][section].float()[:, None]
    complete = hits == size
    possible = complete.any(-1, keepdim=True)
    fallback = (5.0 * hits / size).softmax(-1)
    target = torch.where(possible, complete / complete.sum(-1, keepdim=True).clamp_min(1), fallback)
    weight = (4050 / torch.tensor([4050, 1400, 550], device=scores.device, dtype=torch.float32)).sqrt()
    weight = weight[size.long().squeeze(-1) - 2]
    informative = hits.max(-1).values != hits.min(-1).values
    weighted = weight * informative
    set_loss = -(target * scores.log_softmax(-1)).sum(-1)
    positive = data["positive"][section].float()
    doc_loss = -(positive * supports.log_softmax(-1)).sum(-1) / positive.sum(-1).clamp_min(1)
    return (set_loss * weighted).sum() / weighted.sum().clamp_min(1) + 0.25 * doc_loss.mean()


def prepare(work, cache, records_dir, previous, out, method):
    docs = read_jsonl(work / "corpus.jsonl")
    packed = {}
    for split in ("train", "tune"):
        features, rows = load_packed(cache / "listwise_features.npz", split, method)
        records = read_jsonl(records_dir / f"{split}.lit.candidates.jsonl")
        candidates = candidate_lists(features, rows, records, docs, previous, out, method, ("marginal",))
        selected = candidates["marginal"].astype(np.int32)
        present = rows["positive"].cpu().numpy()
        hits = np.take_along_axis(present[:, None, :], selected, axis=2).sum(-1).astype(np.int8)
        packed[f"{split}.choices"], packed[f"{split}.hits"] = selected, hits
        complete = hits.max(-1) == rows["size"].cpu().numpy()
        print(f"{split}: {len(hits)} lists, {int(complete.sum())} complete", flush=True)
    write_npz(out / "marginal_lists.npz", **packed)


def fit(cache, out, method, variant, seed):
    objective = exact_loss if variant.endswith("_exact") else loss_function
    replacement = out / "marginal_lists.npz" if variant.startswith("marginal") else None
    train(cache, out / variant, method, "context", seed, list_override=replacement, objective=objective)


def compare(work, cache, records_dir, previous, out, method, split, variants, results):
    start = perf_counter()
    features, rows = load_packed(cache / "listwise_features.npz", split, method)
    records = read_jsonl(records_dir / f"{split}.lit.candidates.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    modes = ["original", "marginal"] if any(k.startswith("marginal") for k in variants) else ["original"]
    lists = candidate_lists(features, rows, records, docs, previous, out, method, modes)
    candidates = {k: lists["marginal" if k.startswith("marginal") else "original"] for k in variants}
    predicted = {}
    for key in variants:
        folder = previous if key == "reference" else out / key
        predicted.update(score_lists(features, rows, {key: candidates[key]}, folder, method))
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    payload = summarize_predictions(labels, records, candidates, predicted, method, split, results)
    payload["seconds"] = perf_counter() - start
    write_json(results / f"{split}_rerank_results.json", payload)
    return payload


def select(results, output, reference="reference"):
    stats = read_json(results)["systems"]
    baseline = stats[reference]["scores"]["all"]["complete"]
    allowed = [k for k in stats if stats[k]["scores"]["all"]["complete"] >= baseline]

    def priority(key):
        scores = stats[key]["scores"]
        macro = sum(scores[str(h)]["complete"] for h in (2, 3, 4)) / 3
        return macro, scores["all"]["complete"], scores["all"]["recall"]

    chosen = max(allowed, key=priority)
    write_json(output, {"chosen": chosen, "cohort": "revision calibration",
                        "rule": "macro hop Complete@5, with overall Complete@5 at least the reference",
                        "eligible": allowed, "priorities": {k: priority(k) for k in stats}})
    print(f"Selected reranker configuration: {chosen}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate", "select"))
    for key in ("work", "cache", "records_dir", "previous", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--method", default="both")
    parser.add_argument("--variant", choices=CHOICES[1:])
    parser.add_argument("--variants", nargs="+", choices=CHOICES, default=CHOICES)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    folder = args.results or args.out
    if args.stage == "prepare":
        prepare(args.work, args.cache, args.records_dir, args.previous, args.out, args.method)
    elif args.stage == "fit":
        if not args.variant:
            parser.error("--variant is required when fitting")
        fit(args.cache, args.out, args.method, args.variant, args.seed)
    elif args.stage == "evaluate":
        if args.variants[0] != "reference":
            parser.error("reference must be the first system for paired comparisons")
        compare(args.work, args.cache, args.records_dir, args.previous, args.out,
                args.method, args.split, args.variants, folder)
    else:
        select(folder / "tune_rerank_results.json", folder / "set_lock.json")
