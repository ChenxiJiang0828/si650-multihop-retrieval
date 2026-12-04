"""Score each locked retrieval variant with one common set reranker and audit answer cues."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, candidate_status, slices, summarize, support_metrics
from .paths import OPTIONS
from .rank import EvidenceRanker, frozen_slot, predict
from .settings import SEEDS


def assess(work, cache, out):
    with np.load(cache / "features.npz") as arrays:
        cpu_features = arrays["features"]
    features = torch.from_numpy(cpu_features).to("cuda")
    offset = 0
    lookup_by_id = {}
    for row in read_jsonl(out / "feature_plan.jsonl"):
        if row["split"] == "dev":
            lookup_by_id[row["id"]] = {doc: offset + i for i, doc in enumerate(row["docs"])}
        offset += len(row["docs"])
    assert offset == len(cpu_features)
    labels = read_jsonl(work / "dev.labels.jsonl")
    retrieved = read_jsonl(out / "dev.all.retrieval.jsonl")
    locked = read_json(out / "frozen.json")["variant"]
    heads = {}
    for seed in SEEDS:
        path = out / "runs" / f"full-D-{seed}" / "model.pt"
        checkpoint = torch.load(path, map_location="cuda", weights_only=True)
        model = EvidenceRanker(True, features.shape[-1]).to("cuda")
        model.load_state_dict(checkpoint["model"])
        heads[seed] = model

    methods, raw = {}, {}
    masks = slices(labels)
    for method in OPTIONS:
        pools, positions, rows = [], [], []
        for record in retrieved:
            variant = record["variants"][method]
            pool, sets = variant["pool"], variant["sets"]
            lookup = lookup_by_id[record["id"]]
            indices = [lookup[i] for i in pool]
            sets, single = frozen_slot(pool, sets, cpu_features[indices, -1])
            local = {doc: i for i, doc in enumerate(pool)}
            pools.append(indices)
            positions.append([[local[d] for d in group] for group in sets])
            rows.append({"id": record["id"], "pool": pool, "sets": sets, "frozen": single})
        gpu_pool = torch.tensor(pools, device="cuda")
        gpu_pos = torch.tensor(positions, device="cuda")
        results = []
        for seed, model in heads.items():
            choices, _, _, _, _ = predict(model, features, gpu_pool, gpu_pos)
            predictions = [{"id": row["id"], "set": row["sets"][i]} for row, i in zip(rows, choices, strict=True)]
            if method == locked:
                expected = read_jsonl(out / "runs" / f"full-D-{seed}" / "predictions.jsonl")
                assert all(a["set"] == b["set"] for a, b in align(predictions, expected))
            matrix = [support_metrics(set(label["gold"]), p["set"]) for p, label in align(predictions, labels)]
            results.append(matrix)
            write_jsonl(out / "locked_scoring" / f"{method}-{seed}.jsonl", predictions)
        gold_by_row = [set(label["gold"]) for label in labels]
        ceilings = np.asarray([candidate_status(gold, row["pool"], row["sets"])
                               for row, gold in zip(rows, gold_by_row, strict=True)])
        support = np.asarray(results).mean(0)
        metrics = np.column_stack((ceilings, support))
        raw[method] = metrics
        names = ("pool_complete", "set_complete", "complete", "recall", "f1")
        methods[method] = summarize(metrics, labels, names)
        for key, mask in masks.items():
            entered = mask & (ceilings[:, 0] == 1)
            combined = mask & (ceilings[:, 1] == 1)
            offered = np.array([len(set().union(*row["sets"])) for row in rows])
            methods[method][key]["pool_complete_count"] = int(entered.sum())
            methods[method][key]["set_complete_count"] = int(combined.sum())
            methods[method][key]["median_offered_paragraphs"] = float(np.median(offered[mask]))
            methods[method][key]["conditional"] = float(support[combined, 0].mean()) if combined.any() else None
        print(method, methods[method]["all"], flush=True)

    contrasts = {}
    comparisons = (("hybrid2-coverage", "hybrid2"), ("paths", "hybrid2"), ("paths-coverage", "paths"),
                   ("paths-coverage", "hybrid2"))
    for new, baseline in comparisons:
        delta = raw[new] - raw[baseline]
        contrasts[f"{new} vs {baseline}"] = {key: paired_interval(delta, labels, mask, names)
                                             for key, mask in masks.items()}
    write_json(out / "same_scorer.json", {"trained_on": locked, "results": methods, "contrasts": contrasts})


def cue_audit(work, out):
    labels = read_jsonl(work / "dev.labels.jsonl")
    pairs = read_jsonl(out / "dev.pairs.jsonl")
    kept = np.asarray([row["middle_cue_preserved"] for row, _ in align(pairs, labels)])
    outcomes = {}
    for cell in ("C", "D"):
        margins = []
        for seed in SEEDS:
            rows = read_jsonl(out / "runs" / f"full-{cell}-{seed}" / "predictions.jsonl")
            margins.append([row["middle_margin"] for row, _ in align(rows, labels)])
        values = np.asarray(margins)
        outcomes[cell] = ((values > 0) + 0.5 * (values == 0)).mean(0)
    all_masks = slices(labels)
    names = ("C", "D")
    out_rows = {}
    for name, mask in all_masks.items():
        selected = mask & kept
        if not selected.any():
            continue
        outcome = np.column_stack((outcomes["C"], outcomes["D"]))
        effect = (outcome[:, 1] - outcome[:, 0])[:, None]
        out_rows[name] = {**dict(zip(names, outcome[selected].mean(0).tolist(), strict=True)),
                          "n": int(selected.sum()), "unfiltered": int(mask.sum()),
                          **paired_interval(effect, labels, selected, ("delta",))["delta"]}
    write_json(out / "answer_cue_audit.json", out_rows)
    print(out_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("variants", "cues"))
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.stage == "variants":
        assess(args.work, args.cache, args.out)
    else:
        cue_audit(args.work, args.out)
