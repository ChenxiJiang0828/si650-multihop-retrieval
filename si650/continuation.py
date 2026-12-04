"""Score a second grounded search against the first-pass five-passage set."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, slices, summarize, support_metrics
from .iterative_qwen import (ANCHOR_WEIGHT, METHOD, RELATION, RELATION_WEIGHT, anchor_signals,
                             context_head, load_packed, load_scores, relation_signals, standardize)
from .settings import SEEDS


WEIGHTS = {"second_025": 0.25, "second_050": 0.50, "second_100": 1.00}
MARGIN = 0.08
METRICS = ("complete", "recall", "f1")


def metrics(labels, predictions):
    return np.asarray([[support_metrics(set(label["gold"]), docs)
                        for label, docs in zip(labels, answers, strict=True)]
                       for answers in predictions]).mean(0)


@torch.inference_mode()
def evaluate(work, packed, first, earlier, previous, output, lock, split):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    records = read_jsonl(output / f"{split}.lit.candidates.jsonl")
    align(labels, records)
    weights = WEIGHTS if split == "tune" else {read_json(lock)["chosen"]: WEIGHTS[read_json(lock)["chosen"]]}
    first_priority, first_anchor = anchor_signals(records, earlier / f"{split}.adaptive_routes.jsonl")
    first_direct = relation_signals(records, first / "step_scores")
    second_priority, second_anchor = anchor_signals(records, output / f"{split}.adaptive_routes.jsonl")
    second_direct = relation_signals(records, output / "step_scores")
    raw_pairs = torch.from_numpy(load_scores(output / "qwen" / split, records)).to("cuda")
    features, rows = load_packed(packed / "listwise_features.npz", split, METHOD)
    pools = torch.tensor([r["methods"][METHOD]["pool"] for r in records], device="cuda")
    if rows["choices"].shape[0] != len(pools):
        raise ValueError("Packed proposal count differs from the second search")
    base, forecasts = [], {mode: [] for mode in weights}
    for seed in SEEDS:
        first_sets = [r["set"] for _, r in align(labels, read_jsonl(first / f"{split}.{RELATION}.{seed}.jsonl"))]
        if any(set(group) - set(row["methods"][METHOD]["pool"]) for group, row in zip(first_sets, records, strict=True)):
            raise ValueError("Second search dropped a passage in the reference set")
        incumbent = torch.tensor(first_sets, device="cuda")
        base.append(np.asarray(first_sets))
        head = context_head(previous, METHOD, seed, features.shape[-1])
        parts = {mode: [] for mode in forecasts}
        for block in batches(len(records), 64):
            groups = rows["choices"][block].to("cuda", dtype=torch.long)
            group_doc = pools[block].gather(1, groups.flatten(1)).view(groups.shape)
            belongs = (group_doc[..., None] == incumbent[block, None, None, :]).any(-1)
            is_incumbent = belongs.all(-1)
            index = torch.arange(len(groups), device="cuda")
            at = index[:, None, None]
            vectors, supports = head.encode_pool(features[rows["pool"][block]], rows["extra"][block])
            scores, _ = head.score_sets(vectors, supports, groups)
            base_scores = 0.6 * standardize(scores) + 0.4 * standardize(raw_pairs[block][at, groups].mean(-1))
            route_score = ANCHOR_WEIGHT * first_priority[block][at, groups].amax(-1)
            route_score += RELATION_WEIGHT * first_direct[block][at, groups].amax(-1)
            base_scores = base_scores + route_score * first_anchor[block][at, groups].any(-1)
            direct = (second_direct[block][at, groups] * ~belongs).amax(-1)
            eligible = second_anchor[block][at, groups].any(-1) & (direct > 0)
            if (eligible.any(-1) & ~is_incumbent.any(-1)).any():
                raise ValueError("An active second search has no incumbent proposal")
            incumbent_score = base_scores.masked_fill(~is_incumbent, -torch.inf).amax(-1)
            priority_bonus = ANCHOR_WEIGHT * second_priority[block][at, groups].amax(-1)
            for mode, weight in weights.items():
                comparison = (base_scores + priority_bonus + weight * direct).masked_fill(~eligible, -torch.inf)
                best_score, best_index = comparison.max(-1)
                moves = eligible.any(-1) & (best_score > incumbent_score + MARGIN)
                chosen = torch.where(moves[:, None], group_doc[index, best_index], incumbent[block])
                parts[mode].append(chosen.cpu().numpy())
        for mode, batches_for_mode in parts.items():
            forecast = np.concatenate(batches_for_mode)
            forecasts[mode].append(forecast)
            write_jsonl(output / f"{split}.{mode}.{seed}.jsonl",
                        ({"id": row["id"], "set": docs.tolist()} for row, docs in zip(labels, forecast, strict=True)))

    values = {mode: metrics(labels, forecasts[mode]) for mode in weights}
    reference = metrics(labels, base)
    values["baseline"] = reference
    result = {"systems": {mode: summarize(v, labels, METRICS) for mode, v in values.items()},
              "paired": {mode: {h: paired_interval(v - reference, labels, mask, METRICS)
                                for h, mask in slices(labels).items() if mask.any()}
                         for mode, v in values.items() if mode != "baseline"},
              "set_changes": {mode: [int(np.any(np.sort(a, -1) != np.sort(b, -1), axis=-1).sum())
                                     for a, b in zip(sequence, base, strict=True)]
                              for mode, sequence in forecasts.items()},
              "weights": weights, "margin": MARGIN}
    if split == "tune":
        all_scores = result["systems"]
        control = all_scores["baseline"]
        acceptable = [name for name, summary in all_scores.items()
                      if summary["all"]["complete"] >= control["all"]["complete"]
                      and summary["all"]["recall"] >= control["all"]["recall"]]
        chosen = max(acceptable, key=lambda name: (np.mean([all_scores[name][str(h)]["complete"] for h in (3, 4)]),
                                                   all_scores[name]["all"]["complete"], name == "baseline"))
        write_json(lock, {"chosen": chosen, "criterion": "3/4-hop macro Complete@5 with overall completeness and recall guards"})
        result["chosen"] = chosen
    write_json(output / "results.json", result)
    print({name: {key: v["complete"] for key, v in summary.items()}
           for name, summary in result["systems"].items()}, result.get("chosen", next(iter(weights))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "packed", "first", "earlier", "previous", "output", "lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", default="tune")
    args = parser.parse_args()
    evaluate(args.work, args.packed, args.first, args.earlier, args.previous, args.output, args.lock, args.split)
