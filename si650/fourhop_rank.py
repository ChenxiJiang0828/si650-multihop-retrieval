"""Rank five-passage sets by distinct, grounded coverage of traced relations."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from .aggregate import paired_interval
from .chain_experiment import METRICS, scores_for
from .chain_model import ChainScorer
from .chain_outcome import OutcomeRanker, prepare
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, slices, summarize
from .fourhop_retrieve import supported
from .iterative_qwen import load_scores
from .iterative_sets import normalized_scores
from .settings import BUDGET, SEEDS


POLICIES = {
    "independent": (1.15, .22, False, False),
    "joint": (1.15, .22, True, False),
    "strong_joint": (1.65, .22, True, False),
    "protected_joint": (1.40, .25, True, True),
}
ASSIGNMENTS = {k: np.asarray(list(permutations(range(BUDGET), k))) for k in range(1, 5)}


def trace_coverage(groups, pool, slots):
    if not slots:
        empty = np.zeros(len(groups))
        return empty, empty
    addresses = {doc: i for i, doc in enumerate(pool)}
    strength = np.zeros((len(slots), len(pool)), dtype=np.float32)
    for i, s in enumerate(slots):
        for doc, weight in supported(s):
            if doc in addresses:
                strength[i, addresses[doc]] = weight
    weight = strength[:, groups]
    for i, step in enumerate(slots):
        if step["anchor"] is not None:
            source = addresses[step["anchor"]]
            weight[i] *= np.any(groups == source, axis=-1)[:, None]
    independent = weight.max(-1).sum(0)
    assignments = ASSIGNMENTS[len(slots)]
    ordered = weight.transpose(1, 0, 2)
    joint = ordered[:, np.arange(len(slots)), assignments].sum(-1).max(-1)
    return independent, joint


@torch.inference_mode()
def long_probability(path, fits):
    with np.load(path) as data:
        q = torch.from_numpy(data["vectors"]).float()
    scores = []
    for seed in SEEDS:
        state = torch.load(fits / str(seed) / "model.pt", map_location="cpu", weights_only=True)
        model = ChainScorer(state["width"], state["query_width"]).eval()
        model.load_state_dict(state["weights"])
        probability = model.hops(q).softmax(-1)
        scores.append((probability[:, 2] + .30 * probability[:, 1]).numpy())
    return np.mean(scores, axis=0)


def route_masks(probability):
    selections = {"all": {"threshold": None, "requested": len(probability)}}
    for key, quantile in (("three_quarters", .25), ("half", .50), ("quarter", .75)):
        t = float(np.quantile(probability, quantile))
        selections[key] = {"threshold": t, "requested": int((probability >= t).sum())}
    return selections


def eligible(values, threshold):
    return np.ones(len(values), dtype=bool) if threshold is None else values >= threshold


def manifest(work, features, fits, target, split, lock):
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    difficulty = long_probability(features, fits)
    chosen = read_json(lock)
    active = eligible(difficulty, chosen["threshold"]) if chosen["method"] != "prior" else np.zeros(len(queries), bool)
    write_jsonl(target, ({"id": r["id"]} for r, enabled in zip(queries, active, strict=True) if enabled))


@torch.inference_mode()
def rank_seed(work, packed, inputs, ranker, fits, incumbent, split, seed, policies):
    records = read_jsonl(inputs / f"{split}.lit.candidates.jsonl")
    routes = [s for _, s in align(records, read_jsonl(inputs / "trace.routes.jsonl"))]
    cross = torch.from_numpy(load_scores(inputs / "qwen" / split, records)).to("cuda", dtype=torch.float32)
    labels, pool, data = prepare(work, packed / "listwise_features.npz", inputs, packed / f"{split}.qwen.npz",
                                 ranker, fits, split, seed, incumbent, cross)
    state = torch.load(fits / str(seed) / "outcome.pt", map_location="cuda", weights_only=True)
    model = OutcomeRanker(state["width"]).cuda().eval()
    model.load_state_dict(state["weights"])
    groups = data["groups"].cpu().numpy()
    valid = data["valid"].sum(-1).cpu().numpy()
    selected = data["incumbent"].cpu().numpy()
    context = data["legacy"].cpu().numpy()
    pair = cross.cpu().numpy()
    estimates = torch.cat([model(data["doc"][b], data["groups"][b], data["side"][b]).sigmoid().cpu()
                           for b in batches(len(labels), 64)]).numpy()
    outputs = {name: [] for name in policies}
    evidence_menu = []
    for i, row in enumerate(routes):
        old = selected[i]
        slots = row["slots"]
        n = valid[i]
        choices = groups[i, :n]
        gold = set(labels[i]["gold"])
        evidence_menu.append(any(gold.issubset(s) for s in pool[i, choices].tolist()))
        chosen = incumbent[i]["set"]
        if not slots:
            for values in outputs.values():
                values.append(chosen)
            continue
        qwen = pair[i, choices].mean(-1)
        legacy = .6 * normalized_scores(context[i, :n]) + .4 * normalized_scores(qwen)
        learned = estimates[i, :n] @ np.asarray([1., .45, .18])
        combined = .6 * legacy + .4 * normalized_scores(learned * 4.)
        separate, joint = trace_coverage(choices, pool[i], slots)
        protect = int(choices[old, pair[i, choices[old]].argmax()])
        keeps_best = (choices == protect).any(-1)
        for name, (weight, margin, distinct, protected) in policies.items():
            coverage = joint if distinct else separate
            gain = coverage - coverage[old]
            allow = (gain > .10) & (keeps_best if protected else True)
            values = np.where(allow, combined + weight * gain, -np.inf)
            best = values.argmax()
            outputs[name].append(pool[i, choices[best]].tolist() if values[best] > combined[old] + margin else chosen)
    return outputs, np.asarray(evidence_menu, dtype=np.float32)


def evaluate(work, split, packed, inputs, previous, method, ranker, fits, out, lock):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    if split == "tune":
        policies = POLICIES
        routing = route_masks(long_probability(packed / f"{split}.qwen.npz", fits))
    else:
        selected = read_json(lock)
        policies = {selected["method"]: POLICIES[selected["method"]]}
        routing = None
    stages = {name: [] for name in (*policies, "prior")}
    menu = []
    changed = {name: [] for name in policies}
    for seed in SEEDS:
        incumbent = read_jsonl(previous / f"{split}.{method}.{seed}.jsonl")
        outputs, ceilings = rank_seed(work, packed, inputs, ranker, fits, incumbent, split, seed, policies)
        menu.append(ceilings)
        old = [r["set"] for r in incumbent]
        for name, sets in outputs.items():
            changed[name].append(sum(set(a) != set(b) for a, b in zip(sets, old, strict=True)))
            write_jsonl(out / f"{split}.{name}.{seed}.jsonl",
                        ({"id": r["id"], "set": s} for r, s in zip(incumbent, sets, strict=True)))
        for name, sets in {**outputs, "prior": old}.items():
            stages[name].append(scores_for(labels, sets))
        print("TRACE_RANK_SEED", seed, {k: int(np.sum(stages[k][-1][:, 0])) for k in stages}, flush=True)
    means = {name: np.mean(rows, axis=0) for name, rows in stages.items()}
    masks = slices(labels)
    systems = {name: summarize(values, labels, METRICS) for name, values in means.items()}
    changes = {name: {h: paired_interval(values - means["prior"], labels, mask, METRICS)
                      for h, mask in masks.items()} for name, values in means.items() if name != "prior"}
    result = {"systems": systems, "paired": changes, "changes_by_seed": changed,
              "menu_complete": {h: float(np.mean(np.asarray(menu)[:, mask])) for h, mask in masks.items()},
              "policies": policies, "seed_order": SEEDS}
    if routing:
        chance = long_probability(packed / f"{split}.qwen.npz", fits)
        for route, info in routing.items():
            mask = eligible(chance, info["threshold"])
            info["four_hop_requested"] = int((mask & masks["4"]).sum())
            info["systems"] = {p: summarize(np.where(mask[:, None], means[p], means["prior"]), labels, METRICS)
                               for p in policies}
        result["routes"] = routing
        write_jsonl(out / "route_scores.jsonl", ({"id": l["id"], "score": float(p)} for l, p in zip(labels, chance, strict=True)))
    write_json(out / "rank.json", result)
    print("TRACE_RANK_COMPLETE", {s: {h: (v[h]["complete"], v[h]["recall"]) for h in ("all","4")}
                                  for s,v in systems.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    route_parser = subparsers.add_parser("manifest")
    for name in ("work", "features", "fits", "output"):
        route_parser.add_argument(name, type=Path)
    route_parser.add_argument("--split", default="dev")
    route_parser.add_argument("--lock", type=Path, required=True)
    rank_parser = subparsers.add_parser("rank")
    for name in ("work", "packed", "inputs", "previous", "ranker", "fits", "output", "lock"):
        rank_parser.add_argument(name, type=Path)
    rank_parser.add_argument("--split", default="tune")
    rank_parser.add_argument("--method", required=True)
    args = parser.parse_args()
    if args.stage == "manifest":
        manifest(args.work, args.features, args.fits, args.output, args.split, args.lock)
    else:
        evaluate(args.work, args.split, args.packed, args.inputs, args.previous, args.method, args.ranker,
                 args.fits, args.output, args.lock)

