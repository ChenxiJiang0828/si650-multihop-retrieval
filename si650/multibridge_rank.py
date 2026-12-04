"""Select evidence sets that answer grounded residual relations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .aggregate import paired_interval
from .chain_experiment import METRICS, scores_for
from .chain_model import METHOD
from .chain_outcome import OutcomeRanker, prepare
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, slices, summarize
from .iterative_qwen import anchor_signals, load_scores, relation_signals
from .iterative_sets import normalized_scores
from .settings import BUDGET, SEEDS


POLICIES = {"one_100": (1.0, False), "two_050": (.5, True), "two_100": (1.0, True), "two_150": (1.5, True)}
DISTINCT = ~np.eye(BUDGET, dtype=bool)
MARGIN = .28


@torch.inference_mode()
def branch_features(records, source, split):
    active, scores = [], []
    for b in (0,1):
        _, mask = anchor_signals(records, source / f"{split}.branch{b}.jsonl")
        active.append(mask.cpu().numpy())
        scores.append(relation_signals(records, source / f"branch{b}_scores").cpu().numpy())
    return np.asarray(active), np.asarray(scores)


def coverage(groups, old, anchors, relevant):
    new = ~np.isin(groups, old)
    direct = relevant[:, groups] * new[None, ...]
    direct *= anchors[:, groups].any(-1)[..., None]
    one = direct.max((0,2))
    pair = direct[0,:, :, None] + direct[1,:, None, :]
    both = (pair * DISTINCT).max((1,2))
    return one, both


@torch.inference_mode()
def evaluate_seed(work, source, packed, previous, baseline_name, fallback, ranker, fits, out, split, policies, seed):
    records = read_jsonl(source / f"{split}.lit.candidates.jsonl")
    reference = read_jsonl(previous / f"{split}.{baseline_name}.{seed}.jsonl")
    cross = torch.from_numpy(load_scores(source / "qwen" / split, records)).to("cuda", dtype=torch.float32)
    anchors, relevant = branch_features(records, source, split)
    labels, pool, data = prepare(work, packed / "listwise_features.npz", source, packed / f"{split}.qwen.npz",
                                 ranker, fits, split, seed, reference, cross)
    state = torch.load(fits / str(seed) / "outcome.pt", map_location="cuda", weights_only=True)
    model = OutcomeRanker(state["width"]).cuda().eval()
    model.load_state_dict(state["weights"])
    groups = data["groups"].cpu().numpy()
    count = data["valid"].sum(-1).cpu().numpy()
    incumbent = data["incumbent"].cpu().numpy()
    ctx = data["legacy"].cpu().numpy()
    qwen = cross[torch.arange(len(labels),device="cuda")[:,None,None],data["groups"]].mean(-1).cpu().numpy()
    predictions = torch.cat([model(data["doc"][b], data["groups"][b], data["side"][b]).sigmoid().cpu()
                             for b in batches(len(labels),64)]).numpy()
    protected = [r["set"] for _, r in align(labels, read_jsonl(fallback / f"{split}.second_100.{seed}.jsonl"))]
    outputs = {k: [] for k in policies}
    for i, pred in enumerate(predictions):
        n = count[i]
        old = incumbent[i]
        choices = groups[i, :n]
        legacy = .6 * normalized_scores(ctx[i,:n]) + .4 * normalized_scores(qwen[i,:n])
        value = pred[:n] @ np.asarray([1., .45, .18])
        outcome = normalized_scores((value - value.mean()) * 4.)
        combined = .6 * legacy + .4 * outcome
        single, double = coverage(choices, choices[old], anchors[:,i], relevant[:,i])
        guard = combined[old]
        if np.any(single > 0):
            keeps_protected = np.isin(pool[i, choices], protected[i]).all(-1)
            if not keeps_protected.any():
                raise ValueError("An active proposal list lost its protected two-search incumbent")
            guard = max(guard, combined[keeps_protected].max())
        for mode, (weight, joint) in policies.items():
            use = double if joint else single
            joined = np.where(single > 0, combined + weight * use, -np.inf)
            select = int(joined.argmax())
            replacement = pool[i, choices[select]].tolist() if joined[select] > guard + MARGIN else protected[i]
            outputs[mode].append(replacement)
    for mode, rows in outputs.items():
        write_jsonl(out / f"{split}.{mode}.{seed}.jsonl",
                    ({"id": label["id"], "set": docs} for label, docs in zip(labels, rows, strict=True)))
    before = protected
    return {name: scores_for(labels, rows) for name, rows in {**outputs,"prior":before}.items()}, {
        name: sum(set(a)!=set(b) for a,b in zip(rows,before,strict=True)) for name, rows in outputs.items()}


def evaluate(work, packed, source, previous, baseline, fallback, ranker, fits, out, lock, split):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    if split == "tune":
        methods = POLICIES
    else:
        selected = read_json(lock)["chosen"]
        methods = {selected: POLICIES[selected]}
    results, changes = [], []
    for seed in SEEDS:
        values, changed = evaluate_seed(work, source, packed, previous, baseline, fallback, ranker, fits, out, split, methods, seed)
        results.append(values)
        changes.append(changed)
        print("seed",seed, {k:round(float(v[:,0].mean()),5) for k,v in values.items()}, changed, flush=True)
    means = {k: np.mean([r[k] for r in results],axis=0) for k in results[0]}
    summaries = {k: summarize(v,labels,METRICS) for k,v in means.items()}
    differences = {k: {hop: paired_interval(v-means["prior"],labels,m,METRICS)
                       for hop,m in slices(labels).items()} for k,v in means.items() if k!="prior"}
    if split == "tune":
        prior = summaries["prior"]["all"]
        acceptable = [k for k,v in summaries.items() if v["all"]["complete"]>=prior["complete"]
                      and v["all"]["recall"]>=prior["recall"]]
        pick = max(acceptable,key=lambda k:(np.mean([summaries[k][str(h)]["complete"] for h in (2,3,4)]),
                                            summaries[k]["all"]["complete"],k=="prior"))
        write_json(lock,{"chosen":pick,"questions":len(labels),
                         "criterion":"hop-macro Complete@5 with no overall recall/completeness loss"})
    else:
        pick = next(iter(methods))
    write_json(out / "results.json", {"systems":summaries,"chosen":pick,"paired":differences,
                                      "changes_by_seed":changes,"margin":MARGIN})
    print("MULTIBRIDGE_RANK_COMPLETE",split,pick,summaries[pick]["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","packed","source","previous","ranker","fits","out","lock"):
        p.add_argument(name,type=Path)
    p.add_argument("--baseline",required=True)
    p.add_argument("--fallback",type=Path,required=True)
    p.add_argument("--split",default="tune")
    a=p.parse_args()
    evaluate(a.work,a.packed,a.source,a.previous,a.baseline,a.fallback,a.ranker,a.fits,a.out,a.lock,a.split)
