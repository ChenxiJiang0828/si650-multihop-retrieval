"""Compare evidence-chain decoding and rescoring with identical 60-passage pools."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .aggregate import paired_interval
from .chain_decode import BEAM, QWEN_PRIOR, ChainPosterior, beam_search
from .chain_model import METHOD, ChainScorer, query_vectors
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, candidate_status, slices, summarize, support_metrics
from .iterative_qwen import load_scores, standardize
from .iterative_sets import context_head, normalized_scores, load_packed
from .settings import BUDGET, CANDIDATES, SEEDS


SYSTEMS = ("independent", "existing", "chains", "hybrid_25", "hybrid_50", "hybrid_75")
METRICS = ("complete", "recall", "support_f1", "answer_passage")
BLENDS = {"hybrid_25": .25, "hybrid_50": .50, "hybrid_75": .75}
MARGIN = .10


def scores_for(labels, rows):
    return np.asarray([[*support_metrics(set(l["gold"]), r), l["last"] in r]
                       for l, r in zip(labels, rows, strict=True)])


def take_best(scores, initial, eligible):
    selected = int(np.argmax(scores[:eligible]))
    return selected if scores[selected] > scores[initial] + MARGIN else initial


@torch.inference_mode()
def score_seed(work, packed, prior, ranker, fits, destination, split, seed, methods):
    start = perf_counter()
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    records = read_jsonl(prior / f"{split}.lit.candidates.jsonl")
    reference = read_jsonl(prior / f"{split}.second_100.{seed}.jsonl")
    pools = [r["methods"][METHOD]["pool"] for _, r in align(labels, records)]
    align(labels, reference)
    pool_choices = [[tuple(pools[i].index(d) for d in g) for g in r["methods"][METHOD]["sets"]]
                    for i, r in enumerate(records)]
    incumbent = [tuple(pools[i].index(d) for d in r["set"]) for i, r in enumerate(reference)]
    x, rows = load_packed(packed / "listwise_features.npz", split, METHOD)
    q = query_vectors(packed / f"{split}.qwen.npz", len(labels))
    raw = torch.from_numpy(load_scores(prior / "qwen" / split, records)).to("cuda", dtype=torch.float32)
    base = context_head(ranker, METHOD, seed, x.shape[-1])
    state = torch.load(fits / str(seed) / "model.pt", map_location="cuda", weights_only=True)
    scorer = ChainScorer(state["width"], state["query_width"]).cuda().eval()
    scorer.load_state_dict(state["weights"])
    result = {k: [] for k in methods}
    ceilings = {"existing": [], "expanded": []}
    candidate_counts, hop_correct = [], 0
    for block in batches(len(records), 48):
        start_block = block.start
        vectors, prior_logits = base.encode_pool(x[rows["pool"][block]], rows["extra"][block])
        support, terminal, links, hops = scorer(vectors, prior_logits, q[block])
        bias = QWEN_PRIOR * standardize(raw[block]).clamp(-3.0, 3.0)
        support, terminal = support + bias, terminal + bias
        unigram = support.softmax(-1).cpu().numpy()
        hop_nb = hops.argmax(-1).cpu().numpy() + 2
        hop_correct += sum(int(d == l["hop"]) for d, l in zip(hop_nb, labels[block], strict=True))
        beam = beam_search(support, terminal, links, hops)
        block_groups, block_scores, existing_counts = [], [], []
        for i in range(len(vectors)):
            j = start_block + i
            posterior = ChainPosterior([(p[i], w[i]) for p, w in beam], unigram[i])
            old = [tuple(sorted(g)) for g in pool_choices[j]]
            initial = tuple(sorted(incumbent[j]))
            control = list(dict.fromkeys([*old, initial]))
            extra = posterior.proposals(control, initial)
            options = [*control, *extra]
            values = posterior.utility(options)
            block_groups.append(options)
            block_scores.append(values)
            existing_counts.append(len(control))
            candidate_counts.append(len(options))
            gold = set(labels[j]["gold"])
            for stage, index_sets in (("existing", control), ("expanded", options)):
                groups = [[pools[j][d] for d in s] for s in index_sets]
                ceilings[stage].append(candidate_status(gold, pools[j], groups)[1])

        width = max(map(len, block_groups))
        dense = [groups + [groups[-1]] * (width - len(groups)) for groups in block_groups]
        choices = torch.tensor(dense, device="cuda")
        previous, _ = base.score_sets(vectors, prior_logits, choices)
        ix = torch.arange(len(vectors), device="cuda")[:, None, None]
        pairs = raw[block][ix, choices].mean(-1).cpu().numpy()
        previous = previous.cpu().numpy()

        for i, (groups, utility, existing) in enumerate(zip(block_groups, block_scores, existing_counts, strict=True)):
            j = start_block + i
            initial = groups.index(tuple(sorted(incumbent[j])))
            size = len(groups)
            old_score = 0.6 * normalized_scores(previous[i, :size]) + 0.4 * normalized_scores(pairs[i, :size])
            chain_score = normalized_scores(utility / max(float(utility.max()), 0.01))
            reranked = {"existing": int(utility[:existing].argmax()), "chains": int(utility.argmax())}
            for name, blending in BLENDS.items():
                mixed = (1 - blending) * old_score + blending * chain_score
                reranked[name] = take_best(mixed, initial, size)
            if "independent" in methods:
                top = np.argsort(-unigram[i], kind="stable")[:BUDGET]
                result["independent"].append([pools[j][int(d)] for d in top])
            for name in reranked.keys() & result.keys():
                result[name].append([pools[j][d] for d in groups[reranked[name]]])

    outputs = {name: scores_for(labels, a) for name, a in result.items()}
    outputs["prior"] = scores_for(labels, [r["set"] for r in reference])
    for name, payload in result.items():
        if any(len(set(row)) != BUDGET for row in payload):
            raise ValueError("Each result must have five different passages")
        write_jsonl(destination / f"{split}.{name}.{seed}.jsonl",
                    ({"id": l["id"], "set": a} for l, a in zip(labels, payload, strict=True)))
    stats = {"seconds": perf_counter() - start, "seed": seed, "questions": len(labels),
             "mean_candidates": float(np.mean(candidate_counts)), "max_candidates": max(candidate_counts),
             "hop_accuracy": hop_correct / len(labels)}
    return outputs, {k: np.asarray(v) for k, v in ceilings.items()}, stats


def select(calibration):
    prior = calibration["prior"]["all"]
    allowed = [name for name, metrics in calibration.items()
               if metrics["all"]["complete"] >= prior["complete"] and metrics["all"]["recall"] >= prior["recall"]]
    return max(allowed, key=lambda name: (np.mean([calibration[name][str(h)]["complete"] for h in (2, 3, 4)]),
                                          calibration[name]["all"]["complete"], name == "prior"))


def evaluate(work, packed, prior, ranker, fits, destination, lock, split):
    methods = SYSTEMS if split == "tune" else (read_json(lock)["chosen"],)
    if methods == ("prior",):
        raise ValueError("No new retrieval method passed calibration")
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    measures, ceiling_records, profiles = [], [], []
    for seed in SEEDS:
        data, ceiling, profile = score_seed(work, packed, prior, ranker, fits, destination, split, seed, methods)
        measures.append(data)
        ceiling_records.append(ceiling)
        profiles.append(profile)
        print(seed, {k: round(float(a[:, 0].mean()), 4) for k, a in data.items()}, profile, flush=True)
    averaged = {k: np.mean([m[k] for m in measures], axis=0) for k in measures[0]}
    summaries = {k: summarize(a, labels, METRICS) for k, a in averaged.items()}
    paired = {k: {h: paired_interval(a - averaged["prior"], labels, m, METRICS)
                  for h, m in slices(labels).items()} for k, a in averaged.items() if k != "prior"}
    candidate_stats = {k: summarize(np.mean([a[k] for a in ceiling_records], axis=0)[:, None],
                                    labels, ("complete_proposal",)) for k in ceiling_records[0]}
    choice = select(summaries) if split == "tune" else methods[0]
    if split == "tune":
        write_json(lock, {"chosen": choice, "questions": len(labels),
                           "criterion": "best hop-macro Complete@5 with overall completeness and recall guards"})
    write_json(destination / "results.json", {"systems": summaries, "paired": paired, "chosen": choice,
               "proposal_ceiling": candidate_stats, "profiles": profiles, "beam": BEAM,
               "extra_proposals_limit": CANDIDATES, "qwen_prior": QWEN_PRIOR})
    print("CHAIN_EVALUATION_COMPLETE", split, choice, summaries[choice]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for value in ("work", "packed", "prior", "ranker", "fits", "destination", "lock"):
        p.add_argument(value, type=Path)
    p.add_argument("--split", choices=("tune", "dev"), default="tune")
    a = p.parse_args()
    evaluate(a.work, a.packed, a.prior, a.ranker, a.fits, a.destination, a.lock, a.split)
