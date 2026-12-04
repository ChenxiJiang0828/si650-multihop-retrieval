"""Fit a set-outcome ranker on beam proposals and genuine near misses."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aggregate import paired_interval
from .chain_decode import QWEN_PRIOR, ChainPosterior, beam_search
from .chain_experiment import METRICS, scores_for
from .chain_model import METHOD, ChainScorer, query_vectors
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, slices, summarize
from .iterative_qwen import load_scores, standardize
from .iterative_sets import context_head, load_packed, normalized_scores
from .settings import BUDGET, CANDIDATES, SEEDS


WIDTH = 2 * CANDIDATES
EPOCHS = 8
BATCH = 64
MODES = {"new_only": 0., "learned_70": .3, "learned_40": .6}
CONSERVATIVE = {"learned_70_gate": (.3, .4), "learned_40_gate": (.6, .4)}


class OutcomeRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.doc = nn.Sequential(nn.Linear(width + 2, 64), nn.LayerNorm(64), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(3 * 64 + 4, 96), nn.LayerNorm(96),
                                 nn.GELU(), nn.Dropout(.10), nn.Linear(96, 3))

    def forward(self, doc, groups, side):
        idx = torch.arange(len(doc), device=doc.device)[:, None, None]
        p = self.doc(doc)[idx, groups]
        aggregation = torch.cat((p.mean(-2), p.amax(-2), p.amin(-2), side), dim=-1)
        return self.mix(aggregation)


@torch.no_grad()
def prepare(work, feature_file, records_path, q_path, ranker, fits, split, seed, prior_sets=None, cross_scores=None):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    records = read_jsonl(records_path / f"{split}.lit.candidates.jsonl")
    items = align(labels, records)
    pools = [[int(d) for d in r["methods"][METHOD]["pool"]] for _, r in items]
    sets = [[tuple(sorted(pools[i].index(d) for d in s)) for s in r["methods"][METHOD]["sets"]]
            for i, (_, r) in enumerate(items)]
    contexts, rows = load_packed(feature_file, split, METHOD)
    query = query_vectors(q_path, len(items))
    base = context_head(ranker, METHOD, seed, contexts.shape[-1])
    state = torch.load(fits / str(seed) / "model.pt", map_location="cuda", weights_only=True)
    chain = ChainScorer(state["width"], state["query_width"]).cuda().eval()
    chain.load_state_dict(state["weights"])
    prior = [tuple(sorted(pools[i].index(d) for d in x["set"]))
             for i, (_, x) in enumerate(align(labels, prior_sets))] if prior_sets is not None else None

    data = {k: [] for k in ("doc", "groups", "side", "valid", "indicators", "incumbent", "legacy", "old_count")}
    for block in batches(len(items), 48):
        vectors, evidence = base.encode_pool(contexts[rows["pool"][block]], rows["extra"][block])
        support, terminal, links, hops = chain(vectors, evidence, query[block])
        if cross_scores is not None:
            bias = QWEN_PRIOR * standardize(cross_scores[block]).clamp(-3.0, 3.0)
            support, terminal = support + bias, terminal + bias
        terminal_p = terminal.softmax(-1)
        data["doc"].append(torch.cat((vectors, support[..., None], terminal[..., None]), dim=-1))
        bank = support.softmax(-1).cpu().numpy()
        beam = beam_search(support, terminal, links, hops)
        if prior is None:
            old_scores, _ = base.score_sets(vectors, evidence, rows["choices"][block])
            incumbent = old_scores.argmax(-1).cpu().numpy()
        block_groups = []
        for j in range(len(vectors)):
            i = block.start + j
            old = sets[i]
            current = old[incumbent[j]] if prior is None else prior[i]
            ref = list(dict.fromkeys([*old, current]))
            graph = ChainPosterior([(a[j], b[j]) for a, b in beam], bank[j])
            proposed = graph.proposals(ref, current)
            if len(ref) > CANDIDATES:
                proposed = proposed[:WIDTH - len(ref)]
            real = [*ref, *proposed]
            score = graph.utility(real)
            score = score / max(float(score.max()), .01)
            valid = np.arange(WIDTH) < len(real)
            pad = WIDTH - len(real)
            block_groups.append(real + [current] * pad)
            hits = set(labels[i]["gold"])
            sampled = [set(pools[i][d] for d in g) for g in real]
            targets = [[hits.issubset(s), len(hits & s) / len(hits), labels[i]["last"] in s] for s in sampled]
            data["indicators"].append(np.pad(np.asarray(targets, dtype=np.float32), ((0, pad), (0, 0))))
            data["valid"].append(valid)
            data["incumbent"].append(real.index(current))
            data["old_count"].append(len(ref))
            data["side"].append(np.pad(score, (0, pad), constant_values=0))

        choices = torch.tensor(block_groups, device="cuda", dtype=torch.long)
        at = torch.arange(len(vectors), device="cuda")[:, None, None]
        ctx, _ = base.score_sets(vectors, evidence, choices)
        support_sum = support.softmax(-1)[at, choices].sum(-1)
        terminal_sum = terminal_p[at, choices].sum(-1)
        data["legacy"].append(ctx)
        data["groups"].append(choices)
        data.setdefault("support", []).append(torch.stack((support_sum, terminal_sum), dim=-1))

    arrays = {k: torch.cat(data[k]) for k in ("doc", "groups", "legacy", "support")}
    for k in ("side", "indicators", "valid", "incumbent", "old_count"):
        arrays[k] = torch.from_numpy(np.asarray(data[k])).to("cuda")
    arrays["side"] = torch.cat((arrays["side"].float().unsqueeze(-1), arrays["support"],
                               arrays["legacy"].unsqueeze(-1)), dim=-1)
    return labels, np.asarray(pools), arrays


def objective(logits, labels, valid):
    weights = logits.new_tensor([1., .60, .25])
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss = ((bce * weights).sum(-1) * valid).sum() / valid.sum()
    rewards = (3 * labels[..., 0] + 4 * labels[..., 1] + labels[..., 2]).masked_fill(~valid, -torch.inf)
    logits = (logits * weights).sum(-1).masked_fill(~valid, -torch.inf)
    list_loss = -(rewards.softmax(-1) * logits.log_softmax(-1).masked_fill(~valid, 0)).sum(-1).mean()
    return loss + 0.55 * list_loss


def fit(work, packed, prior, q_file, ranker, fits, out, seed):
    start = perf_counter()
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    labels, _, data = prepare(work, packed, prior, q_file, ranker, fits, "train", seed)
    width = data["doc"].shape[-1] - 2
    model = OutcomeRanker(width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.01)
    trace = []
    for epoch in range(EPOCHS):
        order = random.permutation(len(labels))
        losses = []
        for block in batches(len(order), BATCH):
            ids = order[block]
            output = model(data["doc"][ids], data["groups"][ids], data["side"][ids])
            loss = objective(output, data["indicators"][ids], data["valid"][ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach()))
        trace.append(float(np.mean(losses)))
        print(f"Set-outcome seed {seed} epoch {epoch+1}/{EPOCHS} {trace[-1]:.5f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "width": width}, out / "outcome.pt.next")
    (out / "outcome.pt.next").replace(out / "outcome.pt")
    write_json(out / "outcome_fit.json", {"seed":seed, "questions":len(labels), "epochs":EPOCHS,
                                          "updates":EPOCHS * len(list(batches(len(labels), BATCH))),
                                          "seconds":perf_counter()-start, "loss":trace,
                                          "parameters":sum(p.numel() for p in model.parameters())})


@torch.inference_mode()
def replay_seed(work, packed, prior, ranker, fits, out, split, seed, names, baseline_method):
    records = read_jsonl(prior / f"{split}.lit.candidates.jsonl")
    first = read_jsonl(prior / f"{split}.{baseline_method}.{seed}.jsonl")
    raw = torch.from_numpy(load_scores(prior / "qwen" / split, records)).to("cuda", dtype=torch.float32)
    labels, pools, panel = prepare(work, packed / "listwise_features.npz", prior, packed / f"{split}.qwen.npz",
                                  ranker, fits, split, seed, first, raw)
    state = torch.load(fits / str(seed) / "outcome.pt", map_location="cuda", weights_only=True)
    model = OutcomeRanker(state["width"]).cuda().eval()
    model.load_state_dict(state["weights"])
    choices = panel["groups"].cpu().numpy()
    valid = panel["valid"].sum(-1).cpu().numpy()
    incumbent = panel["incumbent"].cpu().numpy()
    old_count = panel["old_count"].cpu().numpy()
    ctx = panel["legacy"].cpu().numpy()
    raw_qwen = raw[torch.arange(len(labels), device="cuda")[:, None, None], panel["groups"]].mean(-1).cpu().numpy()
    prediction = torch.cat([model(panel["doc"][b], panel["groups"][b], panel["side"][b]).sigmoid().cpu()
                            for b in batches(len(labels), 64)]).numpy()
    arrays, forecasts = {}, {name: [] for name in names}
    forecasts["prior"] = [r["set"] for r in first]
    for i, arm in enumerate(prediction):
        n = valid[i]
        utility = arm[:n] @ np.asarray([1., .45, .18])
        legacy = .6 * normalized_scores(ctx[i, :n]) + .4 * normalized_scores(raw_qwen[i, :n])
        novel = normalized_scores((utility - utility.mean()) * 4.)
        for name in names:
            if name == "legacy_proposals":
                best = utility[:old_count[i]].argmax()
            else:
                weight, margin = CONSERVATIVE[name] if name in CONSERVATIVE else (MODES[name], .12)
                combined = weight * legacy + (1 - weight) * novel
                best = combined.argmax()
                if combined[best] <= combined[incumbent[i]] + margin:
                    best = incumbent[i]
            forecasts[name].append(pools[i, choices[i, best]].tolist())
    for name, rows in forecasts.items():
        arrays[name] = scores_for(labels, rows)
        if name in names:
            write_jsonl(out / f"{split}.{name}.{seed}.jsonl",
                        ({"id": q["id"],"set": r} for q,r in zip(labels, rows, strict=True)))
    return arrays


def evaluate(work, packed, prior, ranker, fits, out, lock, split, baseline_method):
    names = tuple(MODES) + tuple(CONSERVATIVE) + ("legacy_proposals",) if split=="tune" else (read_json(lock)["chosen"],)
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    values = []
    for seed in SEEDS:
        results = replay_seed(work, packed, prior, ranker, fits, out, split, seed, names, baseline_method)
        values.append(results)
        print("seed", seed, {k: round(float(v[:,0].mean()), 5) for k,v in results.items()}, flush=True)
    vectors = {k: np.mean([r[k] for r in values], axis=0) for k in values[0]}
    summaries = {k:summarize(v,labels,METRICS) for k,v in vectors.items()}
    paired = {k:{h:paired_interval(v-vectors["prior"],labels,m,METRICS)
                 for h,m in slices(labels).items()} for k,v in vectors.items() if k!="prior"}
    if split=="tune":
        base = summaries["prior"]["all"]
        valid = [k for k,v in summaries.items() if v["all"]["complete"]>=base["complete"]
                 and v["all"]["recall"]>=base["recall"]]
        chosen = max(valid, key=lambda k:(np.mean([summaries[k][str(h)]["complete"] for h in (2,3,4)]),
                                          summaries[k]["all"]["complete"],k=="prior"))
        write_json(lock, {"chosen":chosen,"questions":len(labels),"seed_count":len(SEEDS),"module":"chain_outcome",
                          "criterion":"maximum hop-macro Complete@5 without overall recall or completeness loss"})
    else:
        chosen = names[0]
    write_json(out/"results.json", {"systems":summaries,"paired":paired,"chosen":chosen,"max_outcomes_per_query":WIDTH})
    print("OUTCOME_REPLAY_COMPLETE",split,chosen,summaries[chosen]["all"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"))
    for name in ("work","packed","prior","ranker","fits","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--queries",type=Path)
    p.add_argument("--split",default="tune")
    p.add_argument("--baseline-method",default="second_100")
    a=p.parse_args()
    if a.stage=="fit":
        fit(a.work,a.packed,a.prior,a.queries,a.ranker,a.fits,a.output,a.seed)
    else:
        evaluate(a.work,a.packed,a.prior,a.ranker,a.fits,a.output,a.lock,a.split,a.baseline_method)
