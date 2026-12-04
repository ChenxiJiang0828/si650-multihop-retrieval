"""Propose evidence sets using pool support estimates and learned complementarity."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl
from .encode import batches
from .experiment import align, candidate_status, slices, summarize, support_metrics
from .literature_rank import construct, load_inputs
from .retrieval import unique
from .settings import BUDGET, CANDIDATES, POOL, SEEDS


MODES = ("original", "marginal", "conditional")
FIT_SEED = 17
BATCH = 64
EPOCHS = 6
KEEP = 12
PAIR_INDEX = tuple(zip(*combinations(range(BUDGET), 2)))


class Complementarity(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.anchor = nn.Linear(width, 64, bias=False)
        self.target = nn.Linear(width, 64, bias=False)
        nn.init.zeros_(self.target.weight)

    def forward(self, pool):
        return self.anchor(pool) @ self.target(pool).transpose(1, 2) / 8


def context_head(previous, method, seed, dims):
    state = torch.load(previous / "runs" / f"{method}-context-{seed}" / "model.pt",
                       map_location="cuda", weights_only=True)
    head = construct("context", dims)
    head.load_state_dict(state["model"])
    return head.eval()


def load_packed(path, split, method):
    with np.load(path) as packed:
        features = torch.from_numpy(packed["features"]).to("cuda")
        rows = load_inputs(packed, split, method)
    return features, rows


@torch.no_grad()
def context_signals(head, features, rows):
    representations, supports = [], []
    for batch in batches(len(rows["pool"]), BATCH):
        context, logits = head.encode_pool(features[rows["pool"][batch]], rows["extra"][batch])
        representations.append(context)
        supports.append(logits)
    return torch.cat(representations), torch.cat(supports)


def conditional_loss(complements, logits, gold):
    # Uniform random order of available gold passages, with masks for incomplete pools.
    order = torch.rand(gold.shape, device=gold.device).masked_fill(~gold, -1).topk(3, dim=-1).indices
    counts = gold.sum(-1)
    batch = torch.arange(len(gold), device=gold.device)[:, None]
    used = torch.zeros_like(gold)
    delta = torch.zeros_like(logits)
    losses, samples = [], 0
    for depth in range(3):
        anchor = order[:, depth:depth + 1]
        used = used.scatter(1, anchor, True)
        delta = delta + complements[batch, anchor].squeeze(1)
        valid = counts > depth + 1
        target = gold & ~used
        score = (logits + delta / (depth + 1)).masked_fill(used, -torch.inf)
        terms = score.log_softmax(-1).masked_fill(~target, 0).sum(-1)
        losses.append((-terms / (counts - depth - 1).clamp_min(1))[valid].sum())
        samples = samples + valid.sum()
    return torch.stack(losses).sum() / samples.clamp_min(1)


def fit(packed, previous, out, method):
    torch.manual_seed(FIT_SEED)
    rng = np.random.default_rng(FIT_SEED)
    features, rows = load_packed(packed, "train", method)
    head = context_head(previous, method, FIT_SEED, features.shape[-1])
    vectors, logits = context_signals(head, features, rows)
    labels = rows["positive"]
    fitted = Complementarity(vectors.shape[-1]).to("cuda")
    opt = torch.optim.AdamW(fitted.parameters(), lr=0.0005, weight_decay=0.01)
    losses, steps = [], 0
    started = perf_counter()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(labels))
        values = []
        for batch in batches(len(order), BATCH):
            ids = order[batch]
            loss = conditional_loss(fitted(vectors[ids]), logits[ids], labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(fitted.parameters(), 2.0)
            opt.step()
            steps += 1
            values.append(float(loss.detach()))
        epoch_loss = float(np.mean(values))
        losses.append(epoch_loss)
        print(f"Complementarity epoch {epoch+1}/{EPOCHS}: {epoch_loss:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "complementarity.part"
    torch.save({"model": fitted.state_dict(), "width": vectors.shape[-1]}, pending)
    pending.replace(out / "complementarity.pt")
    write_json(out / "complementarity_fit.json", {
        "seed": FIT_SEED, "epochs": EPOCHS, "steps": steps, "batch": BATCH,
        "fit_questions": len(labels), "losses": losses, "seconds": perf_counter() - started,
    })


def normalized_scores(logits):
    return np.clip((logits - logits.mean()) / max(float(logits.std()), 0.5), -4.0, 4.0)


def complete_prefixes(prefix, relevance, relationships, duplicate):
    choices = prefix.copy()
    rows = np.arange(len(choices))[:, None]
    while choices.shape[1] < BUDGET:
        bonus = relationships[choices].mean(axis=1)
        penalty = duplicate[choices].sum(axis=1)
        scores = relevance[None, :] + bonus - 0.18 * penalty
        scores[rows, choices] = -np.inf
        choices = np.column_stack((choices, scores.argmax(-1)))
    return np.sort(choices, axis=1)


def build_list(original, frozen, titles, logits, conditional=None):
    relevance = normalized_scores(logits)
    duplicate = np.equal.outer(titles, titles)
    relationships = np.zeros((POOL, POOL), dtype=np.float32)
    if conditional is not None:
        # Limit changes for off-gold prefixes, which are common during inference.
        relationships = 0.65 * normalized_scores(conditional)
    anchors = np.argsort(-relevance, kind="stable")[:30]
    edge_scores = relevance[None, :] + relationships[anchors] - 0.18 * duplicate[anchors]
    edge_scores[np.arange(len(anchors)), anchors] = -np.inf
    second = np.argsort(-edge_scores, axis=1, kind="stable")[:, :2]
    pairs = np.column_stack((np.repeat(anchors, 2), second.ravel()))
    groups = np.concatenate((
        complete_prefixes(np.arange(POOL)[:, None], relevance, relationships, duplicate),
        complete_prefixes(pairs, relevance, relationships, duplicate),
        np.sort(original, axis=1),
    ))
    options = np.asarray(unique(tuple(row) for row in groups), dtype=np.int16)
    left, right = PAIR_INDEX
    a, b = options[:, left], options[:, right]
    affinity = (relationships[a, b] + relationships[b, a]).mean(axis=1) / 2
    quality = relevance[options].mean(-1) + 0.4 * affinity - 0.18 * duplicate[a, b].mean(-1)
    index = {tuple(row): i for i, row in enumerate(options)}
    retain = [index[tuple(sorted(row))] for row in [*original[:KEEP - 1], frozen]]
    chosen = unique(retain)
    allowed = np.ones(len(options), dtype=bool)
    allowed[chosen] = False
    seen_docs = np.bincount(options[chosen].ravel(), minlength=POOL)
    seen_pairs = np.zeros((POOL, POOL), dtype=np.int32)
    np.add.at(seen_pairs, (a[chosen], b[chosen]), 1)
    while len(chosen) < CANDIDATES:
        novel_docs = (1 + seen_docs[options]) ** -0.75
        novel_pairs = (1 + seen_pairs[a, b]) ** -0.75
        utility = 0.5 * quality + 0.65 * novel_docs.mean(-1) + 0.95 * novel_pairs.mean(-1)
        utility[~allowed] = -np.inf
        selected = int(utility.argmax())
        chosen.append(selected)
        allowed[selected] = False
        seen_docs[options[selected]] += 1
        np.add.at(seen_pairs, (a[selected], b[selected]), 1)
    return options[chosen]


def candidate_lists(features, rows, records, docs, previous, fitted, method, modes, guide_method=None):
    old = rows["choices"].cpu().numpy()
    result = {"original": old}
    if not any(name != "original" for name in modes):
        return result
    generator = context_head(previous, guide_method or method, FIT_SEED, features.shape[-1])
    vectors, logits = context_signals(generator, features, rows)
    logits = logits.cpu().numpy()
    complements = None
    if "conditional" in modes:
        state = torch.load(fitted / "complementarity.pt", map_location="cuda", weights_only=True)
        model = Complementarity(state["width"]).to("cuda").eval()
        model.load_state_dict(state["model"])
        with torch.no_grad():
            complements = torch.cat([model(vectors[b]).cpu() for b in batches(len(vectors), BATCH)]).numpy()
    alternatives = {name: [] for name in modes if name != "original"}
    for i, row in enumerate(records):
        candidate = row["methods"][method]
        pool = candidate["pool"]
        titles = [docs[d]["title"].casefold() for d in pool]
        frozen = [pool.index(d) for d in candidate["frozen"]]
        for name, lists in alternatives.items():
            relation = complements[i] if name == "conditional" else None
            lists.append(build_list(old[i], frozen, titles, logits[i], relation))
    return {**result, **{name: np.asarray(values) for name, values in alternatives.items()}}


@torch.inference_mode()
def score_lists(features, rows, candidates, previous, method):
    lists = {k: torch.from_numpy(values.astype(np.int64)).to("cuda") for k, values in candidates.items()}
    predicted = {k: [] for k in lists}
    for seed in SEEDS:
        head = context_head(previous, method, seed, features.shape[-1])
        choices = {k: [] for k in lists}
        for batch in batches(len(rows["pool"]), BATCH):
            vectors, supports = head.encode_pool(features[rows["pool"][batch]], rows["extra"][batch])
            for name, proposed in lists.items():
                current = proposed[batch]
                scores, _ = head.score_sets(vectors, supports, current)
                selected = scores.argmax(-1)
                order = torch.arange(len(selected), device="cuda")
                choices[name].append(current[order, selected].cpu().numpy())
        for name, results in choices.items():
            predicted[name].append(np.concatenate(results))
    return {k: np.asarray(v) for k, v in predicted.items()}


def summarize_predictions(labels, records, candidates, predicted, method, split, out, pool_names=None):
    gold = [set(row["gold"]) for row in labels]
    aligned = align(records, labels)
    pool_names = pool_names or dict.fromkeys(candidates, method)
    pool_tables = {key: np.asarray([r["methods"][key]["pool"] for r, _ in aligned])
                   for key in set(pool_names.values())}
    metric_names = ("complete", "recall", "f1")
    payload = {"method": method, "split": split, "systems": {}}
    baseline = None
    for name, chosen in predicted.items():
        pools = pool_tables[pool_names[name]]
        full_sets = np.take_along_axis(pools[:, None, :], candidates[name], axis=2)
        assert all(len({tuple(sorted(group)) for group in sets}) == CANDIDATES for sets in full_sets)
        coverage = np.asarray([candidate_status(g, pool, groups) for g, pool, groups in
                               zip(gold, pools, full_sets, strict=True)])
        selected = np.take_along_axis(pools[None, :, :], chosen, axis=2)
        raw = np.asarray([[support_metrics(g, result) for g, result in zip(gold, seed, strict=True)]
                          for seed in selected])
        scores = raw.mean(0)
        if baseline is None:
            baseline = scores
        measures = summarize(scores, labels, metric_names)
        for key, mask in slices(labels).items():
            if not mask.any():
                continue
            eligible = mask & (coverage[:, 1] == 1)
            measures[key]["conditional"] = float(scores[eligible, 0].mean()) if eligible.any() else None
        payload["systems"][name] = {
            "scores": measures, "coverage": summarize(coverage, labels, ("pool_complete", "set_complete")),
            "seeds": dict(zip(SEEDS, raw[:, :, 0].mean(1).tolist(), strict=True)),
            "paired": {h: paired_interval(scores - baseline, labels, mask, metric_names)
                       for h, mask in slices(labels).items() if mask.any()},
        }
        for seed, answers in zip(SEEDS, selected, strict=True):
            write_jsonl(out / f"{split}.{name}.{seed}.jsonl",
                        ({"id": row["id"], "set": group.tolist()} for row, group in zip(records, answers, strict=True)))
        print(f"{split} {name}: {measures['all']}, coverage {payload['systems'][name]['coverage']['all']}", flush=True)
    return payload


def evaluate(work, packed, records_dir, previous, fitted, out, split, method, modes):
    started = perf_counter()
    features, rows = load_packed(packed, split, method)
    records = read_jsonl(records_dir / f"{split}.lit.candidates.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    candidates = candidate_lists(features, rows, records, docs, previous, fitted, method, modes)
    predicted = score_lists(features, rows, candidates, previous, method)
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    payload = summarize_predictions(labels, records, candidates, predicted, method, split, out)
    payload["seconds"] = perf_counter() - started
    write_json(out / f"{split}_sets.json", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    train = sub.add_parser("fit")
    train.add_argument("packed", type=Path)
    train.add_argument("previous", type=Path)
    train.add_argument("out", type=Path)
    train.add_argument("--method", default="both")
    test = sub.add_parser("evaluate")
    for key in ("work", "packed", "records_dir", "previous", "fitted", "out"):
        test.add_argument(key, type=Path)
    test.add_argument("--split", default="tune")
    test.add_argument("--method", default="both")
    test.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.packed, args.previous, args.out, args.method)
    else:
        evaluate(args.work, args.packed, args.records_dir, args.previous,
                 args.fitted, args.out, args.split, args.method, args.modes)


if __name__ == "__main__":
    main()
