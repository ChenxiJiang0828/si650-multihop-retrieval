"""Learn the answer passage and remaining supports in a fixed retrieval pool."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import read_jsonl, write_json
from .encode import batches
from .experiment import align
from .iterative_sets import Complementarity, context_head, context_signals, load_packed


METHOD = "both"
EPOCHS = 8
BATCH = 96
MAX_HOPS = 4


class ChainScorer(nn.Module):
    def __init__(self, width, query_width):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.12))
        self.support = nn.Linear(width, 1)
        self.answer = nn.Linear(width, 1)
        self.link = Complementarity(width)
        self.hops = nn.Sequential(nn.LayerNorm(query_width), nn.Linear(query_width, width),
                                  nn.GELU(), nn.Dropout(0.12), nn.Linear(width, MAX_HOPS - 1))

    def forward(self, pool, prior, query):
        doc = pool + self.context(pool)
        support = self.support(doc).squeeze(-1) + prior
        terminal = support + self.answer(doc).squeeze(-1)
        return support, terminal, self.link(doc), self.hops(query)


def query_vectors(path, size):
    with np.load(path) as data:
        vectors = data["vectors"]
    if len(vectors) != size:
        raise ValueError("Question vectors and the retrieval panel have different sizes")
    return torch.from_numpy(vectors).to("cuda", dtype=torch.float32)


def soft_support_loss(logits, goal, eligible):
    hits = goal.sum(-1).clamp_min(1)
    terms = logits.log_softmax(-1).masked_fill(~goal, 0)
    return (-terms.sum(-1) / hits * eligible).sum() / eligible.sum().clamp_min(1)


def training_loss(predictions, gold, last, hops):
    support, terminal, edges, length = predictions
    terminal_present = last.any(-1)
    first = last.long().argmax(-1)
    identity = torch.arange(len(gold), device=gold.device)
    positions = torch.rand_like(support).masked_fill(~(gold & ~last), -torch.inf).topk(MAX_HOPS - 1).indices
    used = F.one_hot(first, num_classes=support.shape[-1]).bool()
    link = edges[identity, first]
    terms = []
    for depth in range(MAX_HOPS - 1):
        targets = gold & ~used
        conditional = (support + link / (depth + 1)).masked_fill(used, -torch.inf)
        terms.append(soft_support_loss(conditional, targets, terminal_present & targets.any(-1)))
        next_doc = positions[:, depth]
        used = used | F.one_hot(next_doc, num_classes=support.shape[-1]).bool()
        link = link + edges[identity, next_doc]
    return (soft_support_loss(support, gold, gold.any(-1)) + soft_support_loss(terminal, last, terminal_present)
            + torch.stack(terms).mean() + 0.35 * F.cross_entropy(length, hops))


def fit(work, features_path, retrieval, q_path, ranker, out, seed):
    started = perf_counter()
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    labels = read_jsonl(work / "train.labels.jsonl")
    records = read_jsonl(retrieval / "train.lit.candidates.jsonl")
    aligned = align(labels, records)
    pools = [r["methods"][METHOD]["pool"] for _, r in aligned]
    last = torch.tensor([[d == label["last"] for d in group] for label, group in zip(labels, pools, strict=True)],
                        device="cuda")
    hops = torch.tensor([r["hop"] - 2 for r in labels], device="cuda")
    features, rows = load_packed(features_path, "train", METHOD)
    base = context_head(ranker, METHOD, seed, features.shape[-1])
    vectors, prior = context_signals(base, features, rows)
    queries = query_vectors(q_path, len(labels))
    gold = rows["positive"]
    if gold.shape != last.shape or (last & ~gold).any():
        raise ValueError("Answer passage labels mismatch the packed training pool")
    del features, rows, base
    model = ChainScorer(vectors.shape[-1], queries.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.01)
    losses, steps = [], 0
    for epoch in range(EPOCHS):
        order = generator.permutation(len(labels))
        mini = []
        for block in batches(len(labels), BATCH):
            idx = order[block]
            loss = training_loss(model(vectors[idx], prior[idx], queries[idx]), gold[idx], last[idx], hops[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            mini.append(float(loss.detach()))
            steps += 1
        losses.append(float(np.mean(mini)))
        print(f"Chain scorer seed {seed}, epoch {epoch+1}/{EPOCHS}: {losses[-1]:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "width": vectors.shape[-1], "query_width": queries.shape[-1]},
               out / "model.pt.next")
    (out / "model.pt.next").replace(out / "model.pt")
    write_json(out / "fit.json", {"questions": len(labels), "seed": seed, "epochs": EPOCHS, "updates": steps,
                                 "batch": BATCH, "losses": losses, "seconds": perf_counter() - started,
                                 "with_answer_passage": int(last.any(-1).sum()),
                                 "trained_parameters": sum(p.numel() for p in model.parameters())})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "features", "retrieval", "query_vectors", "ranker", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--seed", type=int, required=True)
    a = cli.parse_args()
    fit(a.work, a.features, a.retrieval, a.query_vectors, a.ranker, a.output, a.seed)


if __name__ == "__main__":
    main()
