"""Fit distinct dense query directions for different annotated supports."""

import argparse
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import read_jsonl, write_json
from .encode import batches, write_npz
from .experiment import align
from .literature_embed import doc_vectors
from .retrieval import unique


SEED = 112408
ROUTES = 4
DEPTH = 28
NEGATIVES = 48
EPOCHS = 8
BATCH = 128


class QueryDirections(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.directions = nn.Sequential(
            nn.Linear(dims, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(384, ROUTES * dims),
        )

    def forward(self, query):
        delta = self.directions(query).reshape(len(query), ROUTES, query.shape[-1])
        return F.normalize(query[:, None, :] + 0.66 * F.normalize(delta, dim=-1), dim=-1)


def training_rows(work, prior_cache, previous):
    with np.load(prior_cache / "train.qwen.npz") as saved:
        query, dense = saved["vectors"].astype(np.float32), saved["ranks"].tolist()
    records = read_jsonl(previous / "train.lit.retrieval.jsonl")
    labels = read_jsonl(work / "train.labels.jsonl")
    candidates = []
    for (row, gold), ranking in zip(align(records, labels), dense, strict=True):
        support = gold["gold"]
        offered = row["variants"]["both"]["pool"]
        negatives = unique(d for pair in zip(offered, ranking) for d in pair if d not in support)[:NEGATIVES]
        assert len(negatives) == NEGATIVES
        candidates.append([*support, *([-1] * (ROUTES - len(support))), *negatives])
    return torch.from_numpy(query).to("cuda"), torch.tensor(candidates, device="cuda")


def assignment_loss(model, query, bank, candidates, mapping):
    encoded = bank[candidates.clamp_min(0)].float()
    scores = model(query) @ encoded.transpose(1, 2) / 0.06
    valid = candidates >= 0
    logs = scores.masked_fill(~valid[:, None, :], -torch.inf).log_softmax(-1)
    support = valid[:, :ROUTES]
    logs = logs[:, :, :ROUTES].transpose(1, 2).masked_fill(~support[:, :, None], 0)
    assigned = logs.gather(2, mapping.expand(len(query), -1, -1))
    winners = assigned.sum(1).max(-1).values
    return -(winners / support.sum(-1)).mean()


def fit(work, prior_cache, previous, out):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    bank = torch.from_numpy(doc_vectors(prior_cache)).to("cuda")
    query, candidates = training_rows(work, prior_cache, previous)
    dims = bank.shape[-1]
    model = QueryDirections(dims).to("cuda")
    mapping = torch.tensor(list(permutations(range(ROUTES))), device="cuda").T[None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.01)
    losses, steps = [], 0
    started = perf_counter()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(query))
        values = []
        model.train()
        for block in batches(len(order), BATCH):
            rows = order[block]
            loss = assignment_loss(model, query[rows], bank, candidates[rows], mapping)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            values.append(float(loss.detach()))
            steps += 1
        losses.append(float(np.mean(values)))
        print(f"Parallel query directions epoch {epoch+1}/{EPOCHS}: {losses[-1]:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "query_directions.part"
    torch.save({"model": model.state_dict(), "dimension": dims}, pending)
    pending.replace(out / "query_directions.pt")
    write_json(out / "query_directions_fit.json", {
        "fit_questions": len(query), "routes": ROUTES, "negatives": NEGATIVES, "epochs": EPOCHS,
        "seed": SEED, "steps": steps, "batch": BATCH, "losses": losses, "seconds": perf_counter()-started,
    })


@torch.inference_mode()
def search(prior_cache, out, cache, split):
    state = torch.load(out / "query_directions.pt", map_location="cuda", weights_only=True)
    model = QueryDirections(state["dimension"]).to("cuda").eval()
    model.load_state_dict(state["model"])
    bank = torch.from_numpy(doc_vectors(prior_cache)).to("cuda")
    with np.load(prior_cache / f"{split}.qwen.npz") as arrays:
        query = torch.from_numpy(arrays["vectors"].astype(np.float32)).to("cuda")
    ranks = []
    for section in batches(len(query), 24):
        values = model(query[section]).half()
        scores = values.flatten(0, 1) @ bank.T
        best = scores.topk(DEPTH, dim=-1).indices.reshape(len(values), ROUTES, DEPTH)
        ranks.append(best.cpu().numpy().astype(np.int32))
    file = cache / f"{split}.history.npz"
    if file.exists():
        with np.load(file) as prior:
            results = {name: prior[name] for name in prior.files}
    else:
        results = {"pairs": np.empty((len(query), 0, 2), dtype=np.int32)}
    results["latent"] = np.concatenate(ranks)
    write_npz(file, **results)
    print(f"{split}: retrieved {len(query)} questions with {ROUTES} query directions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "search"))
    for arg in ("work", "prior_cache", "previous", "out", "cache"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--split", default="tune")
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.work, args.prior_cache, args.previous, args.out)
    else:
        search(args.prior_cache, args.out, args.cache, args.split)
