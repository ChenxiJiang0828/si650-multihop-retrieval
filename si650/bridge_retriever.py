"""Learn dense retrieval after a retrieved paragraph using only fitting supports."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import read_json, read_jsonl, write_json
from .encode import batches, write_npz
from .experiment import align
from .literature_embed import doc_vectors
from .retrieval import fuse, unique


SEED = 112406
ROOTS = 5
NEGATIVES = 28
BRANCH_DEPTH = 24
EPOCHS = 5
BATCH = 256
TEMPERATURE = 0.06


class BridgeEncoder(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(3 * dims, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.12), nn.Linear(256, dims),
        )

    def forward(self, query, anchor):
        mix = torch.cat((query, anchor, query * anchor * query.shape[-1] ** 0.5), dim=-1)
        delta = F.normalize(self.projection(mix), dim=-1)
        return F.normalize(query + 0.40 * delta, dim=-1)


def fit_pairs(work, previous_artifacts, qwen_ranks):
    labels = read_jsonl(work / "train.labels.jsonl")
    retrieval = read_jsonl(previous_artifacts / "train.all.retrieval.jsonl")
    selected = read_json(previous_artifacts / "frozen.json")["variant"]
    queries, anchors, docs, targets, masks = [], [], [], [], []
    for i, (row, label) in enumerate(align(retrieval, labels)):
        gold = label["gold"]
        ranked = unique(d for pair in zip(qwen_ranks[i], row["variants"][selected]["pool"])
                        for d in pair if d not in gold)
        assert len(ranked) >= NEGATIVES
        available = gold + ranked[:NEGATIVES]
        padded = available + [-1] * (4 + NEGATIVES - len(available))
        for known in [-1, *gold]:
            queries.append(i)
            anchors.append(known)
            docs.append(padded)
            targets.append([d in gold and d != known for d in padded])
            masks.append([d >= 0 and d != known for d in padded])
    return [np.asarray(part) for part in (queries, anchors, docs, targets, masks)]


def fit(work, cache, out, previous_artifacts, bank):
    start = perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    with np.load(cache / "train.qwen.npz") as data:
        query = torch.from_numpy(data["vectors"]).to("cuda", dtype=torch.float32)
        qwen_ranks = data["ranks"].tolist()
    qid, anchor, candidates, positive, valid = [torch.from_numpy(arr).to("cuda")
                                               for arr in fit_pairs(work, previous_artifacts, qwen_ranks)]
    model = BridgeEncoder(bank.shape[-1]).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.01)
    steps = 0
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        batch_losses = []
        order = rng.permutation(len(qid))
        for pack in batches(len(order), BATCH):
            subset = order[pack]
            q = query[qid[subset]]
            aid = anchor[subset]
            history = bank[aid.clamp_min(0)].float() * (aid >= 0).unsqueeze(-1)
            prediction = model(q, history)
            possible = bank[candidates[subset].clamp_min(0)].float()
            scores = torch.einsum("bnd,bd->bn", possible, prediction) / TEMPERATURE
            relevant = positive[subset]
            precision = scores.masked_fill(~relevant, 0).sum(-1) / relevant.sum(-1)
            normalization = torch.logsumexp(scores.masked_fill(~valid[subset], -torch.inf), dim=-1)
            loss = (normalization - precision).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
            batch_losses.append(float(loss.detach()))
            steps += 1
        losses.append(float(np.mean(batch_losses)))
        print(f"Dense bridge epoch {epoch+1}/{EPOCHS} loss={losses[-1]:.4f}", flush=True)
    checkpoint = out / "bridge_adapter.pt"
    pending = checkpoint.with_suffix(".part")
    torch.save({"model": model.state_dict(), "dimension": bank.shape[-1], "seed": SEED}, pending)
    pending.replace(checkpoint)
    receipt = {"fit_questions": len(query), "fit_states": len(qid), "steps": steps, "epochs": EPOCHS, "seed": SEED,
               "batch": BATCH, "negatives": NEGATIVES, "losses": losses, "seconds": perf_counter() - start}
    write_json(out / "bridge_fit.json", receipt)
    return model.eval()


def anchors_for_query(raw, dense, titles):
    ranking = fuse(((raw, 1), (dense[:60], 1)), 60)
    anchors = []
    present = set()
    for doc in ranking:
        if titles[doc] not in present:
            anchors.append(doc)
            present.add(titles[doc])
        if len(anchors) == ROOTS:
            break
    if len(anchors) < ROOTS:
        anchors = unique(anchors + ranking)[:ROOTS]
    return [-1, *anchors]


@torch.inference_mode()
def batch_search(model, work, cache, previous_artifacts, bank, split):
    start = perf_counter()
    with np.load(cache / f"{split}.qwen.npz") as data:
        vector = data["vectors"]
        rankings = data["ranks"].tolist()
    rows = read_jsonl(previous_artifacts / f"{split}.all.retrieval.jsonl")
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    titles = [row["title"].casefold() for row in read_jsonl(work / "corpus.jsonl")]
    anchors = np.asarray([anchors_for_query(r["bm25"], q, titles)
                          for (r, _), q in zip(align(rows, questions), rankings, strict=True)], dtype=np.int32)
    routes = []
    for section in batches(len(rows), 24):
        root = torch.from_numpy(anchors[section]).to("cuda", dtype=torch.long)
        q = torch.from_numpy(vector[section]).to("cuda", dtype=torch.float32)
        queries = q[:, None, :].expand(-1, ROOTS + 1, -1)
        old = bank[root.clamp_min(0)].float() * (root >= 0).unsqueeze(-1)
        transformed = model(queries, old).half()
        cosine = transformed.flatten(0, 1) @ bank.T
        exclude = root.flatten()
        present = exclude >= 0
        cosine[torch.arange(len(cosine), device="cuda")[present], exclude[present]] = -torch.inf
        best = cosine.topk(BRANCH_DEPTH, dim=-1).indices.reshape(len(root), ROOTS + 1, -1)
        routes.append(best.cpu().numpy().astype(np.int32))
    seconds = perf_counter() - start
    write_npz(cache / f"{split}.bridge.npz", anchors=anchors, ranks=np.concatenate(routes),
              ms_per_query=1000 * seconds / len(rows))
    print(f"{split}: encoded {len(rows)*(ROOTS+1):,} dense search states in {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("previous_artifacts", type=Path)
    parser.add_argument("--splits", nargs="+", default=["tune", "train", "dev"])
    parser.add_argument("--reload", action="store_true")
    a = parser.parse_args()
    bank = torch.from_numpy(doc_vectors(a.cache)).to("cuda")
    if a.reload:
        state = torch.load(a.out / "bridge_adapter.pt", weights_only=True, map_location="cuda")
        fitted = BridgeEncoder(state["dimension"]).to("cuda")
        fitted.load_state_dict(state["model"])
        fitted.eval()
    else:
        fitted = fit(a.work, a.cache, a.out, a.previous_artifacts, bank)
    for name in a.splits:
        batch_search(fitted, a.work, a.cache, a.previous_artifacts, bank, name)
