"""Train on real candidate lists and compare matched reranker variants."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aggregate import paired_interval
from .data import read_jsonl, write_json, write_jsonl, read_json
from .encode import batches
from .experiment import align, candidate_status, candidate_table, slices, summarize, support_metrics
from .literature_lists import methods
from .rank import EvidenceRanker
from .settings import BUDGET, SEEDS


RANKERS = ("paired", "listwise", "context")
BATCH = 64
EPOCHS = 6


class ContextRanker(nn.Module):
    def __init__(self, dims, width=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(dims + 4, width), nn.LayerNorm(width), nn.GELU())
        self.pool_norm = nn.LayerNorm(width)
        self.pool_context = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.doc_score = nn.Linear(width, 1)
        self.set_norm = nn.LayerNorm(width)
        self.set_context = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.set_score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1))

    def encode_pool(self, docs, extra):
        docs = docs.float()
        stem = self.stem(torch.cat((docs[..., :-1], docs[..., -1:] / 8.0, extra.float()), dim=-1))
        norm = self.pool_norm(stem)
        repr_pool = stem + self.pool_context(norm, norm, norm, need_weights=False)[0]
        supports = self.doc_score(repr_pool).squeeze(-1)
        return repr_pool, supports

    def score_sets(self, repr_pool, supports, choices):
        rows = torch.arange(len(repr_pool), device=repr_pool.device)[:, None, None]
        selected = repr_pool[rows, choices]
        shape = selected.shape[:2]
        sets = selected.flatten(0, 1)
        norm = self.set_norm(sets)
        relation = sets + self.set_context(norm, norm, norm, need_weights=False)[0]
        score = self.set_score(relation).squeeze(-1).mean(-1).reshape(shape)
        return score + supports[rows, choices].mean(-1), supports

    def forward(self, docs, choices, extra):
        repr_pool, supports = self.encode_pool(docs, extra)
        return self.score_sets(repr_pool, supports, choices)


def construct(arch, dims):
    if arch == "context":
        return ContextRanker(dims).to("cuda")
    return EvidenceRanker(True, dims).to("cuda")


def forward(model, arch, features, packed, section):
    pool = features[packed["pool"][section]]
    choices = packed["choices"][section]
    if arch == "context":
        return model(pool, choices, packed["extra"][section])
    rows = torch.arange(len(pool), device=pool.device)[:, None, None]
    return model(pool[rows, choices]), None


def load_inputs(arrays, split, method):
    prefix = f"{split}.{method}."
    result = {}
    for key in ("pool", "choices", "extra", "hits", "size", "positive"):
        name = prefix + key
        if name in arrays.files:
            data = torch.from_numpy(arrays[name]).to("cuda")
            result[key] = data.long() if key in ("pool", "choices") else data
    return result


def loss_function(scores, supports, data, section):
    hits = data["hits"][section].float()
    size = data["size"][section].float()[:, None]
    preferred = 5.0 * hits / size + 2.5 * (hits == size).float()
    target = preferred.softmax(-1)
    informative = (hits.max(-1).values != hits.min(-1).values).float()
    row_loss = -(target * scores.log_softmax(-1)).sum(-1)
    loss = (row_loss * informative).sum() / informative.sum().clamp_min(1.0)
    if supports is not None:
        positive = data["positive"][section].float()
        doc_loss = -(positive * supports.log_softmax(-1)).sum(-1) / positive.sum(-1).clamp_min(1.0)
        loss = loss + 0.25 * doc_loss.mean()
    return loss


@torch.inference_mode()
def predict(model, arch, features, packed):
    torch.cuda.synchronize()
    start = perf_counter()
    model.eval()
    result = []
    for block in batches(len(packed["pool"]), BATCH):
        scores, _ = forward(model, arch, features, packed, block)
        result.extend(scores.argmax(-1).cpu().tolist())
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000 / len(result)


def calibration_score(prediction, packed):
    choices = torch.tensor(prediction, device="cuda")
    found = packed["hits"].take_along_dim(choices[:, None], dim=1).squeeze(-1)
    correct = float((found == packed["size"]).float().mean())
    recall = float((found.float() / packed["size"]).mean())
    return correct, recall


def train(cache, out, method, arch, seed, *, list_override=None, objective=loss_function):
    start = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    with np.load(cache / "listwise_features.npz") as arrays:
        features = torch.from_numpy(arrays["features"]).to("cuda")
        train_data = load_inputs(arrays, "train", method)
        tune_data = load_inputs(arrays, "tune", method)
    if list_override is not None:
        with np.load(list_override) as arrays:
            for split, data in (("train", train_data), ("tune", tune_data)):
                for name in ("choices", "hits"):
                    values = torch.from_numpy(arrays[f"{split}.{name}"]).to("cuda", dtype=data[name].dtype)
                    if values.shape != data[name].shape:
                        raise ValueError(f"Replacement {split}.{name} has the wrong shape")
                    data[name] = values
    model = construct(arch, features.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
    folder = out / "runs" / f"{method}-{arch}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    best, best_epoch = (-1.0, -1.0), -1
    log, updates = [], 0
    for epoch in range(EPOCHS):
        model.train()
        stochastic = rng.permutation(len(train_data["pool"]))
        losses = []
        for block in batches(len(stochastic), BATCH):
            rows = stochastic[block]
            scores, supports = forward(model, arch, features, train_data, rows)
            loss = objective(scores, supports, train_data, rows)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach()))
            updates += 1
        selection, _ = predict(model, arch, features, tune_data)
        mark = calibration_score(selection, tune_data)
        summary = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "calibration_complete": mark[0],
                   "calibration_recall": mark[1], "updates": updates}
        log.append(summary)
        print(json.dumps(summary), flush=True)
        if mark > best:
            best, best_epoch = mark, epoch + 1
            pending = folder / "model.pt.part"
            torch.save({"model": model.state_dict(), "method": method, "arch": arch, "seed": seed,
                        "epoch": best_epoch}, pending)
            pending.replace(folder / "model.pt")
    profile = {"method": method, "arch": arch, "seed": seed, "best_epoch": best_epoch,
               "queries": len(train_data["pool"]), "batch": BATCH, "epochs": EPOCHS, "steps": updates,
               "objective": objective.__name__, "replacement_lists": list_override is not None,
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
               "epoch_results": log, "seconds": perf_counter() - start}
    write_json(folder / "profile.json", profile)
    print(json.dumps(profile, indent=2), flush=True)


def path(out, previous, method, arch, seed):
    if arch == "paired":
        return previous / "runs" / f"full-D-{seed}" / "model.pt"
    return out / "runs" / f"{method}-{arch}-{seed}" / "model.pt"


def evaluate(work, cache, out, previous, split, verify_baseline=True):
    torch.set_num_threads(1)
    if split == "dev" and not (out / "system_lock.json").is_file():
        raise FileNotFoundError("Freeze the best system on calibration before evaluating the assessment")
    with np.load(cache / "listwise_features.npz") as arrays:
        features = torch.from_numpy(arrays["features"]).to("cuda")
        packed = {method: load_inputs(arrays, split, method) for method in methods(out)}
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    sets = read_jsonl(out / f"{split}.lit.candidates.jsonl")
    paired = align(sets, labels)
    coverages = {}
    raw, systems = {}, {}
    for method in methods(out):
        ceiling = np.asarray([candidate_status(set(label["gold"]), row["methods"][method]["pool"],
                                               row["methods"][method]["sets"]) for row, label in paired])
        coverages[method] = summarize(ceiling, labels, ("pool_complete", "set_complete"))
        scores = []
        for row, label in paired:
            scores.append(support_metrics(set(label["gold"]), row["methods"][method]["frozen"]))
        frozen_id = f"{method}:frozen"
        raw[frozen_id] = np.asarray(scores)
        systems[frozen_id] = summarize(raw[frozen_id], labels, ("complete", "recall", "f1"))

        for arch in RANKERS:
            profile, outcomes = [], []
            key = f"{method}:{arch}"
            for seed in SEEDS:
                checkpoint = torch.load(path(out, previous, method, arch, seed), map_location="cuda", weights_only=True)
                model = construct(arch, features.shape[-1])
                model.load_state_dict(checkpoint["model"])
                chosen, elapsed = predict(model, arch, features, packed[method])
                matches = [{"id": row["id"], "set": row["methods"][method]["sets"][j]}
                           for j, (row, _) in zip(chosen, paired, strict=True)]
                if verify_baseline and split == "dev" and method == "legacy" and arch == "paired":
                    original = read_jsonl(previous / "runs" / f"full-D-{seed}" / "predictions.jsonl")
                    assert all(a["set"] == b["set"] for a, b in align(matches, original))
                write_jsonl(out / f"{split}_predictions" / f"{method}-{arch}-{seed}.jsonl", matches)
                scores = np.asarray([support_metrics(set(label["gold"]), row["set"])
                                     for row, label in align(matches, labels)])
                assert np.all(scores[:, 0] <= ceiling[:, 1])
                outcomes.append(scores)
                profile.append({"seed": seed, "scoring_ms_per_query": elapsed, "complete": float(scores[:, 0].mean())})
            outcome = np.asarray(outcomes).mean(0)
            raw[key] = outcome
            systems[key] = summarize(outcome, labels, ("complete", "recall", "f1"))
            for name, mask in slices(labels).items():
                eligible = mask & (ceiling[:, 1] == 1)
                if mask.any():
                    systems[key][name]["conditional"] = float(outcome[eligible, 0].mean()) if eligible.any() else None
            systems[key]["seeds"] = profile
            print(key, systems[key]["all"], flush=True)

    if split == "tune":
        ranked = [method for method in systems if not method.endswith(":frozen")]
        winner = max(ranked, key=lambda key: (systems[key]["all"]["complete"], systems[key]["all"]["recall"]))
        lock = {"chosen": winner, "criterion": "calibration mean Complete@5, then Recall@5",
                "cohort": "source-disjoint revision calibration"}
        write_json(out / "system_lock.json", lock)
        print(f"System selected: {winner}", flush=True)
    else:
        lock = read_json(out / "system_lock.json")

    baseline = raw["legacy:paired"]
    contrasts = {}
    for key, values in raw.items():
        contrasts[key] = {h: paired_interval(values - baseline, labels, mask)
                          for h, mask in slices(labels).items() if mask.any()}
    stage = candidate_table(read_jsonl(out / f"{split}.lit.retrieval.jsonl"), labels)
    payload = {"locked": lock, "systems": systems, "candidate_coverage": coverages,
               "retrieval_ablation_before_slot": stage, "paired_vs_legacy": contrasts}
    write_json(out / f"{split}_results.json", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "evaluate"))
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--method", default="legacy")
    p.add_argument("--arch", choices=("listwise", "context"), default="listwise")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--split", choices=("tune", "dev"), default="tune")
    p.add_argument("--verify-baseline", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    if a.stage == "train":
        train(a.cache, a.out, a.method, a.arch, a.seed)
    else:
        evaluate(a.work, a.cache, a.out, a.previous, a.split, verify_baseline=a.verify_baseline)
