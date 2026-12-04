"""Train and evaluate the matched independent and joint evidence rankers."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import batches, write_npz
from .experiment import align, support_metrics
from .settings import BUDGET, CANDIDATES, CELLS


class EvidenceRanker(nn.Module):
    def __init__(self, joint, features, width=128):
        super().__init__()
        self.joint = joint
        self.input = nn.Linear(features, width)
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(2 * width, width))
        self.score = nn.Linear(width, 1)

    def contextualize(self, features):
        # Keep the MSTrained logit as one feature at a comparable scale.
        features = features.float()
        features = torch.cat((features[..., :-1], features[..., -1:] / 8.0), dim=-1)
        states = self.input(features)
        normalized = self.norm1(states)
        states = states + self.attention(normalized, normalized, normalized, need_weights=False)[0]
        states = states + self.ffn(self.norm2(states))
        return self.score(states).squeeze(-1)

    def score_docs(self, docs):
        return self.contextualize(docs.reshape(-1, 1, docs.shape[-1])).reshape(docs.shape[:-1])

    def forward(self, sets):
        shape = sets.shape[:-2]
        if self.joint:
            scores = self.contextualize(sets.reshape(-1, sets.shape[-2], sets.shape[-1]))
            return scores.mean(dim=-1).reshape(shape)
        return self.score_docs(sets).mean(dim=-1)


def frozen_slot(pool, sets, logits):
    order = sorted(range(len(pool)), key=lambda i: (-float(logits[i]), i))[:BUDGET]
    frozen_top = [pool[i] for i in order]
    sets = [group.copy() for group in sets]
    assert len(sets) == CANDIDATES
    if all(set(frozen_top) != set(group) for group in sets):
        sets[-1] = frozen_top
    return sets, frozen_top


def package(cache, out, shards):
    features, lengths, offsets = [], [], [0]
    last = 0
    for shard in range(shards):
        with np.load(cache / f"pairs.{shard:02d}.npz") as data:
            assert int(data["lo"]) == last
            last = int(data["hi"])
            features.append(data["features"])
            lengths.append(data["lengths"])
            offsets.extend((data["offsets"][1:] + offsets[-1]).tolist())
    features = np.concatenate(features)
    lengths = np.concatenate(lengths)
    plan = read_jsonl(out / "feature_plan.jsonl")
    assert len(plan) == len(offsets) - 1
    assert all(offsets[i + 1] - offsets[i] == len(entry["docs"]) for i, entry in enumerate(plan))
    lookups = {record["id"]: {doc: offsets[i] + j for j, doc in enumerate(record["docs"])}
               for i, record in enumerate(plan)}

    chosen = read_json(out / "frozen.json")["variant"]
    arrays = {"features": features, "lengths": lengths}
    for split in ("train", "tune", "dev"):
        records = read_jsonl(out / f"{split}.pairs.jsonl")
        if split == "train":
            for kind in ("positive", "regular", "missing"):
                arrays[f"train_{kind}"] = np.asarray(
                    [[lookups[r["id"]][doc] for doc in pair[kind]] for r in records for pair in r["pairs"]],
                    dtype=np.int32)
            arrays["train_hop"] = np.asarray([r["hop"] for r in records], dtype=np.int8)
            continue
        retrieval = read_jsonl(out / f"{split}.all.retrieval.jsonl")
        pool_indices, set_positions, diag, export = [], [], [], []
        for pair_record, row in align(records, retrieval):
            lookup = lookups[row["id"]]
            method = row["variants"][chosen]
            pool = method["pool"]
            indices = [lookup[d] for d in pool]
            local = {d: i for i, d in enumerate(pool)}
            sets, frozen_top = frozen_slot(pool, method["sets"], features[indices, -1])
            frozen_top_pos = next(i for i, group in enumerate(sets) if set(group) == set(frozen_top))
            pool_indices.append(indices)
            set_positions.append([[local[doc] for doc in group] for group in sets])
            [group] = pair_record["pairs"]
            diag.append([[lookup[doc] for doc in group[kind]] for kind in ("positive", "middle", "terminal")])
            export.append({"id": row["id"], "pool": pool, "sets": sets,
                           "frozen_independent": frozen_top, "frozen_independent_position": frozen_top_pos})
        arrays[f"{split}_pool"] = np.asarray(pool_indices, dtype=np.int32)
        arrays[f"{split}_positions"] = np.asarray(set_positions, dtype=np.int32)
        arrays[f"{split}_diagnostic"] = np.asarray(diag, dtype=np.int32)
        write_jsonl(out / f"{split}.candidates.jsonl", export)
    write_npz(cache / "features.npz", **arrays)
    profiles = [read_json(cache / f"pairs.{shard:02d}.json") for shard in range(shards)]
    write_json(out / "feature_profile.json", profiles)
    print(f"Frozen candidate lists and {len(features)} pair encodings packaged", flush=True)


def create_tensors(arrays, keys):
    return {key: torch.from_numpy(arrays[key]).to("cuda", dtype=torch.long) for key in keys}


@torch.inference_mode()
def predict(model, features, pools, positions, diagnostics=None):
    model.eval()
    torch.cuda.synchronize()
    start = perf_counter()
    picks, unconstrained, margins = [], [], []
    for block in batches(len(pools), 64):
        pool, candidate = pools[block], positions[block]
        local = torch.arange(len(pool), device=pool.device)[:, None, None]
        if model.joint:
            choices = pool[local, candidate]
            scores = model(features[choices])
        else:
            doc_scores = model.score_docs(features[pool])
            scores = doc_scores[local, candidate].mean(-1)
            unconstrained.extend(torch.argsort(doc_scores, dim=-1, descending=True, stable=True)[:, :BUDGET].cpu().tolist())
        picks.extend(scores.argmax(dim=-1).cpu().tolist())
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    order_error = 0.0

    if diagnostics is not None:
        for block in batches(len(diagnostics), 256):
            vectors = features[diagnostics[block]]
            scores = model(vectors)
            margins.extend((scores[:, :1] - scores[:, 1:]).cpu().tolist())
        sample = features[diagnostics[:min(100, len(diagnostics))]]
        order_error = float((model(sample) - model(sample.flip(-2))).abs().max())
    return picks, unconstrained, margins, seconds, order_error


def tune_score(picks, candidate_rows, labels):
    scores = [support_metrics(set(label["gold"]), row["sets"][choice])
              for choice, (row, label) in zip(picks, align(candidate_rows, labels), strict=True)]
    return np.mean(scores, axis=0).tolist()


def train(work, cache, out, cell, seed, cohort, epochs, batch_size, smoke=False):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    start = perf_counter()
    folder = out / ("smoke" if smoke else "runs") / f"{cohort}-{cell}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = cache / "features.npz"
    with np.load(path) as arrays:
        features = torch.from_numpy(arrays["features"]).to("cuda")
        train_hops = arrays["train_hop"]
        tensor_names = ("train_positive", "train_regular", "train_missing",
                        "tune_pool", "tune_positions", "dev_pool", "dev_positions", "dev_diagnostic")
        data = create_tensors(arrays, tensor_names)
    joint, negative_kind = CELLS[cell]
    model = EvidenceRanker(joint, features.shape[-1]).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
    tune_labels = read_jsonl(work / "tune.labels.jsonl")
    tune_candidates = read_jsonl(out / "tune.candidates.jsonl")
    tune_indices = np.arange(len(tune_labels))
    train_indices = np.arange(len(train_hops))
    if cohort != "full":
        tune_indices = np.asarray([i for i, row in enumerate(tune_labels) if row["hop"] <= 3])
        short = np.flatnonzero(train_hops <= 3)
        train_indices = short if cohort == "short" else np.sort(np_rng.choice(train_indices, len(short), replace=False))

    if smoke:
        train_indices = train_indices[:96]
        tune_indices = tune_indices[:64]
    tune_labels = [tune_labels[i] for i in tune_indices]
    tune_candidates = [tune_candidates[i] for i in tune_indices]
    train_pairs = (train_indices[:, None] * 4 + np.arange(4)).ravel()
    positive, negative = data["train_positive"], data["train_regular"]
    if negative_kind == "mixed":
        negative = negative.clone()
        negative[1::2] = data["train_missing"][1::2]
    tune_pools = data["tune_pool"][tune_indices]
    tune_positions = data["tune_positions"][tune_indices]

    best_key = (-1, -1)
    best_epoch = None
    epoch_log = []
    updates = 0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = perf_counter()
        loss_sum = 0
        for block in batches(len(train_pairs), batch_size):
            if block.start == 0:
                order = np_rng.permutation(train_pairs)
            selection = order[block]
            pos = model(features[positive[selection]])
            neg = model(features[negative[selection]])
            loss = F.softplus(neg - pos).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach()) * len(selection)
            updates += 1
        picks, _, _, _, _ = predict(model, features, tune_pools, tune_positions)
        complete, recall, f1 = tune_score(picks, tune_candidates, tune_labels)
        record = {"epoch": epoch, "loss": loss_sum / len(train_pairs), "tune_complete": complete,
                  "tune_recall": recall, "tune_f1": f1, "seconds": perf_counter() - epoch_start,
                  "updates": updates}
        epoch_log.append(record)
        print(json.dumps(record), flush=True)
        key = complete, recall
        if key > best_key:
            best_key, best_epoch = key, epoch
            checkpoint = {"model": model.state_dict(), "cell": cell, "seed": seed,
                          "cohort": cohort, "features": features.shape[-1], "chosen_epoch": epoch}
            temporary = folder / "model.pt.part"
            torch.save(checkpoint, temporary)
            temporary.replace(folder / "model.pt")

    peak_train = torch.cuda.max_memory_allocated() / 1048576
    chosen = torch.load(folder / "model.pt", weights_only=True, map_location="cuda")
    model.load_state_dict(chosen["model"])
    torch.cuda.reset_peak_memory_stats()
    dev_pools, dev_positions, diagnostics = (data[f"dev_{key}"] for key in ("pool", "positions", "diagnostic"))
    dev_candidates = read_jsonl(out / "dev.candidates.jsonl")
    if smoke:
        dev_pools, dev_positions, diagnostics = (item[:48] for item in (dev_pools, dev_positions, diagnostics))
        dev_candidates = dev_candidates[:48]
    picks, unconstrained, margins, seconds, order_error = predict(model, features, dev_pools, dev_positions, diagnostics)
    results = []
    for i, row in enumerate(dev_candidates):
        result = {"id": row["id"], "candidate_index": picks[i], "set": row["sets"][picks[i]],
                  "middle_margin": margins[i][0], "terminal_margin": margins[i][1]}
        if unconstrained:
            result["unconstrained"] = [row["pool"][j] for j in unconstrained[i]]
        results.append(result)
    write_jsonl(folder / "predictions.jsonl", results)
    profile = {
        "cell": cell, "seed": seed, "cohort": cohort, "fit_questions": len(train_indices),
        "fit_by_hop": {str(i): int((train_hops[train_indices] == i).sum()) for i in (2, 3, 4)},
        "pairs_per_epoch": len(train_pairs), "batch_size": batch_size, "epochs": epochs,
        "total_updates": updates, "best_epoch": best_epoch, "tune_questions": len(tune_labels),
        "epoch_profile": epoch_log, "param_count": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name(0), "peak_train_mib": peak_train,
        "peak_inference_mib": torch.cuda.max_memory_allocated() / 1048576,
        "dev_scoring_seconds": seconds, "dev_scoring_ms_per_query": 1000 * seconds / len(results),
        "document_order_reverse_max_abs": order_error, "wall_seconds": perf_counter() - start,
    }
    write_json(folder / "profile.json", profile)
    print(json.dumps({k: v for k, v in profile.items() if k != "epoch_profile"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("package", "train"))
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--cell", choices=tuple(CELLS), default="D")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cohort", choices=("full", "short", "matched"), default="full")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "package":
        package(args.cache, args.out, args.shards)
    else:
        train(args.work, args.cache, args.out, args.cell, args.seed, args.cohort,
              args.epochs, args.batch, args.smoke)


if __name__ == "__main__":
    main()
