"""Evaluate stronger question-passage scores with the same evidence budget."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import document_text, read_json, read_jsonl, write_json
from .encode import batches, bounds, write_npz
from .experiment import align
from .iterative_rerank import select
from .iterative_sets import build_list, context_head, load_packed, summarize_predictions
from .settings import POOL, SEEDS


MODES = ("reference", "qwen_only", "blend", "qwen_guided")
GATED = "gated_blend"
ANCHORED = "anchored_blend"
RELATION = "relation_blend"
ANCHOR_WEIGHT = 0.20
RELATION_WEIGHT = 0.25
METHOD = "both"
MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
MAX_TOKENS = 256
INSTRUCTION = "Find passages that supply any fact needed to answer this multi-hop question."
SYSTEM = (
    "<|im_start|>system\nJudge whether the passage supplies evidence for the question "
    "under the provided instructions. Reply with yes or no.<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def fetch(receipt):
    from huggingface_hub import snapshot_download

    cfg = read_json(receipt) if receipt.exists() else {"model": MODEL, "revision": REVISION}
    snapshot = snapshot_download(
        cfg["model"], revision=cfg["revision"],
        allow_patterns=["config.json", "model*.safetensors", "model.safetensors.index.json",
                        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                        "generation_config.json", "added_tokens.json", "vocab.json", "merges.txt",
                        "chat_template.jinja"],
        max_workers=3,
    )
    if not list(Path(snapshot).glob("*.safetensors")):
        raise FileNotFoundError(f"No model weights in {snapshot}")
    write_json(receipt, cfg)


class QwenScores:
    def __init__(self, receipt):
        self.configuration = read_json(receipt)
        options = {"revision": self.configuration["revision"], "local_files_only": True}
        name = self.configuration["model"]
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left", **options)
        network = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, attn_implementation="sdpa", **options
        ).to("cuda").eval()
        self.model = network.model
        no, yes = [self.tokenizer.encode(token, add_special_tokens=False) for token in ("no", "yes")]
        if len(no) != 1 or len(yes) != 1:
            raise ValueError("The checkpoint must represent yes and no as single tokens")
        vocab = network.get_output_embeddings().weight
        self.logit_difference = (vocab[yes[0]].float() - vocab[no[0]].float()).detach()
        self.prefix = self.tokenizer.encode(SYSTEM, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

    @torch.inference_mode()
    def score(self, passages, batch_size):
        limit = MAX_TOKENS - len(self.prefix) - len(self.suffix)
        tokens = []
        for block in batches(len(passages), 512):
            content = self.tokenizer(passages[block], add_special_tokens=False, truncation=True,
                                     max_length=limit)["input_ids"]
            tokens.extend([self.prefix + ids + self.suffix for ids in content])
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        scores = np.empty(len(tokens), dtype=np.float32)
        for block in batches(len(order), batch_size):
            rows = order[block]
            padded = self.tokenizer.pad({"input_ids": [tokens[i] for i in rows]}, padding=True,
                                        pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            hidden = self.model(**padded, use_cache=False).last_hidden_state[:, -1].float()
            scores[rows] = (hidden @ self.logit_difference).cpu().numpy()
            if block.start and block.start % (batch_size * 100) == 0:
                print(f"Qwen pair scores: {block.start}/{len(order)}", flush=True)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite Qwen pair scores")
        return scores


def cached_scores(work, source, scores, split, receipt):
    if read_json(scores / "model.json") != read_json(receipt):
        raise ValueError("Qwen scoring checkpoints differ")
    profiles = list((scores / split).glob("score_profile.*.json"))
    settings = [read_json(path) for path in profiles]
    if not settings or any(s["instruction"] != INSTRUCTION or s["token_cap"] != MAX_TOKENS for s in settings):
        raise ValueError("The cached Qwen prompts differ")
    prior = read_jsonl(source / f"{split}.lit.candidates.jsonl")
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    values = load_scores(scores / split, prior)
    return {q["id"]: (q["question"], dict(zip(row["methods"][METHOD]["pool"], score, strict=True)))
            for (q, row), score in zip(align(queries, prior), values, strict=True)}


def encode(work, source, output, split, shard, shards, batch_size, reuse=None):
    docs = [document_text(row) for row in read_jsonl(work / "corpus.jsonl")]
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    previous = read_jsonl(source / f"{split}.lit.candidates.jsonl")
    lo, hi = bounds(len(queries), shard, shards)
    aligned = align(queries, previous)[lo:hi]
    start = perf_counter()
    config = output / "model.json"
    cache = cached_scores(*reuse, split, config) if reuse else {}
    scores = np.empty((hi-lo, POOL), dtype=np.float32)
    inputs, locations = [], []
    for i, (query, row) in enumerate(aligned):
        text, known = cache.get(query["id"], (query["question"], {}))
        if text != query["question"]:
            raise ValueError(f"Cached text differs for {query['id']}")
        for j, doc in enumerate(row["methods"][METHOD]["pool"]):
            if doc in known:
                scores[i, j] = known[doc]
            else:
                inputs.append(f"<Instruct>: {INSTRUCTION}\n<Query>: {text}\n<Document>: {docs[doc]}")
                locations.append((i, j))
    peak = 0.0
    if inputs:
        scorer = QwenScores(config)
        torch.cuda.reset_peak_memory_stats()
        row_ids, col_ids = zip(*locations, strict=True)
        scores[row_ids, col_ids] = scorer.score(inputs, batch_size)
        peak = torch.cuda.max_memory_allocated() / 1048576
    directory = output / split
    write_npz(directory / f"qwen_scores.{shard:02d}.npz", scores=scores,
              ids=np.asarray([a["id"] for a, _ in aligned]), lo=lo, hi=hi)
    profile = {
        "pairs": scores.size, "new_pairs": len(inputs), "reused_pairs": scores.size-len(inputs),
        "questions": hi-lo, "shard": shard, "seconds": perf_counter()-start,
        "token_cap": MAX_TOKENS, "instruction": INSTRUCTION, "revision": read_json(config)["revision"],
        "max_cuda_mib": peak,
    }
    write_json(directory / f"score_profile.{shard:02d}.json", profile)
    print(profile, flush=True)


def load_scores(folder, records):
    values, current = [], 0
    for file in sorted(folder.glob("qwen_scores.*.npz")):
        with np.load(file) as row:
            stop = int(row["hi"])
            assert int(row["lo"]) == current and row["ids"].tolist() == [r["id"] for r in records[current:stop]]
            values.append(row["scores"])
            current = stop
    if current != len(records):
        raise ValueError(f"Expected scores for {len(records)} questions and found {current}")
    return np.concatenate(values)


def standardize(scores):
    return (scores - scores.mean(-1, keepdim=True)) / scores.std(-1, keepdim=True).clamp_min(0.1)


@torch.inference_mode()
def confidence_gate(features, rows, previous, split, lock):
    head = context_head(previous, METHOD, SEEDS[0], features.shape[-1])
    margins = []
    for block in batches(len(rows["pool"]), 64):
        vectors, supports = head.encode_pool(features[rows["pool"][block]], rows["extra"][block])
        scores, _ = head.score_sets(vectors, supports, rows["choices"][block])
        best = standardize(scores).topk(2, dim=-1).values
        margins.append((best[:, 0] - best[:, 1]).cpu().numpy())
    margins = np.concatenate(margins)
    if split == "tune" and not lock.is_file():
        write_json(lock, {"threshold": float(np.median(margins)), "seed": SEEDS[0],
                          "rule": "score the lower-confidence half of calibration queries",
                          "confidence": "difference between the top two standardized context set scores"})
    threshold = read_json(lock)["threshold"]
    return torch.from_numpy(margins <= threshold).to("cuda")


def anchor_signals(records, route_path):
    priorities, anchors = [], []
    for record, route in align(records, read_jsonl(route_path)):
        pool = record["methods"][METHOD]["pool"]
        rank = {doc: 1 / (i + 1) ** 0.5 for i, doc in enumerate(route["targets"])}
        priorities.append([rank.get(doc, 0.0) for doc in pool])
        anchors.append([doc == route.get("anchor") for doc in pool])
    return torch.tensor(priorities, device="cuda"), torch.tensor(anchors, device="cuda")


def relation_signals(records, scores):
    rows = [r for p in sorted(scores.glob("targets.*.jsonl")) for r in read_jsonl(p)]
    logits = [[r["logits"].get(str(d), 0.0) for d in record["methods"][METHOD]["pool"]]
              for record, r in align(records, rows)]
    return torch.tensor(logits, device="cuda").div(4).tanh().clamp_min(0)


@torch.inference_mode()
def evaluate(work, packed, source, previous, scores_dir, out, split, modes, gate_lock=None, route_path=None,
             target_scores=None):
    records = read_jsonl(source / f"{split}.lit.candidates.jsonl")
    pair_scores = load_scores(scores_dir, records)
    features, rows = load_packed(packed / "listwise_features.npz", split, METHOD)
    gate = confidence_gate(features, rows, previous, split, gate_lock) if GATED in modes else None
    if ANCHORED in modes or RELATION in modes:
        priorities, anchors = anchor_signals(records, route_path)
    if RELATION in modes:
        relations = relation_signals(records, target_scores)
    old = rows["choices"].cpu().numpy()
    candidates = {k: old for k in modes}
    if "qwen_guided" in modes:
        docs = read_jsonl(work / "corpus.jsonl")
        guided = []
        for i, row in enumerate(records):
            candidate = row["methods"][METHOD]
            pool = candidate["pool"]
            titles = [docs[d]["title"].casefold() for d in pool]
            frozen = [pool.index(d) for d in candidate["frozen"]]
            guided.append(build_list(old[i], frozen, titles, pair_scores[i]))
        candidates["qwen_guided"] = np.asarray(guided)
    pair = torch.from_numpy(pair_scores).to("cuda")
    predictions = {k: [] for k in candidates}
    for seed in SEEDS:
        head = context_head(previous, METHOD, seed, features.shape[-1])
        current = {k: [] for k in candidates}
        for block in batches(len(records), 64):
            vectors, supports = head.encode_pool(features[rows["pool"][block]], rows["extra"][block])
            ordered = torch.arange(len(vectors), device="cuda")
            for k, groups in candidates.items():
                indexes = torch.from_numpy(groups[block]).to("cuda", dtype=torch.long)
                local = pair[block][ordered[:, None, None], indexes].mean(-1)
                old_score, _ = head.score_sets(vectors, supports, indexes)
                if k == "qwen_only":
                    scores = local
                elif k == "reference":
                    scores = old_score
                else:
                    scores = 0.6 * standardize(old_score) + 0.4 * standardize(local)
                    if k == GATED:
                        scores = torch.where(gate[block, None], scores, old_score)
                    if k in (ANCHORED, RELATION):
                        rows_at = ordered[:, None, None]
                        strongest = priorities[block][rows_at, indexes].amax(-1)
                        includes_anchor = anchors[block][rows_at, indexes].any(-1)
                        scores = scores + ANCHOR_WEIGHT * strongest * includes_anchor
                        if k == RELATION:
                            direct = relations[block][rows_at, indexes].amax(-1)
                            scores = scores + RELATION_WEIGHT * direct * includes_anchor
                current[k].append(indexes[ordered, scores.argmax(-1)].cpu().numpy())
        for k, values in current.items():
            predictions[k].append(np.concatenate(values))
    data = summarize_predictions(
        read_jsonl(work / f"{split}.labels.jsonl"), records, candidates,
        {k: np.asarray(v) for k, v in predictions.items()}, METHOD, split, out,
    )
    if gate is not None:
        active = int(gate.sum())
        data["gated_budget"] = {"questions": len(gate), "queries_using_qwen": active,
                                "qwen_pairs": active * POOL, "full_qwen_pairs": len(gate) * POOL}
    write_json(out / f"{split}_qwen_results.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "score", "evaluate", "select"))
    for arg in ("work", "packed", "source", "previous", "scores", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--reuse", nargs=3, type=Path, metavar=("QUERIES", "CANDIDATES", "SCORES"))
    parser.add_argument("--modes", nargs="+", default=MODES, choices=(*MODES, GATED, ANCHORED, RELATION))
    parser.add_argument("--gate-lock", type=Path)
    parser.add_argument("--adaptive-routes", type=Path)
    parser.add_argument("--target-scores", type=Path)
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch(args.scores / "model.json")
    elif args.stage == "score":
        encode(args.work, args.source, args.scores, args.split, args.shard, args.shards, args.batch, args.reuse)
    elif args.stage == "evaluate":
        if args.modes[0] != "reference":
            parser.error("reference must be first for paired comparisons")
        if GATED in args.modes and args.gate_lock is None:
            parser.error("--gate-lock is required to evaluate the confidence gate")
        if (ANCHORED in args.modes or RELATION in args.modes) and args.adaptive_routes is None:
            parser.error("--adaptive-routes is required to evaluate the anchored score")
        if RELATION in args.modes and args.target_scores is None:
            parser.error("--target-scores is required to evaluate the relation score")
        evaluate(args.work, args.packed, args.source, args.previous,
                 args.scores / args.split, args.out, args.split, args.modes, args.gate_lock, args.adaptive_routes,
                 args.target_scores)
    else:
        select(args.out / "tune_qwen_results.json", args.out / "qwen_lock.json")
