"""Adapt the fixed FLAN-T5 reader using only the established fitting cohort."""

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import REVISIONS, local_model_options
from .experiment import align, slices, summarize
from .literature_reader import shard_outputs
from .reader import answer, prepare_inputs, score
from .settings import BUDGET, READER_MODEL, SEEDS


RANK = 16
LORA_SCALE = 32 / RANK
SEED = 650
GLOBAL_BATCH = 16
LEARNING_RATE = 3e-4
ANSWER_CAP = 16
METRICS = ("em", "f1")


class LowRankLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(0.05)
        self.down = nn.Linear(base.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.base(hidden) + LORA_SCALE * self.up(self.down(self.dropout(hidden)))


def load_adaptation(device, checkpoint=None):
    options = local_model_options(READER_MODEL)
    dtype = torch.float16 if checkpoint else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(READER_MODEL, **options, dtype=dtype)
    model.requires_grad_(False)
    for name, layer in list(model.named_modules()):
        parent, _, leaf = name.rpartition(".")
        if leaf in ("q", "v") and isinstance(layer, nn.Linear):
            setattr(model.get_submodule(parent), leaf, LowRankLinear(layer))
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if set(parameters) != set(state):
            raise ValueError(f"Adapter keys do not match {checkpoint}")
        with torch.no_grad():
            for name, param in parameters.items():
                param.copy_(state[name])
        model.half()
    model.to(device)
    return model, parameters


def fit_examples(work, candidates):
    docs = read_jsonl(work / "corpus.jsonl")
    questions = read_jsonl(work / "train.queries.jsonl")
    labels = read_jsonl(work / "train.labels.jsonl")
    rows = read_jsonl(candidates / "train.lit.candidates.jsonl")
    align(questions, rows)
    fit_groups = {r["group"] for r in labels}
    for split in ("tune", "dev"):
        if fit_groups & {r["group"] for r in read_jsonl(work / f"{split}.labels.jsonl")}:
            raise ValueError("The fitting and validation source components overlap")
    inputs = []
    for (query, label), row in zip(align(questions, labels), rows, strict=True):
        gold = set(label["gold"])
        pool = row["methods"]["both"]["pool"]
        context = sorted(gold | set([d for d in pool if d not in gold][:BUDGET - len(gold)]),
                         key=lambda d: docs[d]["id"])
        if len(context) != BUDGET:
            raise ValueError(f"Incomplete fitting input for {label['id']}")
        inputs.append({"question": query["question"], "docs": context})
    tokenizer = AutoTokenizer.from_pretrained(READER_MODEL, **local_model_options(READER_MODEL))
    prompts = prepare_inputs(tokenizer, docs, inputs)
    targets = tokenizer([r["answer"] for r in labels], truncation=True, max_length=ANSWER_CAP)["input_ids"]
    return tokenizer, prompts, targets


def training_order(prompts, rng):
    shuffled = rng.permutation(len(prompts))
    blocks = []
    for offset in range(0, len(shuffled), GLOBAL_BATCH * 20):
        block = sorted(shuffled[offset:offset + GLOBAL_BATCH * 20], key=lambda i: len(prompts[i]))
        blocks.extend([block[i:i + GLOBAL_BATCH] for i in range(0, len(block), GLOBAL_BATCH)])
    rng.shuffle(blocks)
    return blocks


def fit(work, candidates, output, epochs, micro):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if GLOBAL_BATCH % (world * micro):
        raise ValueError("Global batch must be divisible by GPUs times microbatch")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.manual_seed(SEED)
    tokenizer, prompts, targets = fit_examples(work, candidates)
    if len(prompts) % GLOBAL_BATCH:
        raise ValueError("Fitting input count must be divisible by the global batch")
    if world > 1:
        torch.distributed.init_process_group("nccl", device_id=device)
    model, params = load_adaptation(device)
    model.train()
    parallel = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False) if world > 1 else model
    optimizer = torch.optim.AdamW(params.values(), lr=LEARNING_RATE, weight_decay=0.01)
    updates = epochs * (len(prompts) // GLOBAL_BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(updates * 0.06), updates)
    rng = np.random.default_rng(SEED)
    per_rank = GLOBAL_BATCH // world
    history = []
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        running = 0.0
        for step, group in enumerate(training_order(prompts, rng), start=1):
            indices = group[rank:GLOBAL_BATCH:world]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, per_rank, micro):
                ids = indices[offset:offset + micro]
                encoded = tokenizer.pad({"input_ids": [prompts[i] for i in ids]}, padding=True,
                                        pad_to_multiple_of=8, return_tensors="pt").to(device)
                target = nn.utils.rnn.pad_sequence(
                    [torch.tensor(targets[i], dtype=torch.long) for i in ids], batch_first=True, padding_value=-100,
                ).to(device)
                syncing = offset + micro == per_rank or world == 1
                with nullcontext() if syncing else parallel.no_sync():
                    loss = parallel(**encoded, labels=target, use_cache=False).loss * micro / per_rank
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite reader training loss")
                    loss.backward()
                running += float(loss.detach())
            nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if rank == 0 and step % 50 == 0:
                print(f"Epoch {epoch}, update {step}: loss {running/step:.3f}", flush=True)
        if rank == 0:
            path = output / f"epoch-{epoch}.pt"
            temporary = path.with_suffix(".part")
            torch.save({k: v.detach().cpu() for k, v in params.items()}, temporary)
            temporary.replace(path)
            history.append({"epoch": epoch, "loss_rank_zero": running/step, "updates": step,
                            "seconds": perf_counter()-start,
                            "peak_mib": torch.cuda.max_memory_allocated()/2**20})
            write_json(output / "fit.json", {
                "revision": REVISIONS[READER_MODEL], "questions": len(prompts), "seed": SEED, "rank": RANK,
                "trainable_parameters": sum(t.numel() for t in params.values()), "global_batch": GLOBAL_BATCH,
                "gpu_count": world, "microbatch": micro, "learning_rate": LEARNING_RATE, "history": history,
                "training_precision": "float32", "answer_tokens": ANSWER_CAP,
                "context": "all supports and the highest-ranked nongold pool passages, sorted by corpus ID",
            })
            print(history[-1], flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


def plan(work, source, output, split):
    docs = read_jsonl(work / "corpus.jsonl")
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    rows = read_jsonl(source / f"{split}.blend.{SEEDS[0]}.jsonl")
    inputs = [{"idx": i, "question": q["question"], "docs": sorted(r["set"], key=lambda d: docs[d]["id"])}
              for i, (q, r) in enumerate(align(questions, rows))]
    if any(len(set(r["docs"])) != BUDGET for r in inputs):
        raise ValueError("Each reader must receive exactly five distinct retrieved passages")
    write_jsonl(output / "reader.inputs.jsonl", inputs)


def grade(labels, plans, systems, output, lock=None):
    values = {}
    for name, (directory, indices) in systems.items():
        answers = shard_outputs(directory)
        if set(indices) - set(answers):
            raise ValueError(f"Missing predictions for {name}")
        values[name] = np.asarray([score(answers[i], [r["answer"], *r["aliases"]])
                                   for i, r in zip(indices, labels, strict=True)])
    complete = np.asarray([set(label["gold"]) <= set(plan["docs"]) for label, plan in zip(labels, plans, strict=True)])
    results = {name: summarize(v, labels, METRICS) for name, v in values.items()}
    reference = values["original"]
    paired = {name: {h: paired_interval(v-reference, labels, mask, METRICS)
                     for h, mask in slices(labels).items() if mask.any()}
              for name, v in values.items() if name != "original"}
    grouped = {}
    for name, v in values.items():
        grouped[name] = {key: {"n": int(mask.sum()), "f1": float(v[mask, 1].mean())}
                         for key, mask in (("full_support", complete), ("partial_support", ~complete)) if mask.any()}
    write_json(output, {"systems": results, "paired": paired, "by_support": grouped})
    if lock:
        chosen = max(results, key=lambda m: (results[m]["all"]["f1"], results[m]["all"]["em"]))
        write_json(lock, {"chosen": chosen, "rule": "calibration answer F1, then exact match"})
    print({name: result["all"] for name, result in results.items()}, flush=True)


def grade_scope(work, output, split, modes, lock=None):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    inputs = read_jsonl(output / "reader.inputs.jsonl")
    indices = range(len(labels))
    grade(labels, inputs, {m: (output/m, indices) for m in modes}, output / "results.json", lock)


def grade_official(work, reference, adapted, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    maps = align(read_jsonl(reference / "mapping.jsonl"), labels)
    plans = read_jsonl(reference / "flan/reader.inputs.jsonl")
    if read_jsonl(adapted / "reader.inputs.jsonl") != plans:
        raise ValueError("The official comparison requires identical five-passage inputs")
    for scope in ("wide", "dev"):
        indices = [row[scope] for row, _ in maps]
        controls = {"original": reference/"flan", "rationale": reference/"selected_reasoned", "adapted": adapted}
        grade(labels, [plans[i] for i in indices], {m: (folder, indices) for m, folder in controls.items()},
              output / f"{scope}_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "plan", "answer", "grade", "official"))
    for name in ("work", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro", type=int, default=2)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--modes", nargs="+", default=["original", "epoch-1", "epoch-2"])
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        fit(args.work, args.source, args.output, args.epochs, args.micro)
    elif args.stage == "plan":
        plan(args.work, args.source, args.output, args.split)
    elif args.stage == "answer":
        model = None
        if args.checkpoint:
            model, _ = load_adaptation("cuda", args.checkpoint)
            model.eval()
        answer(args.work, args.output, args.shard, args.shards, args.batch, model=model)
    elif args.stage == "grade":
        grade_scope(args.work, args.output, args.split, args.modes, args.lock)
    else:
        grade_official(args.work, args.source, args.checkpoint, args.output)
