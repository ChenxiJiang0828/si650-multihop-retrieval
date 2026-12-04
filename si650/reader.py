"""Run a fixed FLAN-T5 reader on each seed-17 system output."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .aggregate import paired_interval
from .data import document_text, read_jsonl, write_json, write_jsonl
from .encode import batches, bounds, local_model_options, REVISIONS
from .experiment import align, summarize
from .settings import BUDGET, CELLS, READER_DOC_LIMIT, READER_MODEL, SEEDS


def plan(work, out, gold_reference=False):
    queries = read_jsonl(work / "dev.queries.jsonl")
    candidates = read_jsonl(out / "dev.candidates.jsonl")
    baseline = read_jsonl(out / "baseline.predictions.jsonl")
    predictions = {cell: read_jsonl(out / "runs" / f"full-{cell}-{SEEDS[0]}" / "predictions.jsonl") for cell in CELLS}
    for rows in [candidates, baseline, *predictions.values()]:
        align(rows, queries)
    docs = read_jsonl(work / "corpus.jsonl")
    if gold_reference:
        labels = read_jsonl(work / "dev.labels.jsonl")
        align(labels, queries)

    output = []
    mapping = []
    for i, query in enumerate(queries):
        systems = {"BM25": baseline[i]["predictions"]["BM25"][0],
                   "PoolRank": candidates[i]["sets"][0], "Frozen": candidates[i]["frozen_independent"],
                   **{cell: rows[i]["set"] for cell, rows in predictions.items()}}
        if gold_reference:
            gold = labels[i]["gold"]
            fillers = [doc for doc in candidates[i]["pool"] if doc not in gold]
            systems["Gold"] = gold + fillers[:BUDGET - len(gold)]
        seen = {}
        row = {"id": query["id"], "systems": {}}
        for system, docs_out in systems.items():
            signature = tuple(sorted(docs_out, key=lambda idx: docs[idx]["id"]))
            if signature not in seen:
                seen[signature] = len(output)
                output.append({"idx": len(output), "question": query["question"], "docs": signature})
            row["systems"][system] = seen[signature]
        mapping.append(row)
    write_jsonl(out / "reader.inputs.jsonl", output)
    write_jsonl(out / "reader.mapping.jsonl", mapping)
    print(f"Reader plan: {len(output)} distinct inputs for {len(queries)} questions", flush=True)


def prepare_inputs(tok, docs, chosen):
    unique_docs = sorted({p for r in chosen for p in r["docs"]})
    encoded = {}
    for block in batches(len(unique_docs), 256):
        ids = unique_docs[block]
        texts = [document_text(docs[i]) for i in ids]
        items = tok(texts, add_special_tokens=False, truncation=True, max_length=READER_DOC_LIMIT)["input_ids"]
        encoded.update(zip(ids, items, strict=True))

    prefix = tok.encode("Answer the question using the passages. Give a short answer. Question:",
                        add_special_tokens=False)
    passages = tok.encode("Passages:", add_special_tokens=False)
    answer_label = tok.encode("Answer:", add_special_tokens=False)
    divider = tok.encode("Passage:", add_special_tokens=False)
    prompts = []
    for row in chosen:
        prompt = list(prefix)
        prompt.extend(tok.encode(row["question"], add_special_tokens=False, truncation=True, max_length=96))
        prompt.extend(passages)
        for i in row["docs"]:
            prompt.extend(divider)
            prompt.extend(encoded[i])
        prompt.extend(answer_label)
        prompt.append(tok.eos_token_id)
        prompts.append(prompt)
    return prompts


@torch.inference_mode()
def answer(work, out, shard, shards, batch_size, model=None):
    docs = read_jsonl(work / "corpus.jsonl")
    rows = read_jsonl(out / "reader.inputs.jsonl")
    lo, hi = bounds(len(rows), shard, shards)
    options = local_model_options(READER_MODEL)
    tok = AutoTokenizer.from_pretrained(READER_MODEL, **options)
    if model is None:
        model = AutoModelForSeq2SeqLM.from_pretrained(READER_MODEL, **options, dtype=torch.float16).to("cuda").eval()
    chosen = rows[lo:hi]
    prompts = prepare_inputs(tok, docs, chosen)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    decoded = [None] * len(prompts)
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for block in batches(len(order), batch_size):
        selected = order[block]
        padded = tok.pad({"input_ids": [prompts[i] for i in selected]}, padding=True,
                         pad_to_multiple_of=8, return_tensors="pt").to("cuda")
        answers = tok.batch_decode(model.generate(**padded, do_sample=False, num_beams=1, max_new_tokens=16),
                                  skip_special_tokens=True)
        for i, response in zip(selected, answers, strict=True):
            decoded[i] = response
        if block.start and block.start % (batch_size * 32) == 0:
            print(f"reader shard {shard}: {block.start}/{len(order)} in {perf_counter() - start:.0f}s", flush=True)
    write_jsonl(out / f"reader.predictions.{shard:02d}.jsonl",
                ({"idx": row["idx"], "answer": response} for row, response in zip(chosen, decoded, strict=True)))
    profile = {"shard": shard, "inputs": len(chosen), "start": lo, "end": hi,
               "mean_input_tokens": float(np.mean([len(p) for p in prompts])),
               "seconds": perf_counter() - start, "peak_mib": torch.cuda.max_memory_allocated() / 1048576,
               "empty": sum(not answer.strip() for answer in decoded), "revision": REVISIONS[READER_MODEL]}
    write_json(out / f"reader.profile.{shard:02d}.json", profile)
    print(json.dumps(profile), flush=True)


def normalized(value):
    value = value.lower()
    value = value.translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def score(prediction, gold):
    normalized_pred = normalized(prediction)
    em, f1 = 0.0, 0.0
    for candidate in gold:
        reference = normalized(candidate)
        em = max(em, float(normalized_pred == reference))
        a_tokens, b_tokens = normalized_pred.split(), reference.split()
        if not a_tokens or not b_tokens:
            f1 = max(f1, float(a_tokens == b_tokens))
            continue
        overlap = sum((Counter(a_tokens) & Counter(b_tokens)).values())
        f1 = max(f1, 2 * overlap / (len(a_tokens) + len(b_tokens)) if overlap else 0.0)
    return [em, f1]


def grade(work, out, shards):
    mapping = read_jsonl(out / "reader.mapping.jsonl")
    labels = read_jsonl(work / "dev.labels.jsonl")
    predictions = [row for shard in range(shards)
                   for row in read_jsonl(out / f"reader.predictions.{shard:02d}.jsonl")]
    assert all(row["idx"] == i for i, row in enumerate(predictions))
    report, raw = {}, {}
    for method in mapping[0]["systems"]:
        values = np.asarray([score(predictions[row["systems"][method]]["answer"], [label["answer"], *label["aliases"]])
                             for row, label in align(mapping, labels)])
        raw[method] = values
        report[method] = summarize(values, labels, ("em", "f1"))
    full = np.ones(len(labels), dtype=bool)
    effects = {f"D-{method}": paired_interval(raw["D"] - raw[method], labels, full, ("em", "f1"))
               for method in ("BM25", "Frozen", "B", "C")}
    result = {"systems": report, "paired_effects": effects, "unique_reader_inputs": len(predictions), "seed": SEEDS[0],
              "empty_answers": sum(not row["answer"].strip() for row in predictions)}
    write_json(out / "reader_results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "answer", "grade"))
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--gold-reference", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.out, gold_reference=args.gold_reference)
    elif args.stage == "answer":
        answer(args.work, args.out, args.shard, args.shards, args.batch)
    else:
        grade(args.work, args.out, args.shards)
