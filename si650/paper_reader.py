"""Measure reader gaps with the same MuSiQue questions and returned passages."""

import argparse
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .aggregate import paired_interval
from .data import document_text, read_json, read_jsonl, write_json, write_jsonl
from .encode import batches, bounds, local_model_options
from .experiment import align, slices, summarize
from .literature_reader import shard_outputs
from .reader import score
from .settings import BUDGET, READER_DOC_LIMIT, READER_MODEL


MAX_ANSWER_TOKENS = 16
NEW_READER = "Qwen/Qwen3-1.7B"
NEW_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
STYLES = ("direct", "span", "reasoned")
DEMO = ("Passages:\nThe Clock Tower was designed by Nora Mills.\n"
        "Nora Mills was born in Bergen.\n\nQuestion: Where was the designer of the Clock Tower born?")
ANSWER_LINE = re.compile(r"(?im)^\s*(?:final\s+)?answer\s*:\s*(\S[^\n]*)")


def plan(work, wide, restricted, output):
    questions = read_jsonl(work / "dev.queries.jsonl")
    old = read_jsonl(wide / "dev.blend.17.jsonl")
    new = read_jsonl(restricted / "dev.blend.17.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    align(questions, old)
    align(questions, new)
    shared, mapping = [], []
    for query, before, after in zip(questions, old, new, strict=True):
        signatures = {}
        row = {"id": query["id"]}
        for name, record in (("wide", before), ("dev", after)):
            evidence = tuple(sorted(record["set"], key=lambda i: docs[i]["id"]))
            assert len(set(evidence)) == BUDGET
            if evidence not in signatures:
                signatures[evidence] = len(shared)
                shared.append({"idx": len(shared), "question": query["question"], "docs": list(evidence)})
            row[name] = signatures[evidence]
        mapping.append(row)
    flan_inputs = output / "flan" / "reader.inputs.jsonl"
    if flan_inputs.is_file():
        assert read_jsonl(flan_inputs) == shared
    else:
        write_jsonl(flan_inputs, shared)
    write_jsonl(output / "qwen" / "reader.inputs.jsonl", shared)
    write_jsonl(output / "mapping.jsonl", mapping)
    print(f"{len(shared)} identical, deduplicated evidence prompts for each reader", flush=True)


def fetch_reader(model_config, cache):
    from huggingface_hub import snapshot_download

    settings = read_json(model_config) if model_config.is_file() else {"model": NEW_READER, "revision": NEW_REVISION}
    snapshot = snapshot_download(
        settings["model"], revision=settings["revision"], cache_dir=cache,
        allow_patterns=["model*.safetensors", "model.safetensors.index.json", "config.json",
                        "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                        "chat_template.jinja"],
        max_workers=3,
    )
    if not list(Path(snapshot).glob("model*.safetensors")):
        raise FileNotFoundError(f"Missing reader weights at {snapshot}")
    write_json(model_config, settings)
    print("The pinned reader snapshot is available", settings["revision"], flush=True)


def reader_messages(passages, question, style):
    if style == "direct":
        messages = [{"role": "user", "content": ("Answer the question using the passages. Give only a short answer."
                     f"\n\nQuestion: {question}\n\nPassages:\n{passages}")}]
    else:
        system = ("Read the passages and answer the question. Return the shortest answer phrase you can support."
                  " If a name or date answers the question, give only that name or date.")
        example = "Answer: Bergen"
        if style == "reasoned":
            system += (" State the relevant connections in a few short sentences. End with a new line of the form"
                       " Answer: <short answer>.")
            example = "Nora Mills designed the Clock Tower. She was born in Bergen.\nAnswer: Bergen"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": DEMO},
                    {"role": "assistant", "content": example},
                    {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"}]
    return messages


def reader_prompt(tokenizer, passages, question, style):
    messages = reader_messages(passages, question, style)
    marked = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return marked + "Answer:" if style == "span" else marked


def short_answer(text, style):
    text = text.strip()
    if style == "direct":
        return text
    matches = ANSWER_LINE.findall(text)
    return matches[-1].strip() if matches else (text.splitlines()[0] if style == "span" and text else text)


@torch.inference_mode()
def answer_qwen(work, output, model_config, hf_cache, shard, shards, batch_size, style="direct"):
    docs = read_jsonl(work / "corpus.jsonl")
    rows = read_jsonl(output / "reader.inputs.jsonl")
    lo, hi = bounds(len(rows), shard, shards)
    requested = rows[lo:hi]
    config = read_json(model_config)
    options = {"revision": config["revision"], "local_files_only": True, "cache_dir": hf_cache}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], padding_side="left", **options)
    reference = AutoTokenizer.from_pretrained(READER_MODEL, **local_model_options(READER_MODEL))
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float16,
                                                 attn_implementation="sdpa", **options).to("cuda").eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def cap(text, limit):
        tokens = reference(text, add_special_tokens=False)["input_ids"]
        return reference.decode(tokens[:limit], skip_special_tokens=True) if len(tokens) > limit else text

    used = {index for row in requested for index in row["docs"]}
    text = {i: cap(document_text(docs[i]), READER_DOC_LIMIT) for i in used}
    prompts = []
    for row in requested:
        passages = "\n\n".join(text[i] for i in row["docs"])
        question = cap(row["question"], 96)
        prompts.append(reader_prompt(tokenizer, passages, question, style))
    tokens = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    answers = [None] * len(tokens)
    raw = [None] * len(tokens)
    limit = 96 if style == "reasoned" else MAX_ANSWER_TOKENS
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for block in batches(len(order), batch_size):
        indices = order[block]
        batch = tokenizer.pad({"input_ids":[tokens[i] for i in indices]},
                              padding=True, pad_to_multiple_of=8, return_tensors="pt").to("cuda")
        output_tokens = model.generate(**batch, do_sample=False, max_new_tokens=limit,
                                       pad_token_id=tokenizer.pad_token_id)
        text_rows = tokenizer.batch_decode(output_tokens[:, batch["input_ids"].shape[1]:],
                                           skip_special_tokens=True)
        for i, text_row in zip(indices, text_rows, strict=True):
            raw[i] = text_row.strip()
            answers[i] = short_answer(text_row, style)
        if block.start and block.start % (batch_size * 25) == 0:
            print(f"Qwen reader {shard}: {block.start}/{len(order)}", flush=True)
    write_jsonl(output / f"reader.predictions.{shard:02d}.jsonl",
                ({"idx": row["idx"], "answer": answer, "raw": generated}
                 for row, answer, generated in zip(requested, answers, raw, strict=True)))
    profile = {"shard": shard, "inputs": len(answers), "start": lo, "end": hi,
               "seconds": perf_counter()-started, "max_cuda_mib": torch.cuda.max_memory_allocated()/2**20,
               "revision": config["revision"], "thinking": False, "style": style, "max_new_tokens": limit}
    write_json(output / f"reader.profile.{shard:02d}.json", profile)
    print(profile, flush=True)


def grade(work, output, qwen_directory=None, results_path=None):
    labels = read_jsonl(work / "dev.labels.jsonl")
    rows = read_jsonl(output / "mapping.jsonl")
    flan = shard_outputs(output / "flan")
    qwen = shard_outputs(qwen_directory or output / "qwen")
    gold = [[r["answer"], *r["aliases"]] for _, r in align(rows, labels)]
    systems = {
        "wide_flan": [flan[row["wide"]] for row in rows],
        "dev_flan": [flan[row["dev"]] for row in rows],
        "dev_qwen": [qwen[row["dev"]] for row in rows],
        "wide_qwen": [qwen[row["wide"]] for row in rows],
    }
    outcomes = {k: np.asarray([score(answer, label) for answer, label in zip(v, gold, strict=True)])
                for k, v in systems.items()}
    names = ("em", "f1")
    report = {k: summarize(v, labels, names) for k, v in outcomes.items()}
    paired = {}
    for target, source in (("dev_flan", "wide_flan"), ("dev_qwen", "dev_flan"),
                           ("wide_qwen", "wide_flan")):
        effect = outcomes[target] - outcomes[source]
        paired[f"{target}_vs_{source}"] = {
            h: paired_interval(effect, labels, mask, names)
            for h, mask in slices(labels).items() if mask.any()
        }
    write_json(results_path or output / "paper_reader_results.json", {"systems": report, "paired": paired,
                                                                     "retrieval_seed": 17,
                                                                     "flan_calls": len(flan), "qwen_calls": len(qwen)})
    print({k: v["all"] for k, v in report.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fetch", "answer", "grade"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--restricted", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--hf-cache", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--style", choices=STYLES, default="direct")
    parser.add_argument("--qwen-directory", type=Path)
    parser.add_argument("--results-path", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.wide, args.restricted, args.output)
    elif args.stage == "fetch":
        fetch_reader(args.model, args.hf_cache)
    elif args.stage == "answer":
        answer_qwen(args.work, args.output, args.model, args.hf_cache, args.shard, args.shards, args.batch, args.style)
    else:
        grade(args.work, args.output, args.qwen_directory, args.results_path)
