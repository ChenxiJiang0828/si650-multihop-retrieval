"""Screen reader fallback rules using saved generations and identical evidence."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import document_text, read_json, read_jsonl, write_json, write_jsonl
from .encode import local_model_options
from .experiment import slices, summarize
from .literature_reader import shard_outputs
from .paper_reader import ANSWER_LINE
from .reader import normalized, score
from .settings import READER_DOC_LIMIT, READER_MODEL


MODES = ("adapted", "qwen4b", "marker_fallback", "grounded_fallback")


def compare(work, capacity, reference, output, split, lock):
    local = read_jsonl(work / f"{split}.labels.jsonl")
    prompts = read_jsonl(capacity / "reader.inputs.jsonl")
    adapted = shard_outputs(reference)
    raw = {row["idx"]: row for file in sorted(capacity.glob("reader.predictions.*.jsonl"))
           for row in read_jsonl(file)}
    if set(raw) != set(adapted) or len(raw) != len(local) or len(prompts) != len(local):
        raise ValueError("Saved generations do not cover the same set of questions")
    fixed = read_json(lock)["chosen"] if split != "tune" else None
    modes = MODES if fixed is None else tuple(dict.fromkeys(("adapted", "qwen4b", fixed)))
    docs = read_jsonl(work / "corpus.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(READER_MODEL, **local_model_options(READER_MODEL))
    used = sorted({doc for row in prompts for doc in row["docs"]})
    text = {}
    for start in range(0, len(used), 256):
        block = used[start:start+256]
        full = [document_text(docs[i]) for i in block]
        encoded = tokenizer(full, add_special_tokens=False, verbose=False)["input_ids"]
        for i, chars, ids in zip(block, full, encoded, strict=True):
            limited = tokenizer.decode(ids[:READER_DOC_LIMIT], skip_special_tokens=True) if len(ids) > READER_DOC_LIMIT else chars
            text[i] = f" {normalized(limited)} "
    outcomes = {m: [] for m in modes}
    alternatives = []
    accepted = Counter()
    for i, (label, prompt) in enumerate(zip(local, prompts, strict=True)):
        if prompt["idx"] != i:
            raise ValueError("Prediction and question ordering differ")
        qwen = raw[i]["answer"]
        phrase = normalized(qwen)
        present = bool(phrase and ANSWER_LINE.search(raw[i]["raw"]))
        grounded = present and any(f" {phrase} " in text[d] for d in prompt["docs"])
        if present:
            accepted["marker"] += 1
            accepted[f"marker_hop_{label['hop']}"] += 1
        if grounded:
            accepted["grounded"] += 1
        candidates = {
            "adapted": adapted[i], "qwen4b": qwen,
            "marker_fallback": qwen if present else adapted[i],
            "grounded_fallback": qwen if grounded else adapted[i],
        }
        alternatives.append(candidates)
        gold = [label["answer"], *label["aliases"]]
        for mode in modes:
            outcomes[mode].append(score(candidates[mode], gold))
    cells = {m: np.asarray(v) for m, v in outcomes.items()}
    results = {m: summarize(v, local, METRICS) for m, v in cells.items()}
    baseline = cells["adapted"]
    pairs = {m: {h: paired_interval(v-baseline, local, mask, METRICS)
                 for h, mask in slices(local).items() if mask.any()}
             for m, v in cells.items() if m != "adapted"}
    if fixed is None:
        fixed = max(modes, key=lambda m: (results[m]["all"]["f1"], results[m]["all"]["em"]))
        write_json(lock, {"chosen": fixed, "rule": "calibration answer F1 then exact match"})
    write_json(output, {"systems": results, "paired": pairs, "accepted": accepted, "chosen": fixed})
    write_jsonl(output.with_name("fallback_predictions.jsonl"),
                ({"id": label["id"], "answer": candidates[fixed]}
                 for label, candidates in zip(local, alternatives, strict=True)))
    print(fixed, {mode:r["all"] for mode,r in results.items()}, flush=True)
    if fixed in pairs:
        print(pairs[fixed]["all"]["f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "capacity", "reference", "output", "lock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", default="tune", choices=("tune", "dev"))
    args = parser.parse_args()
    compare(args.work, args.capacity, args.reference, args.output, args.split, args.lock)

