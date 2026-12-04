"""Score prespecified retrieval and reranking combinations on the same queries."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import read_jsonl, write_json
from .iterative_rerank import CHOICES, select
from .iterative_sets import candidate_lists, score_lists, summarize_predictions
from .literature_rank import load_inputs


REFERENCE = "both:reference"


def compare(work, cache, source, prior, refits, output, split, variants):
    started = perf_counter()
    parsed = {key: key.split(":") for key in variants}
    sources = {key: pool for key, (pool, _) in parsed.items()}
    if any(head not in CHOICES for _, head in parsed.values()):
        raise ValueError("Unknown reranker configuration")
    with np.load(cache / "listwise_features.npz") as arrays:
        features = torch.from_numpy(arrays["features"]).to("cuda")
        inputs = {pool: load_inputs(arrays, split, pool) for pool in set(sources.values())}
    records = read_jsonl(source / f"{split}.lit.candidates.jsonl")
    proposals, choices = {}, {}
    use_marginal = any(head.startswith("marginal") for _, head in parsed.values())
    docs = read_jsonl(work / "corpus.jsonl") if use_marginal else None
    for pool, rows in inputs.items():
        use_marginal = any(p == pool and h.startswith("marginal") for p, h in parsed.values())
        modes = ("original", "marginal") if use_marginal else ("original",)
        proposals[pool] = candidate_lists(features, rows, records, docs, prior, output, pool, modes,
                                           guide_method="both")
    predictions = {}
    for key, (pool, head) in parsed.items():
        mode = "marginal" if head.startswith("marginal") else "original"
        choices[key] = proposals[pool][mode]
        weight_bank = prior if head == "reference" else refits / head
        predictions.update(score_lists(features, inputs[pool], {key: choices[key]}, weight_bank, "both"))
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    # Key names are kept human-readable while prediction filenames remain portable.
    file_names = {key: key.replace(":", "-") for key in parsed}
    summary = summarize_predictions(
        labels, records, {file_names[k]: v for k, v in choices.items()},
        {file_names[k]: v for k, v in predictions.items()}, "both", split, output,
        pool_names={file_names[k]: v for k, v in sources.items()},
    )
    summary["systems"] = {k: summary["systems"][file_names[k]] for k in parsed}
    summary["seconds"] = perf_counter()-started
    write_json(output / f"{split}_mix_results.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evaluate", "select"))
    for arg in ("work", "cache", "source", "prior", "refits", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--variants", nargs="+", default=[REFERENCE])
    args = parser.parse_args()
    if args.stage == "evaluate":
        if args.variants[0] != REFERENCE:
            parser.error(f"{REFERENCE} must be first for paired comparisons")
        compare(args.work, args.cache, args.source, args.prior, args.refits, args.output,
                args.split, args.variants)
    else:
        select(args.output / "tune_mix_results.json", args.output / "configuration_lock.json", REFERENCE)
