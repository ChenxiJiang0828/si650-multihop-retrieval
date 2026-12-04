"""Aggregate locked Voyager predictions and paired source-group intervals."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .data import read_json, read_jsonl, write_json
from .experiment import align, candidate_status, candidate_table, slices, summarize, support_metrics
from .settings import CELLS, SEEDS


METRICS = ("complete", "recall", "f1")


def grade(rows, labels, field):
    return np.asarray([support_metrics(set(label["gold"]), row[field]) for row, label in align(rows, labels)])


def conditional(values, labels, ceiling):
    summary = summarize(values, labels, METRICS)
    for key, mask in slices(labels).items():
        eligible = mask & ceiling
        if key in summary:
            summary[key]["conditional"] = float(values[eligible, 0].mean()) if eligible.any() else None
    return summary


def paired_interval(values, labels, mask, metrics=METRICS):
    group_map = {}
    groups = np.asarray([group_map.setdefault(row["group"], len(group_map))
                         for keep, row in zip(mask, labels, strict=True) if keep], dtype=np.int32)
    n_groups = len(group_map)
    sizes = np.bincount(groups)
    group_sums = np.stack([np.bincount(groups, weights=column) for column in values[mask].T], axis=1)
    rng = np.random.default_rng(650)
    sampled = rng.integers(0, n_groups, (2000, n_groups))
    means = group_sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)[:, None]
    quantiles = np.percentile(means, [2.5, 97.5], axis=0).T
    return {metric: {"delta": float(values[mask, i].mean()), "ci95": quantiles[i].tolist(),
                     "groups": n_groups, "questions": int(mask.sum())}
            for i, metric in enumerate(metrics)}


def load_run(out, cohort, cell, seed, candidates, labels):
    folder = out / "runs" / f"{cohort}-{cell}-{seed}"
    profile = read_json(folder / "profile.json")
    rows = read_jsonl(folder / "predictions.jsonl")
    for row, candidate in align(rows, candidates):
        assert row["set"] == candidate["sets"][row["candidate_index"]]
        if "unconstrained" in row:
            assert len(set(row["unconstrained"])) == 5
            assert set(row["unconstrained"]) <= set(candidate["pool"])
    means = grade(rows, labels, "set")
    return rows, means, profile


def example_cases(work, labels, candidates, a_rows, d_rows, ceilings):
    queries = read_jsonl(work / "dev.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    cases = {}
    for i, (row, label) in enumerate(align(queries, labels)):
        gold, pool_ok, set_ok = set(label["gold"]), *ceilings[i]
        a_correct = gold.issubset(a_rows[i]["set"])
        d_correct = gold.issubset(d_rows[i]["set"])
        if not pool_ok:
            name = "pool_miss"
        elif not set_ok:
            name = "set_miss"
        elif d_correct and not a_correct:
            name = "d_gain"
        elif a_correct and not d_correct:
            name = "d_loss"
        elif not d_correct and not a_correct:
            name = "both_miss"
        else:
            continue
        if name in cases:
            continue

        def descriptions(indices):
            return [{"title": docs[j]["title"], "id": docs[j]["id"], "support": j in gold} for j in indices]

        pool = candidates[i]["pool"]
        cases[name] = {"id": row["id"], "question": row["question"], "hop": label["hop"],
                       "annotated": descriptions(label["gold"]), "A": descriptions(a_rows[i]["set"]),
                       "D": descriptions(d_rows[i]["set"]),
                       "missing_from_pool": descriptions(sorted(gold - set(pool))),
                       "number_of_complete_sets": sum(gold.issubset(s) for s in candidates[i]["sets"])}
        if len(cases) == 5:
            break
    return cases


def token_audit(work, out):
    from transformers import AutoTokenizer

    from .encode import local_model_options
    from .settings import PAIR_LIMIT, PAIR_MODEL

    tokenizer = AutoTokenizer.from_pretrained(PAIR_MODEL, **local_model_options(PAIR_MODEL))
    plan = read_jsonl(out / "feature_plan.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    from .data import document_text

    used = sorted({doc for row in plan for doc in row["docs"]})
    doc_lengths = {}
    for lo in range(0, len(used), 512):
        doc_ids = used[lo:lo + 512]
        entries = tokenizer([document_text(docs[i]) for i in doc_ids], add_special_tokens=False,
                            return_length=True, verbose=False)
        doc_lengths.update(zip(doc_ids, entries["length"], strict=True))
    queries = tokenizer([row["question"] for row in plan], add_special_tokens=False, return_length=True, verbose=False)
    gold = {row["id"]: set(row["gold"]) for split in ("train", "tune", "dev")
            for row in read_jsonl(work / f"{split}.labels.jsonl")}
    result = defaultdict(lambda: {"pairs": 0, "truncated": 0, "support_pairs": 0, "support_truncated": 0,
                                  "max_query_tokens": 0})
    special = tokenizer.num_special_tokens_to_add(pair=True)
    for row, q_length in zip(plan, queries["length"], strict=True):
        record = result[row["split"]]
        record["max_query_tokens"] = max(record["max_query_tokens"], q_length)
        for doc in row["docs"]:
            truncated = (q_length + doc_lengths[doc] + special) > PAIR_LIMIT
            record["pairs"] += 1
            record["truncated"] += int(truncated)
            if doc in gold[row["id"]]:
                record["support_pairs"] += 1
                record["support_truncated"] += int(truncated)
    write_json(out / "token_audit.json", dict(result))
    print(json.dumps(result, indent=2), flush=True)


def aggregate(work, out):
    labels = read_jsonl(work / "dev.labels.jsonl")
    retrieval = read_jsonl(out / "dev.all.retrieval.jsonl")
    candidates = read_jsonl(out / "dev.candidates.jsonl")
    ceilings = np.asarray([candidate_status(set(label["gold"]), row["pool"], row["sets"])
                           for row, label in align(candidates, labels)], dtype=bool)
    pool_ok, set_ok = ceilings.T
    baseline = read_jsonl(out / "baseline.predictions.jsonl")
    bm25 = np.asarray([support_metrics(set(label["gold"]), row["predictions"]["BM25"][0])
                       for row, label in align(baseline, labels)])
    frozen = grade(candidates, labels, "frozen_independent")
    first = np.asarray([support_metrics(set(label["gold"]), row["sets"][0])
                        for row, label in align(candidates, labels)])
    methods = {"BM25": summarize(bm25, labels, METRICS),
               "PoolRank": conditional(first, labels, set_ok),
               "Frozen": conditional(frozen, labels, set_ok)}
    ceiling_summary = summarize(ceilings, labels, ("pool_complete", "set_complete"))
    for key, mask in slices(labels).items():
        ceiling_summary[key].update({"pool_complete_count": int((mask & pool_ok).sum()),
                                     "set_complete_count": int((mask & set_ok).sum()),
                                     "pool_failure": int((mask & ~pool_ok).sum()),
                                     "set_failure": int((mask & pool_ok & ~set_ok).sum())})

    effects = {}
    diagnostic, diagnostic_outcomes = {}, {}
    profiles = {}
    raw = {}
    for cell in CELLS:
        runs = [load_run(out, "full", cell, seed, candidates, labels) for seed in SEEDS]
        profiles[cell] = [run[2] for run in runs]
        matrices = np.asarray([run[1] for run in runs])
        assert np.all(matrices[..., 0] <= set_ok[None, :])
        raw[cell] = matrices.mean(axis=0)
        methods[cell] = conditional(raw[cell], labels, set_ok)
        for key, mask in slices(labels).items():
            methods[cell][key]["seed_complete"] = matrices[:, mask, 0].mean(axis=1).tolist()
            methods[cell][key]["complete_seed_sd"] = float(matrices[:, mask, 0].mean(axis=1).std(ddof=1))
            methods[cell][key]["rerank_failure_expected_count"] = float(mask[set_ok].sum() - raw[cell][mask, 0].sum())
        if "unconstrained" in runs[0][0][0]:
            loose = np.asarray([grade(run[0], labels, "unconstrained") for run in runs]).mean(axis=0)
            methods[f"{cell}_Unconstrained"] = summarize(loose, labels, METRICS)

        columns = ("middle_margin", "terminal_margin")
        margins = np.asarray([[[row[key] for key in columns] for row in run[0]] for run in runs])
        outcomes = (margins > 0) + 0.5 * (margins == 0)
        diagnostic_outcomes[cell] = outcomes.mean(axis=0)
        diagnostic[cell] = summarize(np.column_stack((outcomes.mean(axis=0), margins.mean(axis=0))),
                                     labels, ("middle_accuracy", "terminal_accuracy", "middle_margin", "terminal_margin"))

    contrasts = {"C-A": raw["C"] - raw["A"], "B-A": raw["B"] - raw["A"],
                 "D-C": raw["D"] - raw["C"], "D-B": raw["D"] - raw["B"],
                 "interaction": (raw["D"] - raw["C"]) - (raw["B"] - raw["A"]),
                 "D-Frozen": raw["D"] - frozen, "D-BM25": raw["D"] - bm25}
    for name, difference in contrasts.items():
        effects[name] = {key: paired_interval(difference, labels, mask) for key, mask in slices(labels).items()}

    diagnostic_effects = {key: paired_interval(diagnostic_outcomes["D"] - diagnostic_outcomes["C"],
                                                labels, mask, ("middle_accuracy", "terminal_accuracy"))
                          for key, mask in slices(labels).items()}

    transfer, transfer_values = {}, {}
    for cohort in ("short", "matched"):
        runs = [load_run(out, cohort, "D", seed, candidates, labels) for seed in SEEDS]
        matrix = np.asarray([row[1] for row in runs])
        assert np.all(matrix[..., 0] <= set_ok[None, :])
        profiles[cohort] = [row[2] for row in runs]
        transfer_values[cohort] = matrix.mean(axis=0)
        transfer[cohort] = conditional(transfer_values[cohort], labels, set_ok)["4"]
        transfer[cohort]["seed_complete"] = matrix[:, slices(labels)["4"], 0].mean(axis=1).tolist()
        assert all(p["tune_questions"] == profiles["short"][0]["tune_questions"] for p in profiles[cohort])
    transfer["short_minus_matched"] = paired_interval(transfer_values["short"] - transfer_values["matched"],
                                                       labels, slices(labels)["4"])
    cases = example_cases(work, labels, candidates, load_run(out, "full", "A", SEEDS[0], candidates, labels)[0],
                          load_run(out, "full", "D", SEEDS[0], candidates, labels)[0], ceilings)
    output = {"main": methods, "ceilings": ceiling_summary, "effects": effects, "profiles": profiles,
              "diagnostic": diagnostic, "diagnostic_effects": diagnostic_effects,
              "transfer": transfer, "cases": cases,
              "dev_retrieval": candidate_table(retrieval, labels)}
    write_json(out / "results.json", output)
    with (out / "main_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "hop", "questions", *METRICS, "conditional"])
        for system, by_hop in methods.items():
            for hop, row in by_hop.items():
                writer.writerow([system, hop, row["questions"], *(row[key] for key in METRICS), row.get("conditional")])
    print(json.dumps({"main": {name: by_hop["all"] for name, by_hop in methods.items()},
                      "ceilings": ceiling_summary["all"], "transfer": transfer}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--token-audit", action="store_true")
    args = parser.parse_args()
    if args.token_audit:
        token_audit(args.work, args.out)
    else:
        aggregate(args.work, args.out)
