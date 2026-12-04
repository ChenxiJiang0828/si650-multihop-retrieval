"""Test shortlisted trace settings with a fixed reader and freeze a replay policy."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS
from .aggregate import paired_interval
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, slices, summarize
from .frontier_grade import predictions
from .fourhop_rank import eligible
from .reader import score
from .settings import BUDGET


def evidence_screen(rank):
    base = rank["systems"]["prior"]
    candidates = {}
    for route, variant in rank["routes"].items():
        for method, stats in variant["systems"].items():
            if (stats["4"]["complete"] >= base["4"]["complete"]
                    and stats["4"]["recall"] >= base["4"]["recall"]
                    and stats["all"]["complete"] >= base["all"]["complete"] - .0035
                    and stats["all"]["recall"] >= base["all"]["recall"] - .0035):
                priority = stats["4"]["complete"] + .3 * stats["4"]["recall"] + .4 * stats["all"]["complete"]
                candidates.setdefault(method, []).append((priority, route))
    if not candidates:
        # Keep one candidate available for a controlled failure analysis.
        best = max(rank["policies"], key=lambda m: (
            rank["systems"][m]["4"]["complete"], rank["systems"][m]["4"]["recall"]))
        return {best: ["all"]}
    methods = sorted(candidates, key=lambda n: -max(p for p, _ in candidates[n]))[:3]
    return {name: [route for _, route in sorted(candidates[name], reverse=True)] for name in methods}


def known_answers(previous, model):
    if previous is None:
        return {}
    answer_dir = previous / "generations" / "short"
    metadata = [read_json(p) for p in answer_dir.glob("reader.profile.*.json")]
    expected = read_json(model)
    if not metadata or any(r["doc_limit"] != 384 or r["style"] != "short" or r["model"] != expected for r in metadata):
        raise ValueError("Saved answers use different reader settings")
    candidates = read_jsonl(previous / "reader.inputs.jsonl")
    replayed = predictions(answer_dir)
    if set(replayed) != set(range(len(candidates))):
        raise ValueError("Saved answers do not fully cover their reader inputs")
    return {(r["question"], tuple(r["docs"])): replayed[r["idx"]] for r in candidates}


def plan(work, previous, candidate, output, split, reuse, model):
    rank = read_json(candidate / "rank.json")
    policies = evidence_screen(rank)
    questions = read_jsonl(work / f"{split}.queries.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    records = {"prior": previous, **{name: candidate / f"{split}.{name}.17.jsonl" for name in policies}}
    sets = {name: [r["set"] for _, r in align(questions, read_jsonl(path))] for name, path in records.items()}
    cached = known_answers(reuse, model)
    prompts, mapping, replayed = [], [], []
    for i, q in enumerate(questions):
        selected = {}
        versions = {}
        for name, rows in sets.items():
            passages = tuple(sorted(rows[i], key=lambda d: docs[d]["id"]))
            if len(set(passages)) != BUDGET:
                raise ValueError("Every QA comparison must use five distinct passages")
            if passages not in versions:
                reused = cached.get((q["question"], passages))
                if reused is None:
                    versions[passages] = len(prompts)
                    prompts.append({"idx": len(prompts), "question": q["question"], "docs": passages})
                else:
                    index = -(len(replayed) + 1)
                    versions[passages] = index
                    replayed.append({**reused, "idx": index})
            selected[name] = versions[passages]
        mapping.append({"id": q["id"], "predictions": selected})
    write_jsonl(output / "reader.inputs.jsonl", prompts)
    write_jsonl(output / "qa.mapping.jsonl", mapping)
    write_jsonl(output / "qa.reused.jsonl", replayed)
    write_json(output / "qa.screen.json", {"policies": policies, "questions": len(questions),
                                            "reader_calls": len(prompts), "reused_inputs": len(replayed)})
    print("TRACE_QA_CALIBRATION_PLAN", len(prompts), "new and", len(replayed), "reused", policies, flush=True)


def grade(work, candidate, output, split, lock):
    rank = read_json(candidate / "rank.json")
    screen = read_json(output / "qa.screen.json")
    generated = predictions(output / "generations" / "short")
    if set(generated) != set(range(screen["reader_calls"])):
        raise ValueError("Incomplete answer generations")
    memo = output / "qa.reused.jsonl"
    if memo.is_file():
        generated.update({r["idx"]: r for r in read_jsonl(memo)})
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    routes = read_jsonl(candidate / "route_scores.jsonl")
    values = np.asarray([r["score"] for _, r in align(labels, routes)])
    mapping = read_jsonl(output / "qa.mapping.jsonl")
    ordered = list(align(labels, mapping))
    methods = ("prior", *screen["policies"])
    scored = {method: np.asarray([
        score(generated[r["predictions"][method]]["answer"], [l["answer"], *l["aliases"]])
        for l, r in ordered
    ]) for method in methods}
    evaluated = {}
    scores_by_policy = {}
    grouped = slices(labels)
    base = summarize(scored["prior"], labels, METRICS)
    for method, options in screen["policies"].items():
        for route in options:
            notice = rank["routes"][route]
            mask = eligible(values, notice["threshold"])
            compared = np.where(mask[:, None], scored[method], scored["prior"])
            policy = f"{method}.{route}"
            result = summarize(compared, labels, METRICS)
            evidence = notice["systems"][method]
            baseline = rank["systems"]["prior"]
            passes = (result["4"]["f1"] >= base["4"]["f1"] and result["all"]["f1"] >= base["all"]["f1"]
                      and evidence["4"]["complete"] > baseline["4"]["complete"]
                      and evidence["4"]["recall"] >= baseline["4"]["recall"]
                      and evidence["all"]["complete"] >= baseline["all"]["complete"] - .0035)
            priority = result["all"]["f1"] + .45 * result["4"]["f1"] + .55 * evidence["4"]["complete"]
            evaluated[policy] = {"method": method, "route": route, "threshold": notice["threshold"],
                                 "accepted": bool(passes), "priority": priority, "answers": result,
                                 "evidence": evidence, "calls": notice["requested"]}
            scores_by_policy[policy] = compared
    chosen = max(evaluated, key=lambda k: (evaluated[k]["accepted"], evaluated[k]["priority"], -evaluated[k]["calls"]))
    configuration = evaluated[chosen]
    delta = scores_by_policy[chosen] - scored["prior"]
    paired = {h: paired_interval(delta, labels, m, METRICS) for h, m in grouped.items()}
    write_json(output / "qa.results.json", {"baseline": base, "choices": evaluated, "chosen": chosen, "paired": paired})
    write_json(lock, {
        "method": configuration["method"], "route": configuration["route"], "threshold": configuration["threshold"],
        "passes_calibration": configuration["accepted"], "questions": len(ordered),
        "calibration_rule": ("Prefer nondecreasing overall and four-hop answer F1 with a gain in four-hop complete "
                             "evidence, then maximize their weighted sum with four-hop completeness."),
    })
    print("TRACE_QA_CALIBRATION_CHOICE", chosen, configuration["accepted"], flush=True)
    print("TRACE_QA_CALIBRATION_DELTA", {h: paired[h]["f1"] for h in ("all","4")}, flush=True)


def select_citations(strict, rebound, lock):
    calibration = {name: read_json(folder / "qa.results.json")
                   for name, folder in (("strict", strict), ("rebound", rebound))}
    results = {key: data["choices"][data["chosen"]] for key, data in calibration.items()}
    selected = max(results, key=lambda key: (results[key]["accepted"], results[key]["priority"], key == "strict"))
    record = results[selected]
    write_json(lock, {
        "citation_policy": selected,
        "method": record["method"], "route": record["route"], "threshold": record["threshold"],
        "passes_calibration": record["accepted"], "questions": record["answers"]["all"]["questions"],
        "citation_comparison": {mode: {
            "method": r["method"], "route": r["route"], "passed": r["accepted"],
            "all_f1": r["answers"]["all"]["f1"], "four_f1": r["answers"]["4"]["f1"],
            "four_complete": r["evidence"]["4"]["complete"],
        } for mode, r in results.items()},
        "rule": "Prefer passing calibration guardrails, then the same weighted priority across citation modes.",
    })
    print("FOURHOP_POLICY_LOCKED", selected, record["method"], record["route"], record["accepted"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    plan_parser = subparsers.add_parser("plan")
    grade_parser = subparsers.add_parser("grade")
    pick_parser = subparsers.add_parser("select")
    for command in (plan_parser, grade_parser):
        for name in ("work", "candidate", "output"):
            command.add_argument(name, type=Path)
        command.add_argument("--split", default="tune")
    plan_parser.add_argument("--previous", type=Path, required=True)
    plan_parser.add_argument("--reuse", type=Path)
    plan_parser.add_argument("--model", type=Path)
    grade_parser.add_argument("--lock", type=Path, required=True)
    for name in ("strict", "rebound", "lock"):
        pick_parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.work, args.previous, args.candidate, args.output, args.split, args.reuse, args.model)
    elif args.stage == "grade":
        grade(args.work, args.candidate, args.output, args.split, args.lock)
    else:
        select_citations(args.strict, args.rebound, args.lock)
