"""Plan multiple grounded searches against the remaining evidence gaps."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .adaptive_retrieval import parse
from .data import read_jsonl, tokens, write_json, write_jsonl
from .experiment import align
from .frontier_grade import predictions
from .frontier_reader import plan as reader_plan, reader_texts


CLIP = 248


def prepare(work, source, earlier, recent, out, split, sample=None, reuse=None):
    reader_plan(work, out, split, retrieval=source, sample=sample)
    mapping = read_jsonl(out / "mapping.jsonl")
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    first, second = [{q["id"]: row.get("search", "") for q, row in align(queries, read_jsonl(p))}
                     for p in (earlier, recent)]
    pending = []
    history = []
    for row, ref in zip(read_jsonl(out / "reader.inputs.jsonl"), mapping, strict=True):
        a, b = first[ref["id"]], second[ref["id"]]
        searches = list(dict.fromkeys(text for text in (a, b) if text))
        context = "\n".join(f"- {q}" for q in searches) if searches else "(none)"
        question = f"Earlier searches:\n{context}\n\nOriginal question: {row['question']}"
        pending.append({**row, "question": question})
        history.append({"id": ref["id"], "searches": searches})
    memo = {}
    prior = {}
    if reuse:
        actions = {r["id"]: r for r in read_jsonl(reuse / "actions.jsonl")}
        prior = {last["id"]: row for last, row in zip(read_jsonl(reuse / "history.jsonl"),
                                                     read_jsonl(reuse / "reader.inputs.jsonl"), strict=True)}
    new_prompts, new_history = [], []
    for row, last in zip(pending, history, strict=True):
        qid = last["id"]
        other = prior.get(qid)
        if other and other["question"] == row["question"] and other["docs"] == row["docs"]:
            memo[qid] = actions[qid]
        else:
            new_prompts.append({**row, "idx": len(new_prompts)})
            new_history.append(last)
    write_jsonl(out / "reader.inputs.jsonl", new_prompts)
    write_jsonl(out / "history.jsonl", new_history)
    write_jsonl(out / "reused.jsonl", memo.values())
    write_jsonl(out / "all_queries.jsonl", ({"id": row["id"]} for row in queries))


def repeated(query, searched):
    words = set(tokens(query))
    for previous in searched:
        other = set(tokens(previous))
        if words and other and len(words & other) / len(words | other) >= .80:
            return True
    return False


def verify(work, out):
    rows = read_jsonl(out / "reader.inputs.jsonl")
    history = read_jsonl(out / "history.jsonl")
    parsed = predictions(out / "generations" / "lookup") if rows else {}
    if set(parsed) != set(range(len(rows))):
        raise ValueError("Planner outputs are incomplete")
    text = reader_texts(read_jsonl(work / "corpus.jsonl"), rows, CLIP) if rows else {}
    cleaned, statuses = [], Counter()
    for r, last in zip(rows, history, strict=True):
        record = parsed[r["idx"]]
        accepted = []
        if record["valid"]:
            queries = json.loads(record["raw"]).get("queries", [])
            passages = [(i, text[i]) for i in r["docs"]]
            for action in queries:
                anchor, search = action.get("anchor", ""), action.get("search", "")
                if not isinstance(anchor, str) or not isinstance(search, str):
                    statuses["malformed"] += 1
                    continue
                decision = parse(f"ANCHOR: {anchor}\nSEARCH: {search}", passages)
                status = decision["status"]
                if status == "planned" and repeated(decision["search"], last["searches"] + [a["search"] for a in accepted]):
                    status = "repeated"
                statuses[status] += 1
                if status == "planned":
                    accepted.append(decision)
        else:
            statuses["invalid"] += 1
        cleaned.append({"id": last["id"], "branches": accepted})
    saved = read_jsonl(out / "reused.jsonl") if (out / "reused.jsonl").is_file() else []
    requested = {r["id"]: r for r in [*cleaned, *saved]}
    all_queries = read_jsonl(out / "all_queries.jsonl")
    write_jsonl(out / "actions.jsonl", (requested.get(r["id"], {**r, "branches": []}) for r in all_queries))
    write_json(out / "planner_summary.json", {"questions": len(all_queries), "called": len(cleaned),
                 "reused": len(saved), "accepted_questions": sum(bool(r["branches"]) for r in requested.values()),
                "two_action_questions": sum(len(r["branches"]) == 2 for r in requested.values()),
                "action_status": dict(statuses), "clip": CLIP})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "verify"))
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--earlier", type=Path)
    p.add_argument("--recent", type=Path)
    p.add_argument("--split", default="tune")
    p.add_argument("--sample", type=Path)
    p.add_argument("--reuse", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.work, a.source, a.earlier, a.recent, a.output, a.split, a.sample, a.reuse)
    else:
        verify(a.work, a.output)
