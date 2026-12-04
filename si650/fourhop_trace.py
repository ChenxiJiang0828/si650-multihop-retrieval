"""Trace grounded question requirements using evidence from the preceding retrieval round."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .adaptive_retrieval import mentions, phrase
from .data import read_jsonl, tokens, write_json, write_jsonl
from .experiment import align
from .frontier_grade import predictions
from .frontier_reader import reader_texts
from .multibridge_plan import repeated
from .multibridge_retrieve import interleave


CLIP = 180
MAX_DOCS = 9


def prepare(work, split, retrieved, routes, earlier, recent, alternate, output, sample):
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    prior = read_jsonl(retrieved)
    lookups = read_jsonl(routes)
    alternates = read_jsonl(alternate)
    searches = [read_jsonl(path) for path in (earlier, recent)]
    aligned = [dict((q["id"], row) for q, row in align(queries, batch))
               for batch in (prior, lookups, alternates, *searches)]
    previous, branches, secondary, first, second = aligned
    selected = {row["id"] for row in read_jsonl(sample)} if sample else {row["id"] for row in queries}
    prompts, mapping = [], []
    for row in queries:
        qid = row["id"]
        if qid not in selected:
            continue
        last = previous[qid]["set"]
        steps = branches[qid]["branches"]
        extra = interleave([*(step["targets"][:4] for step in steps), secondary[qid]["set"]])
        evidence = list(dict.fromkeys([*last, *extra]))[:MAX_DOCS]
        history = list(dict.fromkeys(text for text in (
            first[qid].get("search", ""), second[qid].get("search", ""),
            *(step["search"] for step in steps),
        ) if text))
        hint = "\n".join(f"- {query}" for query in history) if history else "(none)"
        prompts.append({"idx": len(prompts), "docs": evidence,
                        "question": f"Earlier search hypotheses:\n{hint}\n\nOriginal question: {row['question']}"})
        mapping.append({"id": qid, "question": row["question"], "selected": last, "searches": history})
    if len(mapping) != len(selected):
        raise ValueError("Some requested questions were absent from the replay")
    write_jsonl(output / "reader.inputs.jsonl", prompts)
    write_jsonl(output / "trace.mapping.jsonl", mapping)
    write_jsonl(output / "trace.all.jsonl", ({"id": q["id"]} for q in queries))
    print("TRACE_PLAN", len(prompts), "of", len(queries), flush=True)


def validate(action, question, listed, text, rebind=True):
    if not isinstance(action, dict):
        return None, "format"
    anchor, search, pos = (action.get(key) for key in ("anchor", "search", "source"))
    if not isinstance(anchor, str) or not isinstance(search, str) or type(pos) is not int:
        return None, "format"
    anchor, search = anchor.strip(), search.strip()
    key = phrase(anchor)
    if len(key) < 3 or len(tokens(anchor)) > 12 or len(tokens(search)) > 32 or not mentions(search, key):
        return None, "inconsistent"
    name_in_question = mentions(question, key)
    doc = listed[pos - 1] if 1 <= pos <= len(listed) else None
    if (pos == 0 and name_in_question) or (doc is not None and mentions(text[doc], key)):
        status = "accepted"
    elif rebind:
        doc = None if name_in_question else next((d for d in listed if mentions(text[d], key)), None)
        if doc is None and not name_in_question:
            return None, "ungrounded"
        status = "citation_rebound"
    else:
        return None, "ungrounded"
    return {"search": search, "anchor_text": anchor, "anchor": None if name_in_question else doc}, status


def verify(work, output, strict_citations=False):
    rows = read_jsonl(output / "reader.inputs.jsonl")
    mapping = read_jsonl(output / "trace.mapping.jsonl")
    answers = predictions(output / "generations" / "trace") if rows else {}
    if set(answers) != set(range(len(rows))):
        raise ValueError("Trace output coverage differs from the prompt count")
    text = reader_texts(read_jsonl(work / "corpus.jsonl"), rows, CLIP) if rows else {}
    results, stats = {}, Counter()
    for row, link in zip(rows, mapping, strict=True):
        value = answers[row["idx"]]
        kept = []
        actions = json.loads(value["raw"])["queries"] if value["valid"] else []
        if not value["valid"]:
            stats["invalid_trace"] += 1
        for action in actions:
            checked, status = validate(action, link["question"], row["docs"], text, rebind=not strict_citations)
            if checked is not None and repeated(checked["search"], [step["search"] for step in kept]):
                checked, status = None, "duplicate_within_trace"
            stats[status] += 1
            if checked is not None:
                anchor = checked["anchor"]
                checked["new_anchor"] = anchor is not None and anchor not in link["selected"]
                checked["prior_search"] = repeated(checked["search"], link["searches"])
                kept.append(checked)
        results[link["id"]] = kept
    all_rows = read_jsonl(output / "trace.all.jsonl")
    output_rows = [{**row, "slots": results.get(row["id"], [])} for row in all_rows]
    write_jsonl(output / "slots.jsonl", output_rows)
    slots = [s for row in output_rows for s in row["slots"]]
    summary = {"questions": len(all_rows), "called": len(rows), "slot_count": len(slots),
               "slots_per_question": dict(Counter(len(r["slots"]) for r in output_rows)),
               "new_anchor": sum(s["new_anchor"] for s in slots),
               "prior_search": sum(s["prior_search"] for s in slots), "checks": dict(stats), "clip": CLIP,
               "strict_citations": strict_citations}
    write_json(output / "trace.json", summary)
    print("TRACE_SLOTS_READY", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="tune")
    parser.add_argument("--strict-citations", action="store_true")
    for flag in ("retrieved", "routes", "earlier", "recent", "alternate", "sample"):
        parser.add_argument(f"--{flag}", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.work, args.split, args.retrieved, args.routes, args.earlier, args.recent, args.alternate,
                args.output, args.sample)
    else:
        verify(args.work, args.output, args.strict_citations)

