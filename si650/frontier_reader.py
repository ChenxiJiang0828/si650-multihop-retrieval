"""Read fixed MuSiQue evidence with a pinned local llama.cpp model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from os import environ
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from .data import document_text, read_json, read_jsonl, write_json, write_jsonl
from .encode import bounds, local_model_options
from .experiment import align
from .paper_reader import ANSWER_LINE, reader_messages, short_answer
from .settings import BUDGET, READER_DOC_LIMIT, READER_MODEL


FORMATS = ("short", "reasoned", "think", "cite", "lookup", "trace")
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
                 "required": ["answer"], "additionalProperties": False}
CITED_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "support": {"type": "array", "items": {"type": "integer", "enum": [1, 2, 3, 4, 5]}, "maxItems": 5},
        "answer": {"type": "string"},
    },
    "required": ["support", "answer"], "additionalProperties": False,
}


LOOKUP_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "maxItems": 2, "items": {
        "type": "object", "properties": {"anchor": {"type": "string"}, "search": {"type": "string"}},
        "required": ["anchor", "search"], "additionalProperties": False}}},
    "required": ["queries"], "additionalProperties": False,
}

TRACE_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "maxItems": 4, "items": {
        "type": "object", "properties": {
            "source": {"type": "integer", "minimum": 0, "maximum": 9},
            "anchor": {"type": "string"}, "search": {"type": "string"},
        }, "required": ["source", "anchor", "search"], "additionalProperties": False}}},
    "required": ["queries"], "additionalProperties": False,
}


def plan(work, out, split, source=None, retrieval=None, sample=None):
    queries = read_jsonl(work / f"{split}.queries.jsonl")
    if source is not None:
        rows = read_jsonl(source)
        if len(rows) != len(queries):
            raise ValueError("Copied reader plan has a different query count")
        if any(r["idx"] != i or r["question"] != q["question"]
               for i, (r, q) in enumerate(zip(rows, queries, strict=True))):
            raise ValueError("Copied reader plan has different questions or positions")
    else:
        docs = read_jsonl(work / "corpus.jsonl")
        rows = [{"idx": i, "question": q["question"], "docs": sorted(r["set"], key=lambda d: docs[d]["id"])}
                for i, (q, r) in enumerate(align(queries, read_jsonl(retrieval)))]
    ids = {q["id"]: i for i, q in enumerate(queries)}
    indices = [ids[r["id"]] for r in read_jsonl(sample)] if sample is not None else list(range(len(rows)))
    if any(len(set(rows[i]["docs"])) != BUDGET for i in indices):
        raise ValueError("Each reader input must contain five distinct passages")
    write_jsonl(out / "reader.inputs.jsonl", ({**rows[i], "idx": j} for j, i in enumerate(indices)))
    write_jsonl(out / "mapping.jsonl", ({"id": queries[i]["id"], "prior_idx": i, "idx": j}
                                        for j, i in enumerate(indices)))


def reader_texts(docs, rows, doc_limit):
    tokenizer = AutoTokenizer.from_pretrained(READER_MODEL, **local_model_options(READER_MODEL))
    used = sorted({doc for r in rows for doc in r["docs"]})
    text = {}
    for start in range(0, len(used), 256):
        block = used[start:start + 256]
        original = [document_text(docs[d]) for d in block]
        encoded = tokenizer(original, add_special_tokens=False, verbose=False)["input_ids"]
        for d, chars, ids in zip(block, original, encoded, strict=True):
            text[d] = (tokenizer.decode(ids[:doc_limit], skip_special_tokens=True)
                       if len(ids) > doc_limit else chars)
    return text


def make_payload(question, passages, style):
    if style == "reasoned":
        messages = reader_messages("\n\n".join(passages), question, "reasoned")
    else:
        numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, 1))
        messages = [
            {"role": "system", "content": ("Read the passages, follow the relevant facts across them, and return a JSON "
                                          "object with a short answer phrase. Use a name, place, date or concise phrase "
                                          "without a sentence or explanation.")},
            {"role": "user", "content": f"Passages:\n{numbered}\n\nQuestion: {question}"},
        ]
    if style == "cite":
        messages[0]["content"] = (
            "First select the numbered passages that connect the facts required to answer the question. "
            "Put only the directly useful passage numbers in the support array, in reasoning order. "
            "Then give the short answer phrase in the answer field. Use the requested name, place, date, "
            "or concise phrase. Return only the JSON object."
        )
    if style == "lookup":
        messages[0]["content"] = (
            "Plan searches for the missing factual links in a multihop question. "
            "Treat earlier searches as already attempted. Inspect the current passages to work out which "
            "relations are already supported. If the entire answer chain is supported, return an empty queries array. "
            "Otherwise propose up to two different standalone questions for new missing links. "
            "For each, copy an exact title or entity already present in the passages as anchor, and use that "
            "exact anchor in the new search. Prefer a missing link late in a partial chain or a different bridge "
            "entity when an earlier query could not establish a connection. Do not quote the original question, "
            "repeat an earlier search, or name a search entity that is absent from the passages. "
            "Return only the JSON object."
        )
    if style == "trace":
        messages[0]["content"] = (
            "Trace the original multi-hop question into the individual facts needed to answer it. "
            "Return up to four distinct short standalone fact questions, one per required relation. "
            "Include the earlier supported relations as well as missing ones. Use possible intermediate "
            "entities revealed by the passages to ask the next specific question. Prefer the entity "
            "best supported by a passage. You may skip a relation if its entity is still unknown. "
            "Copy the exact entity or title as anchor and include it in search. "
            "Set source to 0 for a name copied from the original question, otherwise set it to the "
            "number of the passage that supplies the anchor. Do not copy an answer into its question. "
            "Previous searches are hypotheses. Output the JSON object only."
        )
    max_tokens = {"short": 40, "reasoned": 96, "think": 160, "cite": 64, "lookup": 120, "trace": 208}[style]
    payload = {"messages": messages, "temperature": 0, "top_k": 1, "seed": 650, "stream": False,
               "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": style == "think"}}
    if style != "reasoned":
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "short_answer", "strict": True,
            "schema": {"cite": CITED_ANSWER_SCHEMA, "lookup": LOOKUP_SCHEMA, "trace": TRACE_SCHEMA}.get(style, ANSWER_SCHEMA),
        }}
    return payload


def choose_answer(raw, style):
    if style == "reasoned":
        return short_answer(raw, "reasoned"), bool(ANSWER_LINE.search(raw))
    try:
        parsed = json.loads(raw)
        if style in ("lookup", "trace"):
            limit = 2 if style == "lookup" else 4
            return raw, isinstance(parsed, dict) and isinstance(parsed.get("queries"), list) and len(parsed["queries"]) <= limit
        answer = parsed["answer"]
        if isinstance(answer, str):
            return answer.strip(), bool(answer.strip())
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    return raw, False


def complete(row, texts, style, address):
    payload = make_payload(row["question"], [texts[i] for i in row["docs"]], style)
    req = Request(address, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=240) as response:
                value = json.load(response)
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    choice = value["choices"][0]
    message = choice["message"]
    raw = message.get("content") or ""
    answer, valid = choose_answer(raw, style)
    usage = value.get("usage", {})
    record = {"idx": row["idx"], "answer": answer, "raw": raw, "valid": valid,
              "finish_reason": choice.get("finish_reason"), "input_tokens": usage.get("prompt_tokens", 0),
              "output_tokens": usage.get("completion_tokens", 0),
              "had_reasoning": bool(message.get("reasoning_content"))}
    if style == "cite":
        record["support"] = json.loads(raw).get("support", []) if valid else []
    return record


def answer(work, panel, out, model, port, shard, shards, slots, style, doc_limit):
    questions = read_jsonl(panel / "reader.inputs.jsonl")
    docs = read_jsonl(work / "corpus.jsonl")
    start, end = bounds(len(questions), shard, shards)
    if environ.get("SI650_STRIPED_READER") == "1":
        requested = questions[shard::shards]
    else:
        requested = questions[start:end]
    texts = reader_texts(docs, requested, doc_limit)
    address = f"http://127.0.0.1:{port}/v1/chat/completions"
    timestamp = perf_counter()
    result = []
    with ThreadPoolExecutor(max_workers=slots) as generation:
        for r in generation.map(lambda q: complete(q, texts, style, address), requested):
            result.append(r)
            if len(result) % 75 == 0:
                print(f"Reader shard {shard}: {len(result)}/{len(requested)}", flush=True)
    write_jsonl(out / f"reader.predictions.{shard:02d}.jsonl", result)
    profile = {"shard": shard, "questions": len(result), "seconds": perf_counter() - timestamp,
               "doc_limit": doc_limit, "style": style, "concurrent_requests": slots,
               "valid": sum(r["valid"] for r in result), "finished_at_limit": sum(r["finish_reason"] == "length" for r in result),
               "with_reasoning": sum(r["had_reasoning"] for r in result),
               "input_tokens": sum(r["input_tokens"] for r in result), "output_tokens": sum(r["output_tokens"] for r in result),
               "model": read_json(model)}
    write_json(out / f"reader.profile.{shard:02d}.json", profile)
    print(profile, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "answer"))
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--source-plan", type=Path)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--doc-limit", type=int, default=READER_DOC_LIMIT)
    parser.add_argument("--style", choices=FORMATS, default="short")
    args = parser.parse_args()
    if args.stage == "plan":
        if (args.source_plan is None) == (args.retrieval is None):
            parser.error("Provide exactly one of --source-plan and --retrieval")
        plan(args.work, args.out, args.split, args.source_plan, args.retrieval, args.sample)
    else:
        if args.panel is None or args.model is None or not args.port:
            parser.error("Answer requires --panel, --model and --port")
        answer(args.work, args.panel, args.out, args.model, args.port, args.shard, args.shards,
               args.slots, args.style, args.doc_limit)
