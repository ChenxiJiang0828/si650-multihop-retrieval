"""Cache frozen dense retrieval embeddings and question-passage features."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .data import document_text, read_jsonl, write_json
from .settings import DENSE_LIMIT, DENSE_MODEL, PAIR_LIMIT, PAIR_MODEL, POOL


REVISIONS = {
    DENSE_MODEL: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    PAIR_MODEL: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "google/flan-t5-base": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
}


def local_model_options(name):
    return {"revision": REVISIONS[name], "local_files_only": True}


def load_encoder(name, factory):
    options = local_model_options(name)
    tokenizer = AutoTokenizer.from_pretrained(name, **options)
    model = factory.from_pretrained(name, **options, torch_dtype=torch.float16,
                                    attn_implementation="sdpa").to("cuda").eval()
    return tokenizer, model


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def batches(length, size):
    for i in range(0, length, size):
        yield slice(i, i + size)


def bounds(length, shard, shards):
    return length * shard // shards, length * (shard + 1) // shards


@torch.inference_mode()
def dense_vectors(texts, tokenizer, model, batch_size):
    vectors = []
    for batch in batches(len(texts), batch_size):
        inputs = tokenizer(texts[batch], padding=True, pad_to_multiple_of=8,
                           truncation=True, max_length=DENSE_LIMIT, return_tensors="pt").to("cuda")
        output = model(**inputs).last_hidden_state
        mask = inputs.attention_mask[:, :, None]
        pooled = (output.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        vectors.append(torch.nn.functional.normalize(pooled).half().cpu().numpy())
    return np.concatenate(vectors)


def dense_docs(work, cache, shard, shards, batch):
    start = perf_counter()
    docs = read_jsonl(work / "corpus.jsonl")
    lo, hi = bounds(len(docs), shard, shards)
    tokenizer, encoder = load_encoder(DENSE_MODEL, AutoModel)
    torch.cuda.reset_peak_memory_stats()
    vectors = dense_vectors([document_text(doc) for doc in docs[lo:hi]], tokenizer, encoder, batch)
    write_npz(cache / f"dense.docs.{shard:02d}.npz", vectors=vectors, lo=lo, hi=hi)
    receipt = {"shard": shard, "start": lo, "end": hi, "seconds": perf_counter() - start,
               "max_cuda_mib": torch.cuda.max_memory_allocated() / 1048576,
               "checkpoint": REVISIONS[DENSE_MODEL], "max_tokens": DENSE_LIMIT}
    write_json(cache / f"dense.docs.{shard:02d}.json", receipt)
    print(receipt, flush=True)


@torch.inference_mode()
def dense_queries(work, cache, out, shards, batch, splits):
    torch.set_float32_matmul_precision("highest")
    docs = []
    end = 0
    for shard in range(shards):
        with np.load(cache / f"dense.docs.{shard:02d}.npz") as piece:
            assert end == int(piece["lo"])
            end = int(piece["hi"])
            docs.append(piece["vectors"])
    docs = torch.from_numpy(np.concatenate(docs)).to("cuda", dtype=torch.float32)
    tokenizer, model = load_encoder(DENSE_MODEL, AutoModel)
    for split in splits:
        queries = read_jsonl(work / f"{split}.queries.jsonl")
        start = perf_counter()
        vectors = dense_vectors([q["question"] for q in queries], tokenizer, model, batch)
        ranks = []
        for block in batches(len(queries), batch):
            q = torch.from_numpy(vectors[block]).to("cuda", dtype=torch.float32)
            values = q @ docs.T
            ranks.append(values.topk(POOL, sorted=True).indices.cpu().numpy().astype(np.int32))
        write_npz(out / f"{split}.dense.npz", ranks=np.concatenate(ranks),
                  encoder_search_ms_per_query=1000 * (perf_counter() - start) / len(queries))
        print(f"{split}: dense retrieval on {len(queries)} questions, {perf_counter() - start:.2f}s", flush=True)


@torch.inference_mode()
def pair_features(work, feature_plan, cache, shard, shards, batch):
    start = perf_counter()
    docs = [document_text(doc) for doc in read_jsonl(work / "corpus.jsonl")]
    plan = read_jsonl(feature_plan)
    lo, hi = bounds(len(plan), shard, shards)
    size = sum(len(record["docs"]) for record in plan[lo:hi])
    tokenizer, model = load_encoder(PAIR_MODEL, AutoModelForSequenceClassification)
    questions = []
    passages = []
    offsets = [0]
    for row in plan[lo:hi]:
        questions.extend([row["question"]] * len(row["docs"]))
        passages.extend(docs[doc] for doc in row["docs"])
        offsets.append(len(passages))
    features = np.empty((size, model.config.hidden_size + 1), np.float16)
    kept_tokens = np.empty(size, np.uint16)
    torch.cuda.reset_peak_memory_stats()
    for selection in batches(size, batch):
        inputs = tokenizer(questions[selection], passages[selection], padding=True, pad_to_multiple_of=8,
                           truncation=True, max_length=PAIR_LIMIT, return_tensors="pt").to("cuda")
        result = model.bert(**inputs)
        logits = model.classifier(model.dropout(result.pooler_output))
        features[selection] = torch.cat((result.last_hidden_state[:, 0], logits), dim=1).cpu().numpy()
        kept_tokens[selection] = inputs.attention_mask.sum(dim=1).cpu().numpy()
        if selection.start and selection.start % (batch * 150) == 0:
            print(f"pair shard {shard}: {selection.start}/{size} in {perf_counter() - start:.0f}s", flush=True)
    write_npz(cache / f"pairs.{shard:02d}.npz", features=features, lengths=kept_tokens,
              offsets=np.asarray(offsets), lo=lo, hi=hi)
    receipt = {"shard": shard, "couples": size, "start": lo, "end": hi, "seconds": perf_counter() - start,
               "max_cuda_mib": torch.cuda.max_memory_allocated() / 1048576,
               "tokens_mean": float(kept_tokens.mean()), "reaches_token_cap": int((kept_tokens == PAIR_LIMIT).sum()),
               "checkpoint": REVISIONS[PAIR_MODEL], "max_tokens": PAIR_LIMIT}
    write_json(cache / f"pairs.{shard:02d}.json", receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "dense-docs", "dense-queries", "pairs"))
    parser.add_argument("work", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=112)
    parser.add_argument("--splits", nargs="+", default=["tune", "train", "dev"])
    parser.add_argument("--models", nargs="+", choices=tuple(REVISIONS), default=list(REVISIONS))
    args = parser.parse_args()
    if args.stage == "fetch":
        from huggingface_hub import snapshot_download

        patterns = ["config.json", "tokenizer*.json", "vocab.txt", "special_tokens_map.json",
                    "model.safetensors", "spiece.model", "generation_config.json"]
        for name in args.models:
            revision = REVISIONS[name]
            folder = snapshot_download(name, revision=revision, allow_patterns=patterns, max_workers=3)
            if not (Path(folder) / "model.safetensors").is_file():
                raise FileNotFoundError(f"Missing safetensors weights for {name} at {revision}")
            print(f"{name} {revision} cached", flush=True)
    elif args.stage == "dense-docs":
        dense_docs(args.work, args.cache, args.shard, args.shards, args.batch)
    elif args.stage == "dense-queries":
        dense_queries(args.work, args.cache, args.out, args.shards, args.batch, args.splits)
    else:
        pair_features(args.work, args.out / "feature_plan.jsonl", args.cache, args.shard, args.shards, args.batch)


if __name__ == "__main__":
    main()
