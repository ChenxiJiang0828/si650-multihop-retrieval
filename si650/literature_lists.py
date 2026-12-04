"""Prepare real proposal lists and reuse the revision's pinned MiniLM pair encodings."""

import argparse
from pathlib import Path

import numpy as np

from .data import read_json, read_jsonl, write_json, write_jsonl
from .encode import REVISIONS, write_npz
from .experiment import align, candidate_status
from .literature_embed import doc_vectors
from .rank import frozen_slot
from .settings import PAIR_LIMIT, PAIR_MODEL


SPLITS = ("train", "tune", "dev")


def methods(out):
    return tuple(dict.fromkeys(("legacy", read_json(out / "retrieval_lock.json")["chosen"])))


def previous_rows(previous, filename="feature_plan.jsonl"):
    cursor = 0
    mapping = {}
    for row in read_jsonl(previous / filename):
        mapping[row["id"]] = {doc: cursor + k for k, doc in enumerate(row["docs"])}
        cursor += len(row["docs"])
    return mapping, cursor


def prepare(work, cache, out, previous, splits=SPLITS, method_names=None, reuse_plan="feature_plan.jsonl"):
    reference = read_json(previous / "feature_profile.json")
    assert all(r["checkpoint"] == REVISIONS[PAIR_MODEL] and r["max_tokens"] == PAIR_LIMIT for r in reference)
    seen, size = previous_rows(previous, reuse_plan)
    all_rows, missing, slots, reuse = [], [], [], []
    fresh_count = 0
    chosen = method_names or methods(out)
    for split in splits:
        questions = read_jsonl(work / f"{split}.queries.jsonl")
        retrieved = read_jsonl(out / f"{split}.lit.retrieval.jsonl")
        for q, r in align(questions, retrieved):
            needed = sorted({d for method in chosen for d in r["variants"][method]["pool"]})
            common = {"id": q["id"], "split": split, "question": q["question"]}
            all_rows.append({**common, "docs": needed})
            missing_docs = []
            cached = seen.get(q["id"], {})
            for doc in needed:
                i = cached.get(doc)
                if i is None:
                    slots.append(fresh_count)
                    reuse.append(False)
                    fresh_count += 1
                    missing_docs.append(doc)
                else:
                    slots.append(i)
                    reuse.append(True)
            missing.append({**common, "docs": missing_docs})
    write_jsonl(out / "all_pair_plan.jsonl", all_rows)
    write_jsonl(out / "feature_plan.jsonl", missing)
    write_npz(cache / "pair_reuse.npz", slots=np.asarray(slots, dtype=np.int32),
              reuse=np.asarray(reuse, dtype=bool), previous_size=size)
    note = {"rows": len(all_rows), "needed_pairs": len(slots), "new_pairs": fresh_count,
            "reused_pairs": len(slots)-fresh_count, "methods": chosen}
    write_json(out / "pair_reuse.json", note)
    print(note, flush=True)


def full_features(cache, old_cache):
    with np.load(old_cache / "features.npz") as z:
        prior = z["features"]
    with np.load(cache / "pair_reuse.npz") as z:
        slots, reuse, previous_size = z["slots"], z["reuse"], int(z["previous_size"])
    assert len(prior) == previous_size
    patches, end = [], 0
    for file in sorted(cache.glob("pairs.*.npz")):
        with np.load(file) as z:
            assert int(z["lo"]) == end
            end = int(z["hi"])
            patches.append(z["features"])
    unseen = np.concatenate(patches) if patches else np.zeros((0, prior.shape[-1]), dtype=np.float16)
    assert len(unseen) == int((~reuse).sum())
    features = np.empty((len(slots), prior.shape[-1]), dtype=np.float16)
    features[reuse] = prior[slots[reuse]]
    features[~reuse] = unseen[slots[~reuse]]
    assert np.isfinite(features).all()
    return features


def blend_features(pool, row, bank, query):
    bm25 = {d: 1 / (i + 1) ** 0.5 for i, d in enumerate(row["bm25"])}
    dense = {d: 1 / (i + 1) ** 0.5 for i, d in enumerate(row["qwen_dense"])}
    order = [
        np.arange(1, len(pool) + 1, dtype=np.float32) ** -0.5,
        [bm25.get(d, 0.0) for d in pool],
        [dense.get(d, 0.0) for d in pool],
        bank[pool] @ query,
    ]
    return np.column_stack(order).astype(np.float16)


def pack(work, cache, out, previous, old_cache, splits=SPLITS, verify_legacy=True, method_names=None):
    features = full_features(cache, old_cache)
    plan = read_jsonl(out / "all_pair_plan.jsonl")
    pairs_by_id = {}
    offset = 0
    for row in plan:
        pairs_by_id[row["id"]] = {doc: offset + k for k, doc in enumerate(row["docs"])}
        offset += len(row["docs"])
    assert offset == len(features)
    bank = doc_vectors(cache).astype(np.float32)
    model_inputs = {"features": features}
    real = {}
    for split in splits:
        runs = read_jsonl(out / f"{split}.lit.retrieval.jsonl")
        with np.load(cache / f"{split}.qwen.npz") as z:
            query = z["vectors"].astype(np.float32)
        labels = read_jsonl(work / f"{split}.labels.jsonl") if split != "dev" else None
        golds = [set(label["gold"]) for _, label in align(runs, labels)] if labels else [None] * len(runs)
        old_compare = None
        if verify_legacy and split != "train":
            old_compare = read_jsonl(previous / f"{split}.candidates.jsonl")
        output = [{"id": r["id"], "methods": {}} for r in runs]
        for method in method_names or methods(out):
            pools, choices, extra, hits, sizes, positive = [], [], [], [], [], []
            complete_queries = 0
            for i, (r, label) in enumerate(zip(runs, golds, strict=True)):
                candidate = r["variants"][method]
                pool = candidate["pool"]
                lookup = pairs_by_id[r["id"]]
                index = [lookup[doc] for doc in pool]
                sets, fixed = frozen_slot(pool, candidate["sets"], features[index, -1])
                if method == "legacy" and old_compare is not None:
                    assert r["id"] == old_compare[i]["id"] and sets == old_compare[i]["sets"]
                output[i]["methods"][method] = {"pool": pool, "sets": sets, "frozen": fixed}
                locations = {d: j for j, d in enumerate(pool)}
                pools.append(index)
                choices.append([[locations[d] for d in group] for group in sets])
                extra.append(blend_features(pool, r, bank, query[i]))
                if label is not None:
                    sizes.append(len(label))
                    hits.append([len(label.intersection(group)) for group in sets])
                    positive.append([d in label for d in pool])
                    complete_queries += candidate_status(label, pool, sets)[1]
            prefix = f"{split}.{method}"
            for name, values in (("pool", pools), ("choices", choices)):
                model_inputs[f"{prefix}.{name}"] = np.asarray(values, dtype=np.int32)
            model_inputs[f"{prefix}.extra"] = np.asarray(extra, dtype=np.float16)
            if label is not None:
                model_inputs[f"{prefix}.hits"] = np.asarray(hits, dtype=np.int8)
                model_inputs[f"{prefix}.positive"] = np.asarray(positive, dtype=bool)
                model_inputs[f"{prefix}.size"] = np.asarray(sizes, dtype=np.int8)
                summary = model_inputs[f"{prefix}.hits"]
                real[prefix] = {"queries": len(runs), "complete_proposal_queries": complete_queries,
                                "informative_list_queries": int((summary.min(1) < summary.max(1)).sum()),
                                "complete_proposals": int((summary == np.asarray(sizes)[:, None]).sum())}
        write_jsonl(out / f"{split}.lit.candidates.jsonl", output)
    write_npz(cache / "listwise_features.npz", **model_inputs)
    write_json(out / "listwise_supervision.json", real)
    print(real, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "pack"))
    p.add_argument("work", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("old_cache", type=Path)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--reuse-plan", default="feature_plan.jsonl")
    p.add_argument("--verify-legacy", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.work, a.cache, a.out, a.previous, splits=a.splits, method_names=a.methods,
                reuse_plan=a.reuse_plan)
    else:
        pack(a.work, a.cache, a.out, a.previous, a.old_cache, splits=a.splits,
             verify_legacy=a.verify_legacy, method_names=a.methods)
