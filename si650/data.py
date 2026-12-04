"""Construct the shared corpus and isolate query text from evaluation labels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import unicodedata
from zipfile import ZipFile


WORDS = re.compile(r"\b\w+\b", re.UNICODE)
SPLIT_SEED = 650


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def tokens(text):
    return WORDS.findall(unicodedata.normalize("NFKC", text).casefold())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".part")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".part")
    with staging.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    staging.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def document_text(record):
    return f"{record['title']}. {record['text']}" if record["title"] else record["text"]


def connected_groups(labels):
    parent = list(range(len(labels)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, row in enumerate(labels):
        for sid in row["source_ids"]:
            earlier = owner.setdefault(sid, i)
            a, b = root(i), root(earlier)
            parent[max(a, b)] = min(a, b)

    groups = defaultdict(list)
    for i, row in enumerate(labels):
        group_id = labels[root(i)]["id"]
        row["group"] = group_id
        groups[group_id].append(i)
    return list(groups.values())


def train_tune(labels, groups, sizes=(6000, 2029)):
    """Sample an exact-size holdout of whole groups and a stratified fitting cohort."""
    rng = random.Random(SPLIT_SEED)
    groups = list(groups)
    rng.shuffle(groups)
    train_size, tune_size = sizes
    tune = []
    for group in groups:
        if len(tune) + len(group) <= tune_size:
            tune.extend(group)
        if len(tune) == tune_size:
            break
    if len(tune) != tune_size:
        raise ValueError("Could not build an exact-size group-separated tune set")

    held_out = set(tune)
    by_hop = defaultdict(list)
    for i, row in enumerate(labels):
        if i not in held_out:
            by_hop[row["hop"]].append(i)
    proportions = Counter(row["hop"] for row in labels)
    quotas = {h: train_size * n / len(labels) for h, n in proportions.items()}
    sample_sizes = {h: int(quota) for h, quota in quotas.items()}
    remainder = sorted(quotas, key=lambda h: (-(quotas[h] - sample_sizes[h]), h))
    for h in remainder[:train_size - sum(sample_sizes.values())]:
        sample_sizes[h] += 1
    fitting = [i for h in sorted(sample_sizes) for i in rng.sample(by_hop[h], sample_sizes[h])]
    assert not ({labels[i]["group"] for i in fitting} & {labels[i]["group"] for i in tune})
    return sorted(fitting), sorted(tune)


def prepare(archive, work, manifest=None):
    docs = []
    index = {}
    questions = {}
    labels = {}
    question_ids = set()
    occurrence_count = 0
    source_hashes = {}

    with ZipFile(archive) as release:
        for split in ("train", "dev"):
            filename = f"musique_ans_v1.0_{split}.jsonl"
            [member] = [p for p in release.namelist() if Path(p).name == filename and not p.startswith("__MACOSX/")]
            digest = hashlib.sha256()
            questions[split], labels[split] = [], []
            with release.open(member) as stream:
                for line in stream:
                    digest.update(line)
                    row = json.loads(line)
                    qid = row["id"]
                    if qid in question_ids:
                        raise ValueError(f"Repeated question ID {qid}")
                    question_ids.add(qid)
                    paragraphs = {}
                    supports, local_negatives = set(), set()
                    for paragraph in row["paragraphs"]:
                        occurrence_count += 1
                        key = (normalize(paragraph["title"]), normalize(paragraph["paragraph_text"]))
                        if key not in index:
                            index[key] = len(docs)
                            uid = hashlib.sha256(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
                            docs.append({"id": uid, "title": key[0], "text": key[1]})
                        doc = index[key]
                        paragraphs[paragraph["idx"]] = doc
                        (supports if paragraph["is_supporting"] else local_negatives).add(doc)

                    steps = row["question_decomposition"]
                    step_docs = [paragraphs[step["paragraph_support_idx"]] for step in steps]
                    if set(step_docs) != supports or not 2 <= len(supports) <= 4:
                        raise ValueError(f"Inconsistent support annotations in {qid}")
                    questions[split].append({"id": qid, "question": row["question"]})
                    labels[split].append({"id": qid, "gold": sorted(supports), "last": step_docs[-1],
                                          "hop": len(steps), "source_ids": sorted({str(step['id']) for step in steps}),
                                          "local_negatives": sorted(local_negatives - supports),
                                          "answer": row["answer"], "aliases": row["answer_aliases"]})
            source_hashes[filename] = digest.hexdigest()

    train_sources = {sid for row in labels["train"] for sid in row["source_ids"]}
    dev_sources = {sid for row in labels["dev"] for sid in row["source_ids"]}
    assert not (train_sources & dev_sources), "Official train and dev share source IDs"
    groups = connected_groups(labels["train"])
    dev_groups = connected_groups(labels["dev"])
    internal = None
    if manifest is None:
        fitting, tuning = train_tune(labels["train"], groups)
    else:
        published = read_json(manifest)
        positions = {q["id"]: i for i, q in enumerate(questions["train"])}
        fitting = sorted(positions[qid] for qid in published["train"])
        tuning = sorted(positions[qid] for qid in published["tune"])
        if len(set(fitting)) != 6000 or len(fitting) != 6000 or not tuning or len(set(tuning)) != len(tuning):
            raise ValueError("Manifest must provide 6,000 distinct fit IDs and a distinct tune cohort")
        if "holdout" in published:
            internal = sorted(positions[qid] for qid in published["holdout"])
            if not internal or len(internal) != len(set(internal)):
                raise ValueError("Manifest must provide a distinct internal holdout cohort")
        elif len(tuning) != 2029:
            raise ValueError("The checkpoint protocol uses exactly 2,029 tuning questions")
        seen = set()
        for cohort in (fitting, tuning, internal or []):
            current = {labels["train"][i]["group"] for i in cohort}
            if seen & current:
                raise ValueError("Source groups overlap between fitting, tuning, or holdout")
            seen.update(current)

    inventory = {
        "corpus_passages": len(docs), "paragraph_occurrences": occurrence_count,
        "archive_sha256": sha256(archive), "split_sha256": source_hashes,
        "official": {split: dict(Counter(row["hop"] for row in labels[split])) for split in labels},
        "dev_groups": len(dev_groups), "largest_dev_group": max(map(len, dev_groups)),
        "dev_supports": sum(len(row["gold"]) for row in labels["dev"]),
        "tune_manifest": ("official train group assessment" if internal is not None else
                          "checkpoint supplied" if manifest else f"reconstructed seed {SPLIT_SEED}"),
    }
    expected = {"corpus_passages": 101958, "paragraph_occurrences": 447039, "dev_groups": 544}
    if any(inventory[k] != n for k, n in expected.items()):
        raise ValueError(f"Data inventory differs from the checkpoint: {inventory}")

    write_jsonl(work / "corpus.jsonl", docs)
    split_manifest = {}
    roles = [("train", "train", fitting), ("tune", "train", tuning)]
    if internal is None:
        roles.append(("dev", "dev", range(len(labels["dev"]))))
    else:
        roles.extend((("dev", "train", internal), ("official_dev", "dev", range(len(labels["dev"])))))
    for role, source, indices in roles:
        write_jsonl(work / f"{role}.queries.jsonl", (questions[source][i] for i in indices))
        write_jsonl(work / f"{role}.labels.jsonl", (labels[source][i] for i in indices))
        split_manifest[role] = [questions[source][i]["id"] for i in indices]
        inventory[role] = dict(Counter(labels[source][i]["hop"] for i in indices))
    inventory["document_tokens_median"] = statistics.median(len(tokens(document_text(doc))) for doc in docs)
    write_json(work / "manifest.json", split_manifest)
    write_json(work / "inventory.json", inventory)
    print(json.dumps(inventory, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.work, args.manifest)
