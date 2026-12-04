"""Select the revision's fitting, calibration, and assessment groups using metadata only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from zipfile import ZipFile

from .data import connected_groups, write_json


SEED = 1124
TARGETS = {"assessment": (1320, 760, 320), "tune": (1050, 520, 190), "fit": (4050, 1400, 550)}


def source_records(archive):
    with ZipFile(archive) as release, release.open("data/musique_ans_v1.0_train.jsonl") as source:
        for line in source:
            row = json.loads(line)
            steps = row["question_decomposition"]
            yield {"id": row["id"], "hop": len(steps), "source_ids": [str(s["id"]) for s in steps]}


def choose_groups(eligible, target, seed):
    """Search group assignments without using questions, evidence, or run scores."""
    rng = random.Random(seed)
    target = tuple(target)
    best = None

    def objective(counts):
        coverage = sum(((n - t) / t) ** 2 for n, t in zip(counts[:3], target, strict=True))
        return coverage + 0.12 * (max(0, 8 - counts[3]) / 8) ** 2

    for _ in range(100):
        ordered = list(eligible)
        rng.shuffle(ordered)
        # Consider 4-hop-bearing groups first so 2/3-hop-only components fill remaining capacity.
        ordered.sort(key=lambda item: item[1][2] == 0)
        counts, chosen = (0, 0, 0, 0), []
        for ids, sizes in ordered:
            candidate = tuple(a + b for a, b in zip(counts, sizes, strict=True))
            if objective(candidate) < objective(counts):
                counts = candidate
                chosen.append(ids)
        key = (objective(counts), -counts[3])
        if best is None or key < best[0]:
            best = (key, chosen)
    return best[1]


def make_split(archive, out):
    records = list(source_records(archive))
    components = connected_groups(records)
    sizes = []
    for indexes in components:
        counts = Counter(records[idx]["hop"] for idx in indexes)
        sizes.append((tuple(indexes), (counts[2], counts[3], counts[4], int(counts[4] > 0))))
    largest = max(sizes, key=lambda item: len(item[0]))[0]
    remaining = [item for item in sizes if item[0] != largest]
    assessment = choose_groups(remaining, TARGETS["assessment"], SEED)
    reserved = set(assessment)
    tune = choose_groups([item for item in remaining if item[0] not in reserved], TARGETS["tune"], SEED + 1)
    reserved.update(tune)
    untouched_for_fit = [i for group, _ in sizes if group not in reserved for i in group]
    rng = random.Random(SEED + 2)
    fit_ids = []
    for hop, quota in zip((2, 3, 4), TARGETS["fit"], strict=True):
        fit_ids.extend(rng.sample([i for i in untouched_for_fit if records[i]["hop"] == hop], quota))

    roles = {"train": sorted(fit_ids), "tune": sorted(i for group in tune for i in group),
             "holdout": sorted(i for group in assessment for i in group)}
    membership = {k: {records[i]["group"] for i in ids} for k, ids in roles.items()}
    assert not (membership["train"] & membership["tune"] or membership["train"] & membership["holdout"]
                or membership["tune"] & membership["holdout"])
    metadata = {}
    for name, indices in roles.items():
        metadata[name] = {str(h): {"questions": sum(records[i]["hop"] == h for i in indices),
                                  "groups": len({records[i]["group"] for i in indices if records[i]["hop"] == h})}
                          for h in (2, 3, 4)}
    write_json(out, {**{k: [records[i]["id"] for i in ids] for k, ids in roles.items()},
                     "seed": SEED, "source_group_policy": "fit the largest official-train component; keep groups intact",
                     "cohorts": metadata, "targets": TARGETS})
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    make_split(args.archive, args.manifest)
