"""Freeze the official-train source components untouched by the preceding fits or evaluations."""

import argparse
from collections import Counter
from pathlib import Path

from .data import connected_groups, read_json, write_json
from .revision_split import source_records


def freeze(archive, old_manifest, revision_manifest, output):
    questions = list(source_records(archive))
    connected_groups(questions)
    groups = {q["id"]: q["group"] for q in questions}
    original, revision = read_json(old_manifest), read_json(revision_manifest)
    used = {groups[q] for manifest in (original, revision) for ids in manifest.values() for q in ids if q in groups}
    reserve = [q for q in questions if q["group"] not in used]
    if not reserve:
        raise ValueError("No unused official-train source components are available")
    receipt = {"train": revision["train"], "tune": revision["tune"],
               "holdout": [q["id"] for q in reserve],
               "reserve": {"questions": len(reserve), "groups": len({q["group"] for q in reserve}),
                           "by_hop": dict(Counter(q["hop"] for q in reserve)),
                           "selection": "all train components absent from every preceding source-group manifest"}}
    write_json(output, receipt)
    print(receipt["reserve"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "old_manifest", "revision_manifest", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    freeze(args.archive, args.old_manifest, args.revision_manifest, args.output)
