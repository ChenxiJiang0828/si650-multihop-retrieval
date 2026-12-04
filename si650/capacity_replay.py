"""Replay the larger reader on the exact evidence in the frozen joint study."""

import argparse
from pathlib import Path

from .adapt_reader import grade
from .data import read_jsonl, write_jsonl
from .experiment import align
from .literature_reader import shard_outputs


def assemble(work, earlier, adaptation, joint, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    mapping = align(read_jsonl(joint / "mapping.jsonl"), labels)
    cached = read_jsonl(earlier / "flan/reader.inputs.jsonl")
    new = read_jsonl(joint / "reader.inputs.jsonl")
    adapted = shard_outputs(adaptation / "official/adapted")
    adapted_repair = shard_outputs(joint / "adapted")
    prompts, previous_answers = [], []
    for i, (row, _) in enumerate(mapping):
        old_index, new_index = row["original"], row["repaired"]
        if new_index is None:
            item, prediction = cached[old_index], adapted[old_index]
            expected = old_index
        else:
            item, prediction = new[new_index], adapted_repair[new_index]
            expected = new_index
        if item["idx"] != expected:
            raise ValueError(f"Evidence cache index differs for {row['id']}")
        prompts.append({**item, "idx": i})
        previous_answers.append({"idx": i, "answer": prediction})
    write_jsonl(output / "reader.inputs.jsonl", prompts)
    write_jsonl(output / "reference/reader.predictions.00.jsonl", previous_answers)


def compare(work, output):
    labels = read_jsonl(work / "dev.labels.jsonl")
    prompts = read_jsonl(output / "reader.inputs.jsonl")
    indices = range(len(labels))
    grade(labels, prompts, {"original": (output/"reference", indices), "qwen4b": (output, indices)},
          output / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "grade"))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--adaptation", type=Path)
    parser.add_argument("--joint", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        assemble(args.work, args.earlier, args.adaptation, args.joint, args.output)
    else:
        compare(args.work, args.output)
