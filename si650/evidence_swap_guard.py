"""Check whether a conservative subset of proposed changes helps answering."""

import argparse
from pathlib import Path

import numpy as np

from .adapt_reader import METRICS as ANSWER
from .aggregate import paired_interval
from .chain_experiment import METRICS as RETRIEVAL, scores_for
from .chain_model import METHOD
from .data import read_json, read_jsonl, write_json
from .experiment import align, summarize
from .frontier_grade import predictions
from .iterative_qwen import load_scores
from .reader import score
from .settings import SEEDS


MODES = ("prior", "every_swap", "one_swap", "keep_top", "keep_top_two", "one_swap_keep_top")


def choices(before, after, candidates, scores):
    core = [set(s["set"]) for s in before]
    proposed = [set(s["set"]) for s in after]
    retained_one, retained_two = [], []
    for old, updated, row, values in zip(core, proposed, candidates, scores, strict=True):
        rank = dict(zip(row["methods"][METHOD]["pool"], values, strict=True))
        highest = sorted(old, key=lambda d: (-rank[d], d))[:2]
        retained_one.append(highest[0] in updated)
        retained_two.append(set(highest).issubset(updated))
    one = np.asarray([len(o & u) >= 4 for o,u in zip(core, proposed, strict=True)])
    top = np.asarray(retained_one)
    return {"prior": np.zeros(len(core),dtype=bool), "every_swap": np.ones(len(core),dtype=bool),
            "one_swap": one, "keep_top": top, "keep_top_two": np.asarray(retained_two),
            "one_swap_keep_top": one & top}


def evaluate(work, prior, outcome, answers, reference_answers, out, lock, split):
    labels = read_jsonl(work / f"{split}.labels.jsonl")
    records = read_jsonl(prior / f"{split}.lit.candidates.jsonl")
    align(labels, records)
    cross = load_scores(prior / "qwen" / split, records)
    selected_mode = read_json(outcome.parent/"outcome_lock.json")["chosen"]
    options = MODES if split == "tune" else ("prior", read_json(lock)["chosen"])
    retrieval = {m:[] for m in options}
    masks = None
    for seed in SEEDS:
        base = read_jsonl(prior / f"{split}.second_100.{seed}.jsonl")
        new = read_jsonl(outcome / f"{split}.{selected_mode}.{seed}.jsonl")
        align(labels, base)
        align(labels, new)
        bits = choices(base, new, records, cross)
        a,b = [scores_for(labels,[r["set"] for r in records]) for records in (base,new)]
        for mode in options:
            retrieval[mode].append(np.where(bits[mode][:,None],b,a))
        if masks is None:
            masks = bits

    if split == "tune":
        mapping = read_jsonl(answers / "mapping.jsonl")
        index = np.asarray([r["prior_idx"] for r in mapping])
        resolved = [labels[i] for i in index]
        if any(a["id"]!=m["id"] for a,m in zip(resolved,mapping,strict=True)):
            raise ValueError("Reader sample mapping does not match calibration labels")
        raw = [[r[i]["answer"] for i in range(len(mapping))]
               for r in (predictions(reference_answers / "generations/short"),
                         predictions(answers / "generations/short"))]
    else:
        index = np.arange(len(labels))
        resolved = labels
        raw = [[r["answer"] for _,r in align(labels,read_jsonl(folder / "selected.predictions.jsonl"))]
               for folder in (reference_answers,answers)]
    before, after = [np.asarray([score(t,[l["answer"], *l["aliases"]])
                                 for t,l in zip(answers_read,resolved,strict=True)]) for answers_read in raw]
    report = {}
    all_rows = np.ones(len(resolved),dtype=bool)
    for name in options:
        used = masks[name][index]
        values = np.where(used[:,None], after,before)
        report[name] = {"retrieval": summarize(np.mean(retrieval[name],axis=0),labels,RETRIEVAL),
                        "answers": summarize(values,resolved,ANSWER),
                        "comparison": paired_interval(values-before,resolved,all_rows,ANSWER)}
    if split == "tune":
        incumbent = report["prior"]["retrieval"]["all"]
        allowed = [name for name,x in report.items() if
                   all(x["retrieval"]["all"][m] >= incumbent[m] for m in ("complete","recall")) and
                   x["comparison"]["f1"]["delta"] >= .005 and x["comparison"]["f1"]["ci95"][0] > 0]
        advance = max(allowed,key=lambda m: report[m]["answers"]["all"]["f1"]) if allowed else "prior"
        write_json(lock,{"chosen":advance,"criteria":"calibration F1 gain at least 0.5 points with positive paired interval and no retrieval loss"})
    else:
        advance = options[-1]
    write_json(out,{"systems":report,"chosen":advance})
    print(advance,{n:round(v["answers"]["all"]["f1"]*100,4) for n,v in report.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","prior","outcome","answers","reference_answers","out","lock"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--split",default="tune")
    t=cli.parse_args()
    evaluate(t.work,t.prior,t.outcome,t.answers,t.reference_answers,t.out,t.lock,t.split)
