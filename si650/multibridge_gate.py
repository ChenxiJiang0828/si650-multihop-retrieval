"""Choose how often to run bridge planning using only predicted hop counts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .chain_experiment import METRICS, scores_for
from .chain_model import ChainScorer
from .data import read_json, read_jsonl, write_json, write_jsonl
from .experiment import align, summarize
from .settings import SEEDS


@torch.inference_mode()
def difficulty(features, fits):
    with np.load(features) as archive:
        q = torch.from_numpy(archive["vectors"]).float()
    forecasts = []
    for seed in SEEDS:
        state = torch.load(fits / str(seed) / "model.pt", map_location="cpu", weights_only=True)
        model = ChainScorer(state["width"], state["query_width"]).eval()
        model.load_state_dict(state["weights"])
        forecasts.append(model.hops(q).softmax(-1)[:, 1:].sum(-1).numpy())
    return np.mean(forecasts, axis=0)


def calibration(work, features, fits, output, old, new, old_name, new_name):
    labels = read_jsonl(work / "tune.labels.jsonl")
    probabilities = difficulty(features, fits)
    if len(probabilities) != len(labels):
        raise ValueError("Question vectors differ from the calibration split")
    vectors = []
    for folder,name in ((old,old_name),(new,new_name)):
        predictions = [[r["set"] for _,r in align(labels,read_jsonl(folder / f"tune.{name}.{s}.jsonl"))]
                       for s in SEEDS]
        vectors.append(np.mean([scores_for(labels,v) for v in predictions],axis=0))
    base, update = vectors
    baseline = summarize(base,labels,METRICS)
    replay = {"every_question": {"threshold": 0.0, "requested": len(labels),
                                 "metrics": summarize(update,labels,METRICS)}}
    for name,quantile in (("three_quarters",.25),("half",.50)):
        threshold = float(np.quantile(probabilities,quantile))
        mask = probabilities >= threshold
        values = np.where(mask[:,None],update,base)
        replay[name] = {"threshold":threshold,"requested":int(mask.sum()),"metrics":summarize(values,labels,METRICS)}
    chosen = "every_question"
    full = replay[chosen]["metrics"]
    def preserves(candidate):
        return all(candidate[h][m]-baseline[h][m] >= .85*max(0.,full[h][m]-baseline[h][m])
                   for h,m in (("all","complete"),("all","recall")))
    for name in ("three_quarters","half"):
        if preserves(replay[name]["metrics"]):
            chosen = name
    write_json(output, {"chosen":chosen,"eligible":replay[chosen]["threshold"],"policies":replay,
                        "calibration_questions":len(labels),
                        "rule":"retain 85% of both overall completeness and recall gains"})
    print(chosen,replay[chosen]["requested"],flush=True)


def manifest(work, features, fits, output, lock):
    rows = read_jsonl(work / "dev.queries.jsonl")
    severity = difficulty(features,fits)
    threshold = read_json(lock)["eligible"]
    write_jsonl(output, ({"id":r["id"]} for r,d in zip(rows,severity,strict=True) if d>=threshold))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibration","manifest"))
    for name in ("work","features","fits","output"):
        p.add_argument(name,type=Path)
    for name in ("old","new","lock"):
        p.add_argument(f"--{name}",type=Path)
    p.add_argument("--old-name")
    p.add_argument("--new-name")
    a=p.parse_args()
    if a.stage=="calibration":
        calibration(a.work,a.features,a.fits,a.output,a.old,a.new,a.old_name,a.new_name)
    else:
        manifest(a.work,a.features,a.fits,a.output,a.lock)
