"""Sweep the heuristic's 'dead' timeout and record the tradeoff:
low thresholds catch dead arms fast but mistake stalling arms for dead ones."""
import argparse, json, os
import numpy as np
from common import new_run, append_jsonl, runs_index_add
from armsim.runner import make_world, run_episode
from armsim.detectors import Heuristic, Oracle

p = argparse.ArgumentParser()
p.add_argument("--ratios", type=float, nargs="+", default=[2, 3, 4, 5, 6, 8, 12])
p.add_argument("--seeds", type=int, default=20)
p.add_argument("--arms", type=int, nargs="+", default=[3, 4, 6])
p.add_argument("--faults", nargs="+", default=["dead", "stall", "mixed"])
args = p.parse_args()
run_id, path = new_run("sweep", vars(args))
f = os.path.join(path, "episodes.jsonl")
summary = {}
for ratio in args.ratios + ["oracle"]:
    det = Oracle() if ratio == "oracle" else Heuristic(dead_ratio=ratio)
    spans = {}
    for kind in args.faults:
        xs = []
        for hard in (False, True):
            for n in args.arms:
                for s in range(args.seeds):
                    r = run_episode(make_world(n, 30, kind, s, hard), det)
                    append_jsonl(f, {"dead_ratio": ratio, "fault": kind, "hard": hard, "arms": n, "seed": s} | r)
                    xs.append(r["makespan_s"])
        spans[kind] = float(np.mean(xs))
    summary[str(ratio)] = spans
    print(ratio, {k: round(v, 1) for k, v in spans.items()})
json.dump(summary, open(os.path.join(path, "summary.json"), "w"), indent=2)
runs_index_add({"run_id": run_id, "kind": "sweep", "summary": summary})
