"""Make labeled snapshots for training detectors.

Writes two files in a new run folder:
- features.npz: per-arm feature rows with true labels (for scikit-learn models)
- sft.jsonl: prompt -> JSON answer pairs (for LoRA fine-tuning a small LLM)

Snapshots come from episodes driven by the heuristic coordinator, so the
logs look like what a deployed detector would see.
"""
import argparse, json, os, random
import numpy as np
from common import new_run, runs_index_add
from armsim.runner import make_world
from armsim.world import FAULT_KINDS
from armsim.detectors import Heuristic, PROMPT
from armsim.features import feature_matrix, log_as_text
from armsim.planner import assign

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=400)
p.add_argument("--arms", type=int, nargs="+", default=[3, 4, 5])
p.add_argument("--boxes", type=int, default=30)
p.add_argument("--hard", action="store_true")
p.add_argument("--snap_every_ms", type=float, default=3000)
p.add_argument("--seed_offset", type=int, default=100000)  # keep train seeds apart from test seeds
args = p.parse_args()

run_id, path = new_run("gendata", vars(args))
X, y, sft = [], [], []
rng = random.Random(0)
det = Heuristic()
for ep in range(args.episodes):
    n = rng.choice(args.arms)
    kinds = FAULT_KINDS + ["mixed"]
    kind = kinds[ep % len(kinds)]
    w = make_world(n, args.boxes, kind, seed=args.seed_offset + ep, hard=args.hard or ep % 2 == 1)
    belief = {a: "healthy" for a in range(n)}
    next_snap = args.snap_every_ms
    while w.t < 90000 and not w.finished():
        if w.t >= next_snap:
            truth = w.true_belief()
            X.append(feature_matrix(w)); y += [truth[a] for a in range(n)]
            sft.append({"prompt": PROMPT + log_as_text(w),
                        "answer": json.dumps({str(a): truth[a] for a in range(n)})})
            next_snap += args.snap_every_ms
            belief, _, _ = det(w)
        assign(w, belief)
        w.step()
X = np.vstack(X); y = np.array(y)
np.savez(os.path.join(path, "features.npz"), X=X, y=y)
with open(os.path.join(path, "sft.jsonl"), "w") as f:
    for r in sft:
        f.write(json.dumps(r) + "\n")
counts = {k: int((y == k).sum()) for k in FAULT_KINDS}
json.dump({"rows": int(len(y)), "snapshots": len(sft), "label_counts": counts},
          open(os.path.join(path, "summary.json"), "w"), indent=2)
runs_index_add({"run_id": run_id, "kind": "gendata", "rows": int(len(y)), "snapshots": len(sft)})
print(run_id, len(y), "rows", len(sft), "snapshots", counts)
