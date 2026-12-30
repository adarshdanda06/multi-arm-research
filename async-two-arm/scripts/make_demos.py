"""Roll out the scripted expert with small noise and keep only successful handovers."""
import argparse, json, os
import numpy as np
from common import new_run, runs_index_add
from asim.env import make_env, reset, mocap, state_vector
from asim.scripted import HandoverExpert, InsertionExpert

p = argparse.ArgumentParser()
p.add_argument("--tries", type=int, default=400)
p.add_argument("--task", default="transfer", choices=["transfer", "insertion"])
p.add_argument("--noise", type=float, default=0.01)
p.add_argument("--seed_offset", type=int, default=10000)   # test seeds are 0..999
args = p.parse_args()
run_id, path = new_run("demos", vars(args))
env = make_env(args.task)
S, A, E = [], [], []
kept = 0
for k in range(args.tries):
    seed = args.seed_offset + k
    ts = reset(env, seed); ph = env.physics
    L, R = mocap(ph)
    if args.task == "transfer":
        box = ph.named.data.qpos["red_box_joint"][:3].copy()
        ex0 = HandoverExpert(L, R, box, noise=args.noise, rng=np.random.default_rng(seed))
        ex = lambda t: ex0(t)
    else:
        es = ph.data.qpos[16:].copy()
        ex0 = InsertionExpert(L, R, es[0:3], es[7:10], noise=args.noise, rng=np.random.default_rng(seed), grasp_dz=-0.04)
        ex = lambda t: ex0(t, ph)
    ss, aa, best = [], [], 0
    for t in range(400):
        a = ex(t)
        ss.append(np.concatenate([state_vector(ts, ph), [t / 400.0]])); aa.append(a)
        ts = env.step(a); best = max(best, ts.reward or 0)
    if best == 4:
        S.append(np.array(ss)); A.append(np.array(aa)); E.append(seed); kept += 1
np.savez_compressed(os.path.join(path, "demos.npz"), S=np.array(S, dtype=np.float32), A=np.array(A, dtype=np.float32), seeds=np.array(E))
json.dump({"tries": args.tries, "kept": kept}, open(os.path.join(path, "summary.json"), "w"))
runs_index_add({"run_id": run_id, "kind": "demos", "tries": args.tries, "kept": kept})
print(run_id, "kept", kept, "of", args.tries)
