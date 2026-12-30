import argparse, json, os
import numpy as np, torch
from common import new_run, runs_index_add, ROOT
from asim.policy import train

p = argparse.ArgumentParser()
p.add_argument("--demo_run", required=True, nargs="+")
p.add_argument("--horizon", type=int, default=20)
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--obs_noise", type=float, default=0.02)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--use_phase", action="store_true", help="give the policy the episode clock (makes it open-loop)")
args = p.parse_args()
args.task = json.load(open(os.path.join(ROOT, "runs", args.demo_run[0], "run.json")))["config"].get("task", "transfer")
ds = [np.load(os.path.join(ROOT, "runs", r, "demos.npz")) for r in args.demo_run]
d = {"S": np.concatenate([x["S"] for x in ds]), "A": np.concatenate([x["A"] for x in ds])}
run_id, path = new_run("policy", vars(args))
logf = open(os.path.join(path, "train_log.txt"), "w")
def log(s): print(s); logf.write(s + "\n"); logf.flush()
S = d["S"] if args.use_phase else d["S"][:, :, :-1]
m = train(S, d["A"], horizon=args.horizon, epochs=args.epochs, obs_noise=args.obs_noise, seed=args.seed, log=log)
torch.save(m.state_dict(), os.path.join(path, "policy.pt"))
json.dump({"use_phase": args.use_phase, "obs_dim": int(S.shape[2]), "act_dim": int(d["A"].shape[2]), "horizon": args.horizon},
          open(os.path.join(path, "policy_shape.json"), "w"))
runs_index_add({"run_id": run_id, "kind": "policy", "demo_run": args.demo_run})
print(run_id)
