"""Grid over left-arm and right-arm inference delays; records every episode."""
import argparse, itertools, json, os
from multiprocessing import Pool
import numpy as np, torch
from common import new_run, append_jsonl, runs_index_add, ROOT

p = argparse.ArgumentParser()
p.add_argument("--policy_run", required=True)
p.add_argument("--delays", type=int, nargs="+", default=[0, 3, 6, 10, 15])
p.add_argument("--seeds", type=int, default=50)
p.add_argument("--modes", nargs="+", default=["independent"])
p.add_argument("--jitter", type=int, default=0)
p.add_argument("--exec_every", type=int, default=10)
p.add_argument("--workers", type=int, default=4)
args = p.parse_args()

def work(job):
    import sys; sys.path.insert(0, ROOT)
    from asim.env import make_env
    from asim.policy import ChunkMLP
    from asim.async_exec import run
    torch.set_num_threads(1)
    shp = json.load(open(os.path.join(ROOT, "runs", args.policy_run, "policy_shape.json")))
    m = ChunkMLP(shp["obs_dim"], shp["act_dim"], shp["horizon"])
    m.load_state_dict(torch.load(os.path.join(ROOT, "runs", args.policy_run, "policy.pt"))); m.eval()
    env = make_env(json.load(open(os.path.join(ROOT, "runs", args.policy_run, "run.json")))["config"].get("task", "transfer"))
    out = []
    for (dl, dr, mode, seed) in job:
        r = run(env, m, seed, dl, dr, exec_every=args.exec_every, jitter=args.jitter, mode=mode, use_phase=shp.get("use_phase", True))
        out.append({"d_left": dl, "d_right": dr, "mode": mode, "seed": seed, "jitter": args.jitter,
                    "exec_every": args.exec_every} | r)
    return out

if __name__ == "__main__":
    run_id, path = new_run("delays", vars(args))
    jobs = [(dl, dr, mode, s) for mode in args.modes for dl, dr in itertools.product(args.delays, args.delays)
            for s in range(args.seeds)]
    chunks = [jobs[i::args.workers * 8] for i in range(args.workers * 8)]
    rows = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(work, chunks):
            for r in res:
                append_jsonl(os.path.join(path, "episodes.jsonl"), r); rows.append(r)
    grid = {}
    for mode in args.modes:
        g = np.zeros((len(args.delays), len(args.delays)))
        for i, dl in enumerate(args.delays):
            for j, dr in enumerate(args.delays):
                xs = [r["success"] for r in rows if r["mode"] == mode and r["d_left"] == dl and r["d_right"] == dr]
                g[i, j] = np.mean(xs)
        grid[mode] = g.tolist()
        print(mode, "rows = left delay, cols = right delay (steps of 20 ms):", args.delays)
        for i, dl in enumerate(args.delays):
            print(f"  L={dl:>2}  " + "  ".join(f"{100*x:5.1f}" for x in g[i]))
    json.dump({"delays": args.delays, "grid": grid}, open(os.path.join(path, "summary.json"), "w"), indent=2)
    runs_index_add({"run_id": run_id, "kind": "delays", "policy_run": args.policy_run, "grid": grid})
    print(run_id)
