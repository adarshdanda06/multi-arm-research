"""Map when action chunks run out: sweep chunk length (one policy per length),
replan interval and a delay shared by both arms. Prediction under naive async
execution: an arm runs out of actions when delay + replan interval > chunk length."""
import argparse, itertools, json, os
from multiprocessing import Pool
import numpy as np, torch
from common import new_run, append_jsonl, runs_index_add, ROOT

p = argparse.ArgumentParser()
p.add_argument("--policy_runs", nargs="+", required=True)
p.add_argument("--delays", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25, 30])
p.add_argument("--exec_every", type=int, nargs="+", default=[5, 10])
p.add_argument("--seeds", type=int, default=50)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--stretch", type=int, nargs="+", default=[0], help="0 = hold last action, 1 = slow playback")
args = p.parse_args()

def load(run):
    from asim.policy import ChunkMLP
    shp = json.load(open(os.path.join(ROOT, "runs", run, "policy_shape.json")))
    cfg = json.load(open(os.path.join(ROOT, "runs", run, "run.json")))["config"]
    m = ChunkMLP(shp["obs_dim"], shp["act_dim"], shp["horizon"])
    m.load_state_dict(torch.load(os.path.join(ROOT, "runs", run, "policy.pt"))); m.eval()
    return m, shp, cfg

def work(job):
    import sys; sys.path.insert(0, ROOT)
    from asim.env import make_env
    from asim.async_exec import run
    torch.set_num_threads(1)
    cache, envs, out = {}, {}, []
    for (pr, e, d, seed, st) in job:
        if pr not in cache:
            cache[pr] = load(pr)
        m, shp, cfg = cache[pr]
        task = cfg.get("task", "transfer")
        if task not in envs:
            envs[task] = make_env(task)
        r = run(envs[task], m, seed, d, d, exec_every=e, use_phase=shp.get("use_phase", False), stretch=bool(st))
        out.append({"policy_run": pr, "task": task, "horizon": shp["horizon"], "train_seed": cfg.get("seed", 0),
                    "exec_every": e, "delay": d, "seed": seed, "stretch": st, "runs_out": int(d + e > shp["horizon"])} | r)
    return out

if __name__ == "__main__":
    run_id, path = new_run("coverage", vars(args))
    jobs = list(itertools.product(args.policy_runs, args.exec_every, args.delays, range(args.seeds), args.stretch))
    chunks = [jobs[i::args.workers * 8] for i in range(args.workers * 8)]
    rows = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(work, chunks):
            for r in res:
                append_jsonl(os.path.join(path, "episodes.jsonl"), r); rows.append(r)
    summ = {}
    for r in rows:
        k = f'{r["task"]}|H{r["horizon"]}|s{r["train_seed"]}|e{r["exec_every"]}|d{r["delay"]}|st{r["stretch"]}'
        summ.setdefault(k, []).append(r["success"])
    summ = {k: float(np.mean(v)) for k, v in sorted(summ.items())}
    json.dump(summ, open(os.path.join(path, "summary.json"), "w"), indent=1)
    runs_index_add({"run_id": run_id, "kind": "coverage", "policy_runs": args.policy_runs})
    print(run_id)
