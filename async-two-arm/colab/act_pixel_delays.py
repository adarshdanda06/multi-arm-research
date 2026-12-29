"""GPU follow-up (run on Colab or Kaggle, not tested in the CPU sandbox):
the same per-arm delay grid, but with LeRobot's pretrained pixel-based ACT
policy on the joint-space ALOHA transfer-cube sim. Simulation only.

Usage: python act_pixel_delays.py --out /content/drive/MyDrive/research-runs --seeds 50
"""
import argparse, itertools, json, os, time, uuid
import numpy as np, torch, gymnasium as gym
import gym_aloha  # noqa: F401  registers the envs
from lerobot.policies.act.modeling_act import ACTPolicy

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--policy", default="lerobot/act_aloha_sim_transfer_cube_human")
p.add_argument("--delays", type=int, nargs="+", default=[0, 5, 10, 15])
p.add_argument("--modes", nargs="+", default=["independent", "aligned"])
p.add_argument("--seeds", type=int, default=50)
p.add_argument("--exec_every", type=int, default=10)
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(args.policy).to(dev).eval()
env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", max_episode_steps=400)
LEFT, RIGHT = slice(0, 7), slice(7, 14)
run_id = time.strftime("%Y%m%d-%H%M%S") + "-actpixel-" + uuid.uuid4().hex[:6]
out = os.path.join(args.out, run_id); os.makedirs(out, exist_ok=True)
json.dump({"run_id": run_id, "config": vars(args), "device": dev, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None},
          open(os.path.join(out, "run.json"), "w"), indent=2)


def to_batch(o):
    img = torch.from_numpy(o["pixels"]["top"]).float().permute(2, 0, 1)[None] / 255.0
    st = torch.from_numpy(o["agent_pos"]).float()[None]
    return {"observation.images.top": img.to(dev), "observation.state": st.to(dev)}


@torch.no_grad()
def chunk(o):
    policy.reset()
    return policy.predict_action_chunk(to_batch(o))[0].cpu().numpy()   # (chunk, 14)


def episode(seed, dl, dr, mode):
    o, _ = env.reset(seed=seed)
    c0 = chunk(o); active = {"L": (0, c0), "R": (0, c0)}; pending = []; best = 0
    if mode == "aligned":
        dl = dr = max(dl, dr)
    for t in range(400):
        if t > 0 and t % args.exec_every == 0:
            ch = chunk(o); pending += [(t + dl, "L", t, ch), (t + dr, "R", t, ch)]
        for q in [q for q in pending if q[0] <= t]:
            if q[2] > active[q[1]][0]:
                active[q[1]] = (q[2], q[3])
            pending.remove(q)
        a = np.empty(14)
        for arm, sl in (("L", LEFT), ("R", RIGHT)):
            t0, ch = active[arm]; a[sl] = ch[min(t - t0, len(ch) - 1), sl]
        o, r, term, trunc, info = env.step(a)
        best = max(best, r)
        if term or trunc:
            break
    return int(best == 4)


with open(os.path.join(out, "episodes.jsonl"), "a") as f:
    for mode in args.modes:
        for dl, dr in itertools.product(args.delays, args.delays):
            for s in range(args.seeds):
                row = {"mode": mode, "d_left": dl, "d_right": dr, "seed": s, "success": episode(s, dl, dr, mode)}
                f.write(json.dumps(row) + "\n"); f.flush()
            print(mode, dl, dr, "done")
print("saved to", out)
