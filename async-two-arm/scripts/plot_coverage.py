"""Figure: handover success vs delay, one panel per chunk length; dashed line marks
where delay + replan interval passes the chunk length (the chunk runs out)."""
import argparse, collections, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT

p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--out", default="figures/coverage.png")
a = p.parse_args()
rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", a.run, "episodes.jsonl"))]
g = collections.defaultdict(list)
for r in rows:
    g[(r["horizon"], r["exec_every"], r["delay"])].append(r["success"])
Hs = sorted({r["horizon"] for r in rows}); Es = sorted({r["exec_every"] for r in rows}); Ds = sorted({r["delay"] for r in rows})
fig, axes = plt.subplots(1, len(Hs), figsize=(4 * len(Hs), 3.2), sharey=True)
for ax, H in zip(axes, Hs):
    for e, c in zip(Es, ["tab:blue", "tab:orange", "tab:green"]):
        m = np.array([np.mean(g[(H, e, d)]) for d in Ds]); n = np.array([len(g[(H, e, d)]) for d in Ds])
        se = np.sqrt(m * (1 - m) / n)
        ms = [20 * d for d in Ds]
        ax.errorbar(ms, 100 * m, yerr=100 * se, color=c, marker="o", capsize=2, label=f"replan every {20*e} ms")
        ax.axvline(20 * (H - e), color=c, ls="--", lw=1)
    ax.set_title(f"chunk = {H} actions ({20*H} ms)"); ax.set_xlabel("inference delay, both arms (ms)")
axes[0].set_ylabel("handover success (%)"); axes[0].legend(fontsize=8)
plt.tight_layout(); os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
plt.savefig(os.path.join(ROOT, a.out), dpi=150); print("saved", a.out)
