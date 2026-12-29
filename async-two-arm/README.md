# Per-arm inference delay in two-arm robot policies (simulation only)

Everything here runs in MuJoCo on a CPU. No real robots.

- `asim/env.py` ALOHA transfer-cube, end-effector control, rendering off
- `asim/scripted.py` scripted handover expert (grasp offsets retuned for MuJoCo 3.8)
- `asim/policy.py` small action-chunking MLP, behavior cloning on CPU
- `asim/async_exec.py` one inference stream per arm, independent or aligned
- `scripts/make_demos.py`, `scripts/train_policy.py`, `scripts/eval_delays.py`
- `colab/` GPU follow-up with LeRobot's pretrained pixel ACT; saves runs to Google Drive (not yet run)
- `runs/` every run's config, environment and per-episode results; `runs/index.jsonl` lists them

Setup: Python 3.11, `pip install lerobot gym-aloha` (pulls mujoco, dm_control, torch).

    cd scripts
    python make_demos.py --tries 400
    python train_policy.py --demo_run <demos run> --epochs 80
    python eval_delays.py --policy_run <policy run> --seeds 100 --delays 0 5 10 15 --modes independent aligned

Results: results/FINDINGS.md
