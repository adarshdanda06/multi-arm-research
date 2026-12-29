# Multi-arm robot coordination research (simulation only)

Two small studies on coordinating several robot arms. Everything runs in simulation
on a CPU. No real robots.

## Studies
- [`multi-arm-hybrid/`](multi-arm-hybrid/) When an arm fails silently, does a learned or LLM
  failure detector in front of a classic planner beat a hand-tuned one? Finding so far: a
  tuned timeout heuristic already matches an oracle, so there is little headroom.
  See `multi-arm-hybrid/results/FINDINGS.md`.
- [`async-two-arm/`](async-two-arm/) How per-arm inference delay affects a two-arm handover
  policy in MuJoCo (ALOHA transfer-cube). Finding so far: success depends mostly on the
  picking arm's delay, and making the arms wait for each other hurts when only one is slow.
  See `async-two-arm/results/FINDINGS.md`.

Each folder has its own README with setup and commands.

## Not in git
Trained models, demo datasets and fine-tuning data (`*.pkl`, `*.pt`, `*.npz`, `sft.jsonl`)
are left out to keep the repo small. Re-create them with each study's scripts.
