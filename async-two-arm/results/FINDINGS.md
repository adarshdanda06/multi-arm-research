# Per-arm inference delay in two-arm policies (simulation only), Dec 29 2026

Setup: ALOHA tasks in MuJoCo (gym-aloha, end-effector control): cube handover and peg insertion.
Small action-chunking MLP policies (chunk of 20 actions at 50 Hz) trained on CPU by behavior
cloning from filtered scripted demos (141 handover, 470 insertion). No episode clock in the input.
Each arm has its own inference stream and delay (0 to 15 steps = 0 to 300 ms). "Aligned" makes both
arms switch chunks together, when the slower arm's answer lands. 100 test seeds per cell, so the
standard error is about 5 points.

## Main result: the drops came from chunks running out, not from delay or desync
With a new chunk every 10 steps, a 15-step delay means the arm runs past the end of its 20-action
chunk (10 + 15 > 20) and holds still. That caused every large drop:
- insertion, right delay 15: 0-1% (vs 41% with no delay)
- handover, right delay 15: 20-26% (vs 44%)
With a new chunk every 5 steps (5 + 15 <= 20, so chunks never run out), all cells sit inside noise:
- insertion: 28-36% for every delay pair and both modes
- handover: 36-47% for every delay pair and both modes
So for these policies, up to 300 ms of delay and up to 300 ms of difference between the arms
costs nothing measurable, as long as each arm's chunk covers the delay. This matches the advice in
Kurapati et al. (NeurIPS 2026) to check action coverage against delay first.

An earlier note (handover only, chunk every 10 steps) said the picking arm's delay mattered and that
making arms wait hurt. Both effects were this coverage artifact.

Runs: handover 20261229-194451 (every 10) and 20261229-205623 (every 5);
insertion 20261229-204837 (every 10) and 20261229-205226 (every 5). See runs/index.jsonl.

Caveats: small MLP policies with about 35-45% base success; quasi-static tasks; one training seed.
