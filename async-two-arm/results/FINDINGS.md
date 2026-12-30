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

## Coverage sweep (Dec 30): when exactly do chunks run out?
Handover, six policies (chunk length 10, 20, 30 actions; two training seeds for 10 and 30, two for 20),
replan every 5 or 10 steps, the same delay on both arms from 0 to 600 ms, 50 test seeds per policy and cell.
Run 20261230-020440-coverage-95e572, figure `figures/coverage.png`.

- When delay + replan interval fits inside the chunk: 41.3% success (2,100 episodes).
- When it does not, so the arm runs out of actions and holds still: 19.2% (2,100 episodes).
- Each drop lines up with the predicted point (dashed lines), e.g. chunk 20, replan 200 ms:
  41% at 200 ms delay, 20% at 300 ms; chunk 30, replan 200 ms: 41% at 400 ms, 23% at 500 ms.
- Inside the covered region there is a smaller, gradual loss at long delays (chunk 20, replan 100 ms:
  48% at 0 ms to 34% at 400 ms), which is the cost of acting on older observations.

## A simple fix: slow playback instead of freezing (Dec 30, preliminary)
When an arm would run out of actions before its next chunk lands, play the remaining actions
more slowly so it keeps moving. Handover, chunk 20, replan every 200 ms, two policies, 100 episodes
per cell (run 20261230-021000-coverage-5d4e02):

  delay (ms)      0    200   300   400   500   600
  hold still     40     37    31    25    19    10
  slow playback  41     37    36    29    23    17

Consistent gain of 4 to 7 points once chunks run out (pooled over 300-600 ms: 21% vs 26%,
about 1.7 standard errors), so promising but not yet conclusive. Needs more seeds and the
insertion task.

Insertion check (run 20261230-021252-coverage-14afdc, 100 episodes per cell, chunk 20, replan 200 ms):

  delay (ms)      0    200   300   400   500   600
  hold still     41     35     1     0     0     0
  slow playback  41     27     0     0     0     0

Slow playback does not help insertion: once the peg arm's chunk runs out, the insertion fails either
way. So the playback fix is handover-only so far.
