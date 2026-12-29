# Findings, Dec 29 2026 (from runs in runs/index.jsonl)

1. A heuristic timeout detector with the classic planner already matches the oracle
   (perfect knowledge of faults) on every single-fault type, normal and hard mode.
2. The only gap was two faults at once, and all of it came from one pair, a dead arm next to
   a stalling arm: at a 4x timeout the heuristic calls the stalling arm dead too.
3. Raising the timeout to 5x to 8x closes that gap: mixed-fault makespan 27.8 s vs oracle 27.7 s,
   dead-arm makespan 26.7 s vs 26.7 s (sweep run).
4. Four small learned detectors (logreg, forest, boosted trees, MLP) did no better than the
   heuristic, and slightly worse on slow and stalling arms.
5. So in this simulator there is no headroom left for a learned or LLM detector: even a perfect
   one gains about 0.1 s. LLM detectors were not run (no endpoint configured, and the oracle
   ceiling makes the result predictable).

Caveats: the scene camera gives clean evidence; detector validation split is random over rows
from the same episodes, so val accuracy is optimistic.
