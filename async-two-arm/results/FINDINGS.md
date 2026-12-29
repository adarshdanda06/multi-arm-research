# Per-arm inference delay in a two-arm handover (simulation only), Dec 29 2026

Setup: ALOHA transfer-cube in MuJoCo (gym-aloha, end-effector control). A small action-chunking
MLP policy (chunk 20, new chunk every 10 steps at 50 Hz) was trained on CPU by behavior cloning
from 141 successful scripted handovers. The policy gets no episode clock, so it must react to state.
Each arm has its own inference stream with its own delay. "Aligned" makes both arms switch to new
chunks together, when the slower arm's answer lands.

Handover success, 100 test seeds per cell (rows: left delay, cols: right delay, in 20 ms steps).
Standard error is about 5 points per cell.

Independent streams
          R=0   R=5   R=10  R=15
  L=0     44    40    40    23
  L=5     53    45    39    23
  L=10    45    44    38    20
  L=15    42    48    40    26

Aligned (arms wait for each other)
          R=0   R=5   R=10  R=15
  L=0     44    45    38    26
  L=5     45    45    38    26
  L=10    38    38    38    26
  L=15    26    26    26    26

What it shows
1. Success depends almost entirely on the right arm's delay, the arm that picks up the cube.
   Delay on the receiving left arm barely matters.
2. No extra penalty from the arms being out of sync: L=0,R=15 (23) vs L=15,R=15 (26).
3. Making the arms wait for each other hurts when only one arm is slow:
   L=15,R=0 drops from 42 (independent) to 26 (aligned).

Caveats: one task, one small policy, one training seed; the handover meeting point is fixed, so
the receiving arm needs little feedback. A tightly coupled task (ALOHA insertion) is the next test.
