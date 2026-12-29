# Hybrid multi-arm coordinator (go/no-go study)

Question: when an arm fails without saying so, does a small learned (or LLM)
failure detector in front of a classic planner beat a hand-tuned detector?

Everything runs on a CPU in seconds. No GPU needed for this stage.

## Layout
- `armsim/world.py`  row of arms passing boxes; hidden faults: dead, slow, reach_loss,
  dropper, comm_loss, stall, plus "mixed" (two faults at once) and `--hard` (milder faults)
- `armsim/planner.py`  classic coordinator: shortest-time routing plus greedy assignment
- `armsim/detectors.py`  oracle, no detection, hand-tuned heuristic, scikit-learn models, LLM
- `armsim/latency.py`  inference time charged to the sim clock (tokens -> ms)
- `armsim/llm.py`  OpenAI-compatible client for hosted or local models (configs/models.json)
- `scripts/gen_data.py`  labeled snapshots plus prompt/answer pairs for LoRA fine-tuning
- `scripts/train_detectors.py`  logistic regression, random forest, boosted trees, MLP
- `scripts/run_experiments.py`  full comparison, writes summary.csv and macros.tex
- `scripts/sweep_timeout.py`  heuristic timeout sweep
- `runs/`  one folder per run (config, environment, every episode); `runs/index.jsonl` lists them

## Reproduce
    pip install numpy scikit-learn
    cd scripts
    python gen_data.py --episodes 480
    python train_detectors.py --data_run <gendata run id>
    python run_experiments.py --seeds 20 --arms 3 4 6 --train_run <train run id> [--hard]
    python sweep_timeout.py

## Result so far (Dec 28-29, 2026)
See results/FINDINGS.md.
