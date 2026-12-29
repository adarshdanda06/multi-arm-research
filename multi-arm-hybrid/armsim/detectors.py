"""Failure detectors that sit in front of the classic planner.

Each returns (belief, in_tokens, out_tokens). belief maps arm -> fault kind.
Only the oracle looks at hidden state.
"""
import json
import re
from .features import arm_stats, feature_matrix, log_as_text
from .world import FAULT_KINDS


class Oracle:
    name = "oracle"
    def __call__(self, world):
        return world.true_belief(), 0, 0


class NoDetect:
    name = "no_detect"
    def __call__(self, world):
        return {a: "healthy" for a in range(world.n_arms)}, 0, 0


class Heuristic:
    """Hand-tuned rules, the strong classical baseline. A timeout rule like
    this is the robotics cousin of heartbeat failure detectors in
    distributed systems (e.g. the phi accrual detector)."""
    name = "heuristic"
    def __init__(self, dead_ratio=4.0, slow_ratio=2.0, min_events=2):
        self.dead_ratio, self.slow_ratio, self.k = dead_ratio, slow_ratio, min_events

    def __call__(self, world):
        out = {}
        for a in range(world.n_arms):
            s = arm_stats(world, a)
            if s["pending_box_arrived"] or s["n_acks"] >= 1:
                out[a] = "comm_loss"
            elif s["pending_ratio"] > self.dead_ratio or s["cancels_since_done"] >= 1:
                out[a] = "dead"
            elif s["n_silent"] >= self.k:
                out[a] = "dropper"
            elif s["far_fail"] >= self.k and s["near_fail"] == 0:
                out[a] = "reach_loss"
            elif s["n_done"] + s["n_fail"] >= self.k and s["mean_ratio"] > self.slow_ratio:
                out[a] = "slow"
            else:
                out[a] = "healthy"
        return out, 0, 0


class Learned:
    """Any scikit-learn classifier trained on per-arm features."""
    def __init__(self, name, model):
        self.name, self.model = name, model

    def __call__(self, world):
        pred = self.model.predict(feature_matrix(world))
        return {a: str(p) for a, p in enumerate(pred)}, 0, 0


PROMPT = """You watch a team of robot arms. Some arms may be faulty. Possible states:
healthy, dead (stops responding mid-move), slow (moves take about 3x longer),
reach_loss (fails every move that touches its farthest zone, i+2),
dropper (reports done but the camera shows the box did not move),
comm_loss (does the work but its reports never arrive; the camera shows the box moved),
stall (some moves, not all, take about 4x longer).
Judge only from the log. Reply with JSON only, like {"0": "healthy", "1": "dead"}.

LOG:
"""


def parse_belief(text, n_arms):
    m = re.search(r"\{.*\}", text, re.S)
    out = {a: "healthy" for a in range(n_arms)}
    if not m:
        return out, False
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out, False
    for k, v in d.items():
        try:
            a = int(str(k).replace("arm", "").strip())
        except ValueError:
            continue
        if 0 <= a < n_arms and v in FAULT_KINDS:
            out[a] = v
    return out, True


class LLMDetector:
    """Prompts any chat model with the log. Format errors are counted
    separately from wrong judgments (the Alpha paper found format errors
    caused the whole LLM gap)."""
    def __init__(self, name, chat_fn):
        self.name, self.chat_fn = name, chat_fn
        self.format_errors = 0

    def __call__(self, world):
        msgs = [{"role": "user", "content": PROMPT + log_as_text(world)}]
        text, tin, tout = self.chat_fn(msgs)
        belief, ok = parse_belief(text, world.n_arms)
        self.format_errors += (not ok)
        return belief, tin, tout
