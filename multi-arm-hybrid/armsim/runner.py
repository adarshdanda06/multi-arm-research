"""One episode: the world runs on its own clock while the detector thinks.

Every detect_period_ms the coordinator asks the detector for a belief, if no
call is already in flight. The answer only takes effect after its simulated
latency, so a slow model plans on stale information.
"""
import random
from .world import World, Fault, FAULT_KINDS
from .planner import assign


def _fault(kind, rng, hard):
    f = Fault(kind=kind, t_start=rng.uniform(2000, 15000))
    if hard:   # milder faults are harder to tell apart from normal noise
        f.slow_factor = rng.uniform(1.4, 3.0)
        f.drop_p = rng.uniform(0.15, 0.5)
        f.stall_p = rng.uniform(0.2, 0.5)
    return f


def make_world(n_arms, n_boxes, fault_kind, seed, hard=False):
    """fault_kind is one kind, or "mixed" for two different faults on two arms."""
    rng = random.Random(seed * 7919 + 13)
    faults = {}
    if fault_kind == "mixed":
        arms = rng.sample(range(n_arms), 2)
        kinds = rng.sample([k for k in FAULT_KINDS if k != "healthy"], 2)
        for a, k in zip(arms, kinds):
            faults[a] = _fault(k, rng, hard)
    elif fault_kind != "healthy":
        faults[rng.randrange(n_arms)] = _fault(fault_kind, rng, hard)
    return World(n_arms=n_arms, n_boxes=n_boxes, seed=seed, faults=faults)


def run_episode(world, detector, latency_model=None, detect_period_ms=1000,
                t_max_ms=120000, record=None):
    belief = {a: "healthy" for a in range(world.n_arms)}
    pending = None            # (ready_time, belief)
    next_call = 0.0
    calls = tin_sum = tout_sum = 0
    first_correct = None
    while world.t < t_max_ms and not world.finished():
        if pending and world.t >= pending[0]:
            belief = pending[1]
            pending = None
            truth = world.true_belief()
            if first_correct is None and any(v != "healthy" for v in truth.values()) and belief == truth:
                first_correct = world.t
        if pending is None and world.t >= next_call:
            b, tin, tout = detector(world)
            lat = latency_model.ms(tin, tout) if latency_model else 1.0
            pending = (world.t + lat, b)
            calls += 1
            tin_sum += tin
            tout_sum += tout
            next_call = world.t + detect_period_ms
        assign(world, belief)
        world.step()
    truth = world.true_belief()
    faulty = [a for a, k in truth.items() if k != "healthy"]
    onset = min((world.faults[a].t_start for a in faulty), default=None)
    result = {
        "success": int(world.finished()),
        "makespan_s": world.t / 1000.0,
        "delivered_frac": sum(p == g for p, g in zip(world.box_pos, world.box_goal)) / world.n_boxes,
        "final_belief_correct": int(belief == truth),
        "false_alarms": sum(1 for a, k in belief.items() if k != "healthy" and truth[a] == "healthy"),
        "detect_delay_s": (first_correct - onset) / 1000.0 if (first_correct and onset is not None) else None,
        "calls": calls, "in_tokens": tin_sum, "out_tokens": tout_sum,
    }
    if record is not None:
        record["events"] = world.log
    return result
