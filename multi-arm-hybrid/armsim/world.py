"""A row of arms passing boxes between zones.

Arm i can reach zones i, i+1 and i+2. Boxes start and end only in zones that
at least two arms can reach, so one faulty arm never makes a task impossible.

Faults are hidden. The coordinator sees only what arms report (start, done,
fail) and where boxes are (a scene camera). Its idea of which arm is busy
comes from those reports, not from the true state.
"""
from dataclasses import dataclass, field
import math
import random

FAULT_KINDS = ["healthy", "dead", "slow", "reach_loss", "dropper", "comm_loss", "stall"]


@dataclass
class Fault:
    kind: str = "healthy"
    t_start: float = 0.0        # ms of sim time when the fault begins
    slow_factor: float = 3.0    # "slow": every move takes this many times longer
    drop_p: float = 0.5         # "dropper": chance a move reports done but the box stays
    stall_p: float = 0.4        # "stall": chance a move takes stall_factor times longer
    stall_factor: float = 4.0

    def active(self, t):
        return self.kind != "healthy" and t >= self.t_start


@dataclass
class Action:
    arm: int
    box: int
    src: int
    dst: int
    t_start: float
    expected_ms: float
    t_end: float
    outcome: str  # "move", "fail" or "silent"


@dataclass
class World:
    n_arms: int
    n_boxes: int
    seed: int = 0
    faults: dict = field(default_factory=dict)   # arm -> Fault
    base_ms: float = 1000.0
    tick_ms: float = 100.0

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.n_zones = self.n_arms + 2
        usable = list(range(1, self.n_zones - 1))
        half = len(usable) // 2
        self.box_pos, self.box_goal = [], []
        for _ in range(self.n_boxes):
            s = self.rng.choice(usable[:half])
            g = self.rng.choice(usable[half:])
            if self.rng.random() < 0.5:
                s, g = g, s
            self.box_pos.append(s)
            self.box_goal.append(g)
        self.box_holder = [None] * self.n_boxes   # true physical holder
        self.actions = {}                          # true: arm -> Action
        self.reported = {}                         # coordinator's view: arm -> start event
        self.t = 0.0
        self.log = []
        for a in range(self.n_arms):
            self.faults.setdefault(a, Fault())

    # ---- geometry -------------------------------------------------------
    def reach(self, arm):
        return {arm, arm + 1, arm + 2}

    def _true_reach(self, arm):
        f = self.faults[arm]
        if f.kind == "reach_loss" and f.active(self.t):
            return {arm, arm + 1}
        return self.reach(arm)

    def expected_ms(self, src, dst):
        return self.base_ms * abs(dst - src)

    # ---- what the coordinator may use ------------------------------------
    def busy_as_reported(self, arm):
        return arm in self.reported

    def box_claimed(self, box):
        return any(e["box"] == box for e in self.reported.values())

    # ---- commands --------------------------------------------------------
    def start(self, arm, box, dst):
        if arm in self.reported or self.box_claimed(box):
            return False
        if arm in self.actions or self.box_holder[box] is not None:
            return False       # physically impossible right now; command is ignored
        src = self.box_pos[box]
        if src == dst or src not in self.reach(arm) or dst not in self.reach(arm):
            return False
        f = self.faults[arm]
        on = f.active(self.t)
        exp = self.expected_ms(src, dst)
        dur = exp * self.rng.uniform(0.9, 1.15)
        if on and f.kind == "slow":
            dur *= f.slow_factor
        if on and f.kind == "stall" and self.rng.random() < f.stall_p:
            dur *= f.stall_factor
        outcome = "move"
        if on and f.kind == "dead":
            t_end = math.inf
        else:
            t_end = self.t + dur
            tr = self._true_reach(arm)
            if src not in tr or dst not in tr:
                outcome = "fail"
            elif on and f.kind == "dropper" and self.rng.random() < f.drop_p:
                outcome = "silent"
        self.actions[arm] = Action(arm, box, src, dst, self.t, exp, t_end, outcome)
        self.box_holder[box] = arm
        ev = {"t": self.t, "arm": arm, "ev": "start", "box": box,
              "src": src, "dst": dst, "expected_ms": exp}
        self.log.append(ev)
        self.reported[arm] = ev
        return True

    def cancel(self, arm, reason="cancel"):
        """Coordinator gives up on an arm's current command."""
        if arm not in self.reported:
            return
        ev = self.reported.pop(arm)
        act = self.actions.get(arm)
        if act is not None and act.box == ev["box"]:
            del self.actions[arm]
            self.box_holder[act.box] = None
        self.log.append({"t": self.t, "arm": arm, "ev": reason, "box": ev["box"],
                         "box_zone_now": self.box_pos[ev["box"]]})

    # ---- time ------------------------------------------------------------
    def step(self):
        self.t += self.tick_ms
        for arm, act in list(self.actions.items()):
            f = self.faults[arm]
            if f.kind == "dead" and f.active(self.t):
                act.t_end = math.inf
            if self.t >= act.t_end:
                del self.actions[arm]
                self.box_holder[act.box] = None
                if act.outcome == "move":
                    self.box_pos[act.box] = act.dst
                if f.kind == "comm_loss" and f.active(self.t):
                    continue                      # the work happened, the report is lost
                ev = "fail" if act.outcome == "fail" else "done"
                self.reported.pop(arm, None)
                self.log.append({"t": self.t, "arm": arm, "ev": ev, "box": act.box,
                                 "src": act.src, "dst": act.dst,
                                 "elapsed_ms": self.t - act.t_start,
                                 "expected_ms": act.expected_ms,
                                 "box_zone_after": self.box_pos[act.box]})

    def finished(self):
        return all(p == g for p, g in zip(self.box_pos, self.box_goal))

    def true_belief(self):
        return {a: (f.kind if f.active(self.t) else "healthy") for a, f in self.faults.items()}
