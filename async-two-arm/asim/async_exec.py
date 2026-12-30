"""Run a chunking policy with a separate inference stream per arm.

Each arm asks the policy for a new chunk every `exec_every` control steps.
Its answer arrives `delay` steps later (plus optional jitter). Until then the
arm keeps playing its previous chunk, indexed by absolute time (naive async:
actions whose time has passed are skipped). So with different delays the two
arms act on observations of different ages, which is the desynchronization
this study measures.

mode "independent": each arm switches chunks as soon as its own answer lands.
mode "aligned": both arms switch together, when the slower arm's answer lands,
                so they always act on the same observation (a sync barrier).

stretch=True: an arm that would run out of actions before its next chunk lands
plays its remaining actions more slowly (interpolating between them), so it
keeps moving along the plan instead of freezing at the last action.
"""
import numpy as np
from .env import reset, state_vector

LEFT, RIGHT = slice(0, 8), slice(8, 16)


def run(env, policy, seed, d_left, d_right, exec_every=10, jitter=0, mode="independent",
        T=400, rng=None, use_phase=False, stretch=False):
    rng = rng or np.random.default_rng(seed + 777)
    ts = reset(env, seed); ph = env.physics
    obs = lambda t: np.concatenate([state_vector(ts, ph), [t / 400.0]]) if use_phase else state_vector(ts, ph)
    c0 = policy.chunk(obs(0))
    active = {"L": (0, c0), "R": (0, c0)}          # arm -> (obs time, chunk)
    pending = []                                   # (arrive_t, arm, obs_t, chunk)
    best, first4 = 0, None
    pos = {}
    for t in range(T):
        if t > 0 and t % exec_every == 0:
            ch = policy.chunk(obs(t))              # same model, observation taken now
            dl = max(0, d_left + (rng.integers(-jitter, jitter + 1) if jitter else 0))
            dr = max(0, d_right + (rng.integers(-jitter, jitter + 1) if jitter else 0))
            if mode == "aligned":
                dl = dr = max(dl, dr)
            pending += [(t + dl, "L", t, ch), (t + dr, "R", t, ch)]
        for p in [p for p in pending if p[0] <= t]:
            if p[2] > active[p[1]][0]:             # never replace with an older observation
                active[p[1]] = (p[2], p[3])
            pending.remove(p)
        a = np.empty(16)
        for arm, sl in (("L", LEFT), ("R", RIGHT)):
            t0, ch = active[arm]
            if not stretch:
                a[sl] = ch[min(t - t0, len(ch) - 1), sl]
                continue
            # playback position for this chunk, advanced at a rate that stretches
            # the remaining actions over the time until the next chunk should land
            if pos.get(arm, (None,))[0] != t0:
                pos[arm] = (t0, float(min(t - t0, len(ch) - 1)))
            arrivals = [p[0] for p in pending if p[1] == arm]
            wait = (min(arrivals) - t) if arrivals else (exec_every - (t % exec_every)) + (d_left if arm == "L" else d_right)
            left_actions = (len(ch) - 1) - pos[arm][1]
            rate = 1.0 if wait <= 0 else min(1.0, max(0.0, left_actions / wait))
            i = pos[arm][1]
            lo = int(np.floor(i)); hi = min(lo + 1, len(ch) - 1); f = i - lo
            act = (1 - f) * ch[lo, sl] + f * ch[hi, sl]
            q = act[3:7]; act[3:7] = q / np.linalg.norm(q)
            a[sl] = act
            pos[arm] = (t0, min(len(ch) - 1, i + rate))
        ts = env.step(a)
        r = ts.reward or 0
        if r > best:
            best = r
        if r == 4 and first4 is None:
            first4 = t
    return {"success": int(best == 4), "max_stage": int(best), "t_success": first4}
