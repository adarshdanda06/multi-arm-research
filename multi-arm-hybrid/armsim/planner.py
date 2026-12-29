"""Classic coordinator: shortest-time routing plus greedy assignment.

It trusts whatever belief it is given about each arm, so all the
intelligence about failures lives in the detector in front of it.
"""
import heapq
import math
from .features import arm_stats

SLOW_COST = 3.0
DROP_COST = 2.0


def _penalty(world, arm, kind, cache):
    """How much worse a faulty arm is, estimated only from what was observed."""
    if kind not in ("slow", "stall", "dropper", "comm_loss"):
        return 1.0
    if arm not in cache:
        st = arm_stats(world, arm)
        if kind in ("slow", "stall"):
            cache[arm] = max(1.0, st["mean_ratio"]) if st["n_done"] + st["n_fail"] else SLOW_COST
        elif kind == "dropper":
            cache[arm] = 1.0 / max(0.2, 1.0 - st["silent_rate"]) if st["n_done"] else DROP_COST
        else:
            cache[arm] = 1.5
    return cache[arm]


def edge_cost(world, arm, a, c, kind, cache=None):
    if kind == "dead":
        return math.inf
    if kind == "reach_loss" and (a == arm + 2 or c == arm + 2):
        return math.inf
    cost = world.expected_ms(a, c)
    return cost * _penalty(world, arm, kind, cache if cache is not None else {})


def dist_to_goal(world, belief, goal, cache):
    """Backward Dijkstra over zones, cheapest arm for each zone pair."""
    best = {}
    for arm in range(world.n_arms):
        r = sorted(world.reach(arm))
        for a in r:
            for c in r:
                if a != c:
                    w = edge_cost(world, arm, a, c, belief.get(arm, "healthy"), cache)
                    if w < best.get((a, c), math.inf):
                        best[(a, c)] = w
    dist = {z: math.inf for z in range(world.n_zones)}
    dist[goal] = 0.0
    pq = [(0.0, goal)]
    while pq:
        d, c = heapq.heappop(pq)
        if d > dist[c]:
            continue
        for (a, cc), w in best.items():
            if cc == c and d + w < dist[a]:
                dist[a] = d + w
                heapq.heappush(pq, (dist[a], a))
    return dist


def assign(world, belief, slack=1.0):
    """Cancel moves by arms believed dead, then give idle arms useful moves."""
    for arm, ev in list(world.reported.items()):
        kind = belief.get(arm)
        if kind == "dead":
            world.cancel(arm)
        elif kind == "comm_loss" and world.box_pos[ev["box"]] == ev["dst"]:
            world.cancel(arm, reason="ack_by_camera")   # camera shows the move finished
        elif kind == "comm_loss" and world.t - ev["t"] > 3 * ev["expected_ms"]:
            world.cancel(arm)
    free_boxes = [b for b in range(world.n_boxes)
                  if not world.box_claimed(b) and world.box_pos[b] != world.box_goal[b]]
    cache = {}
    dists = {g: dist_to_goal(world, belief, g, cache) for g in set(world.box_goal[b] for b in free_boxes)}
    dists = {b: dists[world.box_goal[b]] for b in free_boxes}
    cands = []
    for arm in range(world.n_arms):
        kind = belief.get(arm, "healthy")
        if world.busy_as_reported(arm) or kind == "dead":
            continue
        for b in free_boxes:
            a = world.box_pos[b]
            if a not in world.reach(arm):
                continue
            d = dists[b]
            for c in world.reach(arm):
                if c == a:
                    continue
                w = edge_cost(world, arm, a, c, kind, cache)
                if w == math.inf or d[a] == math.inf:
                    continue
                on_best = w + d[c] <= d[a] + slack
                # an idle arm may also make progress off the best path, so slow
                # arms still help when the fast ones are busy (load balancing)
                if on_best or d[c] < d[a]:
                    cands.append((not on_best, -d[a], w, arm, b, c))
    cands.sort()
    used_arm, used_box = set(), set()
    for _, _, _, arm, b, c in cands:
        if arm in used_arm or b in used_box:
            continue
        if world.start(arm, b, c):
            used_arm.add(arm)
            used_box.add(b)
