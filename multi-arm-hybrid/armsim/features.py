"""Turn the visible event log into per-arm numbers and into text for LLMs."""
import numpy as np

FEATURE_NAMES = [
    "n_done", "n_fail", "n_silent", "pending_ratio", "mean_ratio", "max_ratio",
    "far_fail", "near_fail", "since_last_s", "silent_rate", "fail_rate",
    "cancels_since_done", "pending_box_arrived", "n_acks",
]


def arm_stats(world, arm):
    done = fail = silent = far_fail = near_fail = 0
    ratios, last_t = [], 0.0
    pending = None
    cancels = 0
    acks = 0
    for e in world.log:
        if e["arm"] != arm:
            continue
        last_t = e["t"]
        if e["ev"] == "start":
            pending = e
        elif e["ev"] in ("done", "fail", "cancel", "ack_by_camera"):
            pending = None
            if e["ev"] == "cancel":
                cancels += 1
                continue
            if e["ev"] == "ack_by_camera":
                acks += 1
                cancels = 0
                continue
            if e["ev"] == "done":
                cancels = 0
            ratios.append(e["elapsed_ms"] / e["expected_ms"])
            far = (e["src"] == arm + 2) or (e["dst"] == arm + 2)
            if e["ev"] == "fail":
                fail += 1
                far_fail += far
                near_fail += not far
            else:
                done += 1
                if e["box_zone_after"] != e["dst"]:
                    silent += 1
    pend, arrived = 0.0, 0
    if pending is not None:
        pend = (world.t - pending["t"]) / pending["expected_ms"]
        arrived = int(world.box_pos[pending["box"]] == pending["dst"])
    return {
        "n_done": done, "n_fail": fail, "n_silent": silent,
        "pending_ratio": pend,
        "mean_ratio": float(np.mean(ratios)) if ratios else 1.0,
        "max_ratio": float(np.max(ratios)) if ratios else 1.0,
        "far_fail": far_fail, "near_fail": near_fail,
        "since_last_s": (world.t - last_t) / 1000.0,
        "silent_rate": silent / done if done else 0.0,
        "fail_rate": fail / (done + fail) if (done + fail) else 0.0,
        "cancels_since_done": cancels,
        "pending_box_arrived": arrived,
        "n_acks": acks,
    }


def feature_matrix(world):
    rows = [arm_stats(world, a) for a in range(world.n_arms)]
    return np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=float)


def log_as_text(world, max_events_per_arm=8):
    """Compact, readable log. No fault labels are ever included."""
    lines = [f"Time now: {world.t/1000:.1f} s. {world.n_arms} arms in a row. "
             f"Arm i can reach zones i, i+1, i+2. Expected move time is "
             f"{world.base_ms/1000:.1f} s per zone."]
    for a in range(world.n_arms):
        evs = [e for e in world.log if e["arm"] == a][-max_events_per_arm:]
        parts = []
        for e in evs:
            if e["ev"] == "start":
                parts.append(f"{e['t']/1000:.1f}s start box{e['box']} z{e['src']}->z{e['dst']}")
            elif e["ev"] in ("cancel", "ack_by_camera"):
                parts.append(f"{e['t']/1000:.1f}s coordinator {'cancelled' if e['ev']=='cancel' else 'saw the box arrive on camera and closed'} the move; box now in z{e['box_zone_now']}")
            else:
                seen = "" if e["ev"] == "fail" else f", camera sees box in z{e['box_zone_after']}"
                parts.append(f"{e['t']/1000:.1f}s {e['ev']} after {e['elapsed_ms']/1000:.1f}s "
                             f"(expected {e['expected_ms']/1000:.1f}s){seen}")
        st = arm_stats(world, a)
        if st["pending_box_arrived"]:
            parts.append("camera shows the box of the open move already at its target, but the arm has not reported")
        lines.append(f"Arm {a}: " + ("; ".join(parts) if parts else "no events yet"))
    return "\n".join(lines)
