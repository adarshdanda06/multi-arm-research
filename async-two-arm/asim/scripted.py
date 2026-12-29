"""Scripted expert for the handover. Grasp offsets were retuned for MuJoCo 3.8
(the original values succeeded rarely); only successful episodes are kept as demos.
Waypoints follow following the waypoint scheme used to make the
original ALOHA sim demonstrations (Zhao et al., 2023). Used only to make training data."""
import numpy as np


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qaxis(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    h = np.radians(deg) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * axis])


def _interp(traj, t):
    for a, b in zip(traj[:-1], traj[1:]):
        if a["t"] <= t <= b["t"]:
            f = (t - a["t"]) / (b["t"] - a["t"])
            xyz = a["xyz"] + f * (b["xyz"] - a["xyz"])
            q = a["quat"] + f * (b["quat"] - a["quat"])
            q = q / np.linalg.norm(q)
            g = a["gripper"] + f * (b["gripper"] - a["gripper"])
            return np.concatenate([xyz, q, [g]])
    last = traj[-1]
    return np.concatenate([last["xyz"], last["quat"], [last["gripper"]]])


class HandoverExpert:
    def __init__(self, init_left, init_right, box_xyz, noise=0.0, rng=None, grasp_dz=-0.07, pick_deg=-60, left_dz=-0.11, left_dx=0.05):
        rng = rng or np.random.default_rng(0)
        meet = np.array([0.0, 0.5, 0.25]) + noise * rng.normal(size=3) * np.array([1, 1, 0.3])
        ql = qaxis([1, 0, 0], 90)
        qpick = qmul(init_right[3:], qaxis([0, 1, 0], pick_deg))
        P = lambda t, xyz, q, g: {"t": t, "xyz": np.asarray(xyz, float), "quat": np.asarray(q, float), "gripper": g}
        one = np.array([1.0, 0, 0, 0])
        self.left = [P(0, init_left[:3], init_left[3:], 0), P(100, meet + [-0.1, 0, -0.02], ql, 1),
                     P(260, meet + [left_dx, 0, left_dz], ql, 1), P(310, meet + [left_dx, 0, left_dz], ql, 0),
                     P(360, meet + [-0.1, 0, -0.02], one, 0), P(400, meet + [-0.1, 0, -0.02], one, 0)]
        self.right = [P(0, init_right[:3], init_right[3:], 0), P(90, box_xyz + [0, 0, 0.08], qpick, 1),
                      P(130, box_xyz + [0, 0, grasp_dz], qpick, 1), P(170, box_xyz + [0, 0, grasp_dz], qpick, 0),
                      P(200, meet + [0.05, 0, 0], qpick, 0), P(220, meet, qpick, 0),
                      P(310, meet, qpick, 1), P(360, meet + [0.1, 0, 0], qpick, 1),
                      P(400, meet + [0.2, 0, 0], qpick, 1)]

    def __call__(self, t):
        return np.concatenate([_interp(self.left, t), _interp(self.right, t)])
