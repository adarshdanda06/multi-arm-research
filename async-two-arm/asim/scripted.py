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


class InsertionExpert:
    """Right arm picks the peg, left arm picks the socket, then both move toward each
    other and the peg goes in. Both arms move at once at the end, so timing between the
    arms matters here (unlike the handover).

    Waypoints for the pick follow the original ALOHA scripted insertion. The original
    open-loop meet point rarely lands in MuJoCo 3.8, so after the grasp the expert looks
    up where each object sits in its gripper and plans the meet from that (closed loop
    once, at t = 230)."""
    def __init__(self, init_left, init_right, peg_xyz, socket_xyz, noise=0.0, rng=None,
                 grasp_dz=-0.06, meet_z=0.15, insert_depth=0.09):
        rng = rng or np.random.default_rng(0)
        self.meet = np.array([0.0, 0.5, meet_z]) + noise * rng.normal(size=3) * np.array([1, 1, 0.3])
        self.depth = insert_depth
        self.qr = qmul(init_right[3:], qaxis([0, 1, 0], -60))
        self.ql = qmul(init_left[3:], qaxis([0, 1, 0], 60))
        P = lambda t, xyz, q, g: {"t": t, "xyz": np.asarray(xyz, float), "quat": np.asarray(q, float), "gripper": g}
        self.P = P
        s, pg = np.asarray(socket_xyz), np.asarray(peg_xyz)
        self.left = [P(0, init_left[:3], init_left[3:], 0), P(120, s + [0, 0, 0.08], self.ql, 1),
                     P(170, s + [0, 0, grasp_dz], self.ql, 1), P(220, s + [0, 0, grasp_dz], self.ql, 0),
                     P(240, s + [0, 0, 0.08], self.ql, 0)]
        self.right = [P(0, init_right[:3], init_right[3:], 0), P(120, pg + [0, 0, 0.08], self.qr, 1),
                      P(170, pg + [0, 0, grasp_dz], self.qr, 1), P(220, pg + [0, 0, grasp_dz], self.qr, 0),
                      P(240, pg + [0, 0, 0.08], self.qr, 0)]
        self.planned = False

    def _plan(self, physics):
        es = physics.data.qpos[16:]
        peg, sock = es[0:3], es[7:10]
        oL = physics.data.mocap_pos[0] - sock
        oR = physics.data.mocap_pos[1] - peg
        S = self.meet + [-0.05, 0, 0]
        P = self.P
        self.left += [P(300, S + oL, self.ql, 0), P(400, S + oL, self.ql, 0)]
        self.right += [P(300, S + [0.22, 0, 0] + oR, self.qr, 0), P(350, S + [0.13, 0, 0] + oR, self.qr, 0),
                       P(400, S + [self.depth, 0, 0] + oR, self.qr, 0)]
        self.planned = True

    def __call__(self, t, physics=None):
        if t >= 240 and not self.planned:
            self._plan(physics)
            self.corr = np.zeros(3)
        a = np.concatenate([_interp(self.left, t), _interp(self.right, t)])
        if t >= 300 and physics is not None:
            # servo the peg onto the socket's axis, using where the objects really are
            es = physics.data.qpos[16:]
            peg, sock = es[0:3], es[7:10]
            gap = 0.22 - (0.22 - self.depth) * min(1.0, (t - 300) / 80.0)
            err = (sock + [gap, 0, 0]) - peg
            self.corr = np.clip(self.corr + 0.08 * err, -0.15, 0.15)
            a[8:11] += self.corr
        return a
