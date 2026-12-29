"""Small action-chunking policy (MLP), trained by behavior cloning on CPU.

Input: joint positions (14), cube position (3), episode phase (1).
Output: the next H actions (16 each), like ACT-style chunking but tiny.
"""
import numpy as np
import torch
import torch.nn as nn


class ChunkMLP(nn.Module):
    def __init__(self, obs_dim=18, act_dim=16, horizon=20, hidden=512):
        super().__init__()
        self.h, self.a = horizon, act_dim
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon * act_dim))
        self.register_buffer("om", torch.zeros(obs_dim)); self.register_buffer("os", torch.ones(obs_dim))
        self.register_buffer("am", torch.zeros(act_dim)); self.register_buffer("as_", torch.ones(act_dim))

    def forward(self, o):
        y = self.net((o - self.om) / self.os).view(-1, self.h, self.a)
        return y * self.as_ + self.am

    @torch.no_grad()
    def chunk(self, obs):
        a = self(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()
        q = a[:, 3:7]; a[:, 3:7] = q / np.linalg.norm(q, axis=1, keepdims=True)
        q = a[:, 11:15]; a[:, 11:15] = q / np.linalg.norm(q, axis=1, keepdims=True)
        return a


def make_dataset(S, A, horizon):
    X, Y = [], []
    for s, a in zip(S, A):
        T = len(s)
        pad = np.concatenate([a, np.repeat(a[-1:], horizon, 0)])
        for t in range(T):
            X.append(s[t]); Y.append(pad[t:t + horizon])
    return np.array(X, np.float32), np.array(Y, np.float32)


def train(S, A, horizon=20, epochs=60, lr=1e-3, seed=0, obs_noise=0.0, log=print):
    torch.manual_seed(seed)
    X, Y = make_dataset(S, A, horizon)
    m = ChunkMLP(obs_dim=X.shape[1], act_dim=Y.shape[2], horizon=horizon)
    m.om[:] = torch.tensor(X.mean(0)); m.os[:] = torch.tensor(X.std(0) + 1e-4)
    m.am[:] = torch.tensor(Y.reshape(-1, Y.shape[2]).mean(0)); m.as_[:] = torch.tensor(Y.reshape(-1, Y.shape[2]).std(0) + 1e-4)
    X, Y = torch.tensor(X), torch.tensor(Y)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0.0
        for i in range(0, len(X), 512):
            idx = perm[i:i + 512]
            xb = X[idx] + obs_noise * torch.randn_like(X[idx]) * m.os
            loss = ((m(xb) - Y[idx]) / m.as_).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"epoch {ep} loss {tot/len(X):.4f}")
    return m
