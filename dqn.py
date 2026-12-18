"""
dqn.py - DQN-style agent following the paper's training recipe (Table 2):
  hidden layers 256-128 (ReLU), Adam lr=1e-3, gamma=0.95, replay=5000, batch=64,
  target update every 100 learning steps, epsilon 1.0 -> 0.05 (linear), experience replay + target network.

Difference from the paper (which is under-specified): instead of one flat 3N-in / 2N-out network, the Q-network
scores each (candidate next-hop, protection-level) pair from its features. Same 256-128 body, but the size does
not depend on N, so it also removes the scalability limitation discussed in the slides.
"""
import numpy as np
import torch
import torch.nn as nn

from wsn_sim import N_FEAT

torch.set_num_threads(1)


class QNet(nn.Module):
    def __init__(self, in_dim=N_FEAT, h1=256, h2=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DQNAgent:
    def __init__(self, max_cand, seed=0, lr=1e-3, gamma=0.95, buf=5000, batch=64, target_every=100,
                 eps_start=1.0, eps_end=0.05, eps_steps=15000, train_every=4):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.mc, self.M = max_cand, 2 * max_cand
        self.q, self.tq = QNet(), QNet()
        self.tq.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.batch, self.target_every, self.train_every = gamma, batch, target_every, train_every
        self.eps_start, self.eps_end, self.eps_steps = eps_start, eps_end, eps_steps
        self.cap, self.size, self.ptr = buf, 0, 0
        self.X = np.zeros((buf, N_FEAT), np.float32)
        self.R = np.zeros(buf, np.float32)
        self.D = np.zeros(buf, np.float32)
        self.NX = np.zeros((buf, self.M, N_FEAT), np.float32)
        self.NM = np.zeros((buf, self.M), bool)
        self.steps = 0
        self.learn_steps = 0

    @property
    def eps(self):
        return max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * self.steps / self.eps_steps)

    def expand(self, f0):
        """Rows for (candidate, p=0) in [0,mc) and (candidate, p=1) in [mc,2mc), zero padded."""
        K = len(f0)
        rows = np.zeros((self.M, N_FEAT), np.float32)
        mask = np.zeros(self.M, bool)
        rows[:K] = f0
        rows[self.mc:self.mc + K] = f0
        rows[self.mc:self.mc + K, -1] = 1.0
        mask[:K] = True
        mask[self.mc:self.mc + K] = True
        return rows, mask

    def act(self, rows, mask, greedy=False):
        if not greedy:
            self.steps += 1
            if self.rng.random() < self.eps:
                return int(self.rng.choice(np.nonzero(mask)[0]))
        with torch.no_grad():
            q = self.q(torch.from_numpy(rows)).numpy()
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def store(self, x, r, nrows, nmask, done):
        i = self.ptr
        self.X[i], self.R[i], self.D[i], self.NX[i], self.NM[i] = x, r, done, nrows, nmask
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def maybe_learn(self):
        if self.steps % self.train_every or self.size < self.batch:
            return
        idx = self.rng.integers(0, self.size, self.batch)
        x = torch.from_numpy(self.X[idx])
        r = torch.from_numpy(self.R[idx])
        d = torch.from_numpy(self.D[idx])
        nx = torch.from_numpy(self.NX[idx])
        nm = torch.from_numpy(self.NM[idx])
        with torch.no_grad():
            nq = self.tq(nx.view(-1, N_FEAT)).view(self.batch, self.M)
            nq = nq.masked_fill(~nm, -1e9).max(1).values
            nq = torch.where(d > 0, torch.zeros_like(nq), nq)
            target = r + self.gamma * nq
        loss = nn.functional.smooth_l1_loss(self.q(x), target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_every == 0:
            self.tq.load_state_dict(self.q.state_dict())
