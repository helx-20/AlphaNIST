"""Learn P(episode fails | reset state) from completed episodes only."""
import numpy as np
import torch
from torch import nn
from .sampler import ResetSampler


class RiskSampler(ResetSampler):
    def __init__(self, states, tasks, families, seed, floor=.2):
        super().__init__(len(states), mode="uniform", seed=seed)
        if not 0 < floor <= 1:
            raise ValueError("mixture floor must be in (0,1]")
        self.floor = floor
        # MuJoCo state starts with time, which is always reset to 0.
        x = states[:, 1:]
        norm = (x - x.mean(0)) / np.maximum(x.std(0), 1e-5)
        x = np.column_stack([norm.clip(-8, 8), np.eye(tasks.max()+1)[tasks],
                             np.eye(families.max()+1)[families]])
        self.x = torch.tensor(x, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 71)
            self.net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=.003)
        self.replay = np.empty((8192, 2), dtype=np.int64)
        self.total = self.fitted = 0
        self.fit_rng = np.random.default_rng(seed + 31)
        self.q = np.full(self.M, 1 / self.M)
        self.bce = None

    def update(self, entries, outcomes):
        super().update(entries, outcomes)
        for idx, success in zip(entries, outcomes):
            self.replay[self.total % len(self.replay)] = idx, int(not success)
            self.total += 1

    def refresh(self):
        if getattr(self, "fixed", False):
            return
        if self.total - self.fitted < 128:
            return
        self.fitted = self.total
        n = min(self.total, len(self.replay))
        for _ in range(12):
            idx, fail = self.replay[self.fit_rng.integers(n, size=256)].T
            pred = self.net(self.x[idx]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(pred, torch.tensor(fail, dtype=torch.float32))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.bce = loss.item()
        self.recompute()

    def recompute(self):
        with torch.no_grad():
            risk = self.net(self.x).sigmoid().numpy().ravel().astype(float)
        self.q = self.floor / self.M + (1 - self.floor) * risk / max(risk.sum(), 1e-20)
        self.q /= self.q.sum()
        assert np.isfinite(self.q).all() and self.q.min() >= (self.floor - 1e-10) / self.M

    def weights(self):
        return self.q.copy()

    def sample(self, k):
        return self.rng.choice(self.M, k, p=self.q)

    def state_dict(self):
        return dict(super().state_dict(), net=self.net.state_dict(), opt=self.opt.state_dict(),
                    total=self.total, fitted=self.fitted, fit_rng=self.fit_rng.bit_generator.state,
                    replay=self.replay[:min(self.total, len(self.replay))], q=self.q, bce=self.bce)

    def load_state_dict(self, s):
        super().load_state_dict(s)
        self.net.load_state_dict(s["net"])
        self.opt.load_state_dict(s["opt"])
        self.total, self.fitted = s["total"], s["fitted"]
        self.fit_rng.bit_generator.state = s["fit_rng"]
        self.replay[:len(s["replay"])] = s["replay"]
        self.q, self.bce = s["q"], s["bce"]
