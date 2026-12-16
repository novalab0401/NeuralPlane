"""
Supervised fire-control memory (Han et al. 2026, "Supervision-Enhanced Deep Reinforcement Learning for Hybrid Action in
BVR Engagement", IEEE RA-L 11(2) 1138; renders/lag_transfer/overnight_1210/WORKLOG.md section 20).

Every launch by the learner stores the state it decided on (observation and the recurrent state the actor used); when
that missile hits (y = 1) or fails (y = 0) the pair (s_fire, y) enters this memory. The fire head is trained on it with
binary cross-entropy instead of the RL loss. Missiles still in flight when their fight ends get no label.

The paper keeps 500 pairs (one environment); with thousands of fights in parallel there are thousands of launches per
update, so the capacity here is larger and the memory is first-in first-out.
"""
import torch


class SLFireMemory:
    def __init__(self, capacity, obs_dim, rnn_shape, n_slots, device):
        self.capacity, self.device = int(capacity), device
        self.obs = torch.zeros((self.capacity, obs_dim), device=device)
        self.rnn = torch.zeros((self.capacity, *rnn_shape), device=device)
        self.y = torch.zeros(self.capacity, device=device)
        self.size, self.pos = 0, 0
        # the launch state of every missile slot still in flight
        self.pend_obs = torch.zeros((n_slots, obs_dim), device=device)
        self.pend_rnn = torch.zeros((n_slots, *rnn_shape), device=device)
        self.added = self.added_hits = 0       # since the last pop_stats()
        self.by_opp = {'tree': [0, 0], 'pool': [0, 0]}   # league: labelled launches, hits, by opponent kind

    def launch(self, slots, obs, rnn):
        """slots (k,) missile slots launched on this step; obs (k, obs_dim), rnn (k, *rnn_shape) of their shooters."""
        if len(slots):
            self.pend_obs[slots] = obs
            self.pend_rnn[slots] = rnn

    def resolve(self, slots, hit, pool=None):
        """slots (k,) missiles that hit or failed on this step; hit (k,) bool; pool (k,) bool or None: the fight was
        against a frozen league member (else the behaviour tree), only for the statistics."""
        k = len(slots)
        if not k:
            return
        if pool is not None:
            self.by_opp['pool'][0] += int(pool.sum()); self.by_opp['pool'][1] += int((hit & pool).sum())
            self.by_opp['tree'][0] += int((~pool).sum()); self.by_opp['tree'][1] += int((hit & ~pool).sum())
        idx = (self.pos + torch.arange(k, device=self.device)) % self.capacity
        self.obs[idx] = self.pend_obs[slots]
        self.rnn[idx] = self.pend_rnn[slots]
        self.y[idx] = hit.float()
        self.pos = (self.pos + k) % self.capacity
        self.size = min(self.size + k, self.capacity)
        self.added += k
        self.added_hits += int(hit.sum())

    def sample(self, batch):
        i = torch.randint(0, self.size, (min(batch, self.size),), device=self.device)
        return self.obs[i], self.rnn[i], self.y[i]

    def pop_stats(self):
        out = {'sl/labelled launches': float(self.added), 'sl/memory size': float(self.size),
               'sl/hit rate of new labels': self.added_hits / self.added if self.added else 0.0,
               'sl/hit rate in memory': self.y[:self.size].mean().item() if self.size else 0.0}
        for k, (n, h) in self.by_opp.items():
            if n:
                out[f'sl/labelled vs {k}'] = float(n)
                out[f'sl/hit rate vs {k}'] = h / n
        self.added = self.added_hits = 0
        self.by_opp = {'tree': [0, 0], 'pool': [0, 0]}
        return out
