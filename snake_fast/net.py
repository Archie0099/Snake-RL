"""
net.py - the agent's network, and a compiled version of it for playing.

The policy scores each candidate move with the SAME small network (71 -> 64 -> 64
-> 1, about 8,800 weights) and picks between the three scores, so nothing in it
can prefer "left" by accident. The critic is only used while training.
"""

import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange

from engine import N_FEAT

HIDDEN = 64
V_SCALE = 10.0


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = nn.Sequential(nn.Linear(N_FEAT, HIDDEN), nn.ReLU(),
                                    nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        self.critic = nn.Sequential(nn.Linear(3 * N_FEAT, 96), nn.ReLU(),
                                    nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
        for net, gain in ((self.policy, 0.01), (self.critic, 1.0)):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, 2 ** 0.5)
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(net[-1].weight, gain)

    def forward(self, x, legal):
        """x (B, 3, N_FEAT), legal (B, 3) -> masked log-probabilities, value."""
        logits = self.policy(x).squeeze(-1)
        # With no legal move left the game is lost anyway; keep the maths finite.
        dead = ~legal.any(dim=1, keepdim=True)
        logits = logits.masked_fill(~(legal | dead), -1e9)
        return torch.log_softmax(logits, dim=1), self.critic(x.flatten(1)).squeeze(-1) * V_SCALE


def export(agent, path, **meta):
    """Save the policy as plain arrays, which the compiled player and the browser use."""
    p = [t.detach().cpu().numpy().astype(np.float32) for t in agent.policy.parameters()]
    np.savez(path, w1=p[0], b1=p[1], w2=p[2], b2=p[3], w3=p[4], b3=p[5], **meta)


def load_weights(path):
    with np.load(path) as z:
        return tuple(np.ascontiguousarray(z[k]) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


@njit(cache=True, fastmath=True)
def score_moves(x, legal, w, out):
    """Policy scores for one position: x (3, N_FEAT) -> out (3,)."""
    w1, b1, w2, b2, w3, b3 = w
    h1, h2 = np.empty(b1.size, np.float32), np.empty(b2.size, np.float32)
    for a in range(3):
        if not legal[a]:
            out[a] = -1e9
            continue
        for i in range(b1.size):
            s = b1[i]
            for j in range(x.shape[1]):
                s += w1[i, j] * x[a, j]
            h1[i] = s if s > 0 else 0.0
        for i in range(b2.size):
            s = b2[i]
            for j in range(b1.size):
                s += w2[i, j] * h1[j]
            h2[i] = s if s > 0 else 0.0
        s = b3[0]
        for j in range(b2.size):
            s += w3[0, j] * h2[j]
        out[a] = s


@njit(cache=True)
def pick(out, temp):
    """Choose from the three scores. temp 0 takes the best one; temp 1 plays each
    move as often as the policy says, which is how it was trained."""
    best = np.argmax(out)
    if temp <= 0:
        return best
    p0 = np.exp((out[0] - out[best]) / temp)
    p1 = np.exp((out[1] - out[best]) / temp)
    p2 = np.exp((out[2] - out[best]) / temp)
    u = np.random.random() * (p0 + p1 + p2)
    move = 0 if u < p0 else 1 if u < p0 + p1 else 2
    return move if out[move] > -1e8 else best


@njit(cache=True, parallel=True)
def act_all(x, legal, w, actions, temp):
    for i in prange(x.shape[0]):
        out = np.empty(3, np.float32)
        score_moves(x[i], legal[i], w, out)
        actions[i] = pick(out, temp)
