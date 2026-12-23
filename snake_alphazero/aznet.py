"""
aznet.py - policy-value network for AlphaZero Snake.

Deliberately SMALL (~150k params, ~90× smaller than the DQN net):
MCTS calls it ~100 times per move, so per-call speed is everything.
Search depth substitutes for network depth - that's the AlphaZero trade.

Two heads:
    policy : 3 logits over [straight, right, left]
    value  : tanh ∈ (−1, 1), scaled by V_MAX → expected discounted
             future return from this position (γ = 0.99, food = +1).
"""

import os
import torch
import torch.nn as nn

N_CHANNELS = 7
GRID       = 20
V_MAX      = 20.0   # value head spans (−20, +20) in real-return units


class PolicyValueNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(N_CHANNELS, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        )
        # Policy head
        self.p_conv = nn.Sequential(nn.Conv2d(width, 2, 1), nn.ReLU())
        self.p_fc   = nn.Linear(2 * GRID * GRID, 3)
        # Value head
        self.v_conv = nn.Sequential(nn.Conv2d(width, 1, 1), nn.ReLU())
        self.v_fc   = nn.Sequential(
            nn.Linear(GRID * GRID, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh(),
        )
        # Zero-init both output layers: an UNTRAINED net then gives uniform
        # priors and value 0 everywhere, so early MCTS is driven by real
        # rewards (food/death/shaping) instead of random ±20 value noise.
        nn.init.zeros_(self.p_fc.weight)
        nn.init.zeros_(self.p_fc.bias)
        nn.init.zeros_(self.v_fc[2].weight)
        nn.init.zeros_(self.v_fc[2].bias)

    def forward(self, x):
        """x: (B, 7, 20, 20) → (logits (B,3), value_tanh (B,))"""
        t = self.trunk(x)
        p = self.p_fc(self.p_conv(t).flatten(1))
        v = self.v_fc(self.v_conv(t).flatten(1)).squeeze(1)
        return p, v

    @torch.no_grad()
    def infer(self, states, device):
        """states: np.ndarray (B,7,20,20) → (priors np (B,3), values np (B,))
        values returned in REAL return units (tanh × V_MAX)."""
        x = torch.from_numpy(states).to(device)
        logits, v = self.forward(x)
        priors = torch.softmax(logits, dim=1).cpu().numpy()
        return priors, (v.cpu().numpy() * V_MAX)

    # ── Checkpointing (same format as DQN v2) ─────────────────────────────────

    def save(self, path, meta=None):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        ckpt = {"model": self.state_dict()}
        if meta:
            ckpt.update(meta)
        torch.save(ckpt, path)

    def load(self, path):
        device = next(self.parameters()).device
        ckpt   = torch.load(path, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt:
            self.load_state_dict(ckpt["model"])
            return {k: v for k, v in ckpt.items() if k != "model"}
        self.load_state_dict(ckpt)
        return {}
