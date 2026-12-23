import torch
import torch.nn as nn
import os

N_CHANNELS = 7
GRID       = 20


class CNNQNet(nn.Module):
    """
    Dueling CNN Q-network for Snake.

    Input : (batch, 7, 20, 20)
      Ch0   - head (binary)
      Ch1   - body gradient (neck 1.0 → tail ≈ 0; encodes order/direction/tail)
      Ch2   - food (binary)
      Ch3-6 - current direction, one-hot constant planes

    Output: (batch, 3)  Q-values for [straight, right, left]

    Dueling head: Q(s,a) = V(s) + A(s,a) − mean_a A(s,a).
    The state-value stream learns "how good is this position" once, instead
    of three times - speeds up learning since most Snake states have very
    similar Q-values across the three actions.

    Total parameters: ~13.2 M
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(N_CHANNELS, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.fc    = nn.Sequential(nn.Linear(64 * GRID * GRID, 512), nn.ReLU())
        self.value = nn.Linear(512, 1)
        self.adv   = nn.Linear(512, 3)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        v = self.value(x)                       # (batch, 1)
        a = self.adv(x)                         # (batch, 3)
        return v + a - a.mean(dim=1, keepdim=True)

    # ── Checkpointing ──────────────────────────────────────────────────────────

    def save(self, path, meta=None):
        """Save weights plus optional metadata (n_games, best_mean, ...)."""
        dir_ = os.path.dirname(path)
        if dir_:
            os.makedirs(dir_, exist_ok=True)
        ckpt = {"model": self.state_dict()}
        if meta:
            ckpt.update(meta)
        torch.save(ckpt, path)

    def load(self, path):
        """Load weights; returns metadata dict (empty for bare state_dicts).
        weights_only=True - safe loading, no arbitrary code execution."""
        device = next(self.parameters()).device
        ckpt   = torch.load(path, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt:
            self.load_state_dict(ckpt["model"])
            return {k: v for k, v in ckpt.items() if k != "model"}
        self.load_state_dict(ckpt)
        return {}
