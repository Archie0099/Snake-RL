"""
train_az.py - AlphaZero self-play training loop for Snake.

The loop:  self-play one game with MCTS  →  store (state, search-policy,
discounted-return) samples  →  train the network on random minibatches
→  the better network makes the search better  →  repeat.

Run:        python train_az.py            (resumes from az_latest.pth)
Options:    python train_az.py --sims 96  (search depth per move)

Checkpoints (same scheme as the DQN project):
  az_latest.pth - every 10 games + on Ctrl+C        → resume from this
  az_best.pth   - best mean-50 self-play score      → evaluate/watch this
Replay buffer is NOT saved - each session refills it (first few games).
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from snake_core import SnakeSim
from aznet import PolicyValueNet, V_MAX
from mcts import MCTS, select_action, GAMMA

HERE        = os.path.dirname(os.path.abspath(__file__))
CKPT_LATEST = os.path.join(HERE, "az_latest.pth")
CKPT_BEST   = os.path.join(HERE, "az_best.pth")

SIMS_DEFAULT   = 64       # MCTS simulations per move during self-play
MCTS_BATCH     = 8        # leaves per network call inside the tree
TEMP_MOVES     = 24       # sample ∝ visits for first N moves, then argmax
MAX_GAME_STEPS = 4000     # hard cap on self-play episode length

BUFFER_CAP   = 120_000    # positions (~700 MB at float16)
MIN_BUFFER   = 3_000      # warm-up before training starts
BATCH_SIZE   = 256
LR           = 1e-3
WEIGHT_DECAY = 1e-4
TRAIN_DIV    = 48         # batches per game ≈ game_steps / 48 (clipped 4..64), buffer-fill gated
GRAD_CLIP    = 5.0
VALUE_LOSS_WEIGHT = 10.0  # value targets are tiny (z / V_MAX, V_MAX=20) so the value loss is
                          # ~500x smaller than the policy loss and the value head barely trains.
                          # Up-weighting ~10x lets it learn -> sharper search -> sharper policy.

SAVE_LATEST_EVERY = 10    # games
MEAN_WINDOW       = 50


# ── Replay buffer ──────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, cap):
        self.cap    = cap
        self.states = np.zeros((cap, 7, 20, 20), dtype=np.float16)
        self.pis    = np.zeros((cap, 3), dtype=np.float32)
        self.zs     = np.zeros(cap, dtype=np.float32)
        self.ptr    = 0
        self.size   = 0

    def add_game(self, states, pis, zs):
        for s, p, z in zip(states, pis, zs):
            self.states[self.ptr] = s
            self.pis[self.ptr]    = p
            self.zs[self.ptr]     = z
            self.ptr  = (self.ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size, batch)
        return (self.states[idx].astype(np.float32),
                self.pis[idx], self.zs[idx])

    def __len__(self):
        return self.size


# ── Self-play ──────────────────────────────────────────────────────────────────

def selfplay_game(net, device, sims, rng):
    """Play one game with MCTS. Returns (states, pis, zs, score, steps, mps)."""
    sim   = SnakeSim()
    mcts  = MCTS(net, device, sims=sims, batch=MCTS_BATCH, rng=rng)
    states, pis, rewards = [], [], []
    t0 = time.time()

    while not sim.done and len(rewards) < MAX_GAME_STEPS:
        visits, _ = mcts.run(sim, add_noise=True)
        pi = (visits / visits.sum()).astype(np.float32)

        states.append(sim.get_state().astype(np.float16))
        pis.append(pi)

        temp = 1.0 if len(rewards) < TEMP_MOVES else 0.0
        a    = select_action(visits, temp, rng)
        r, _ = sim.step(a)
        rewards.append(r)

    # Discounted return-to-go targets: z_t = r_t + γ·z_{t+1}
    # A game stopped by the step cap has not ended, so its tail is worth what the
    # network expects from here, not 0.
    g = 0.0 if sim.done else float(net.infer(sim.get_state()[None], device)[1][0])
    zs = np.zeros(len(rewards), dtype=np.float32)
    for i in reversed(range(len(rewards))):
        g     = rewards[i] + GAMMA * g
        zs[i] = g
    np.clip(zs, -V_MAX, V_MAX, out=zs)

    mps = len(rewards) / max(time.time() - t0, 1e-9)
    return states, pis, zs, sim.score, len(rewards), mps


# ── Training ───────────────────────────────────────────────────────────────────

def train_batches(net, opt, buffer, k, device, rng):
    net.train()
    pl_sum = vl_sum = 0.0
    for _ in range(k):
        s, pi, z = buffer.sample(BATCH_SIZE, rng)
        s_t  = torch.from_numpy(s).to(device)
        pi_t = torch.from_numpy(pi).to(device)
        z_t  = torch.from_numpy(z / V_MAX).to(device)   # match tanh scale

        logits, v = net(s_t)
        p_loss = -(pi_t * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        v_loss = F.mse_loss(v, z_t)
        loss   = p_loss + VALUE_LOSS_WEIGHT * v_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()

        pl_sum += p_loss.item()
        vl_sum += v_loss.item()
    net.eval()
    return pl_sum / k, vl_sum / k


# ── Main loop ──────────────────────────────────────────────────────────────────

def _meta(n_games, train_steps, best_mean, best_score):
    return {"n_games": int(n_games), "train_steps": int(train_steps),
            "best_mean": float(best_mean), "best_score": int(best_score)}


def _train_state_path(ckpt_path):
    return ckpt_path + ".train.pth"


def _save_train_state(ckpt_path, opt, scores, window):
    """Sidecar next to the checkpoint holding the optimizer state + recent score
    window, so a resume continues WITHOUT a cold (zeroed) optimizer and WITHOUT
    a reset mean-window. Best-effort; never fatal."""
    try:
        torch.save({"optimizer": opt.state_dict(), "scores": list(scores)[-window:]},
                   _train_state_path(ckpt_path))
    except Exception as e:
        print(f"  (warn: could not save training state: {e})")


def _load_train_state(ckpt_path, opt):
    """Restore optimizer + score window if a sidecar exists. Returns the scores
    list (empty on missing/any error -> fully backward compatible with old
    checkpoints that have no sidecar)."""
    p = _train_state_path(ckpt_path)
    if not os.path.exists(p):
        return []
    try:
        st = torch.load(p, map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optimizer"])
        sc = list(st.get("scores", []))
        print(f"  -> restored optimizer + {len(sc)} recent scores from {p}")
        return sc
    except Exception as e:
        print(f"  (warn: training-state sidecar ignored, optimizer starts fresh: {e})")
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=SIMS_DEFAULT,
                    help="MCTS simulations per move (default 64)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  |  sims/move: {args.sims}")

    net = PolicyValueNet().to(device)
    net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    n_games = train_steps = 0
    best_mean, best_score = 0.0, 0

    resume = next((p for p in (CKPT_LATEST, CKPT_BEST) if os.path.exists(p)), None)
    scores = []
    if resume:
        meta = net.load(resume)
        n_games     = meta.get("n_games", 0)
        train_steps = meta.get("train_steps", 0)
        best_mean   = meta.get("best_mean", 0.0)
        best_score  = meta.get("best_score", 0)
        scores      = _load_train_state(resume, opt)   # optimizer + continuous mean window
        print(f"✓ Resumed from {resume}  (games={n_games}, "
              f"best mean-50={best_mean:.1f}, best={best_score})")
    else:
        print("No checkpoint found - starting fresh.")

    buffer = ReplayBuffer(BUFFER_CAP)
    rng    = np.random.default_rng()

    n_params = sum(p.numel() for p in net.parameters())
    print(f"Network: {n_params/1e3:.0f}k params  |  buffer warm-up: "
          f"{MIN_BUFFER} positions\nTraining started. Ctrl+C to stop "
          f"(progress is saved).\n")

    try:
        while True:
            states, pis, zs, score, steps, mps = selfplay_game(
                net, device, args.sims, rng)
            buffer.add_game(states, pis, zs)
            n_games += 1

            pl = vl = float("nan")
            if len(buffer) >= MIN_BUFFER:
                k = int(np.clip(steps // TRAIN_DIV, 4, 64))
                # Don't over-train a cold/just-refilled buffer (cuts post-resume churn):
                # scale batches down until the buffer is at least 25% full.
                k = max(4, int(k * min(1.0, len(buffer) / (0.25 * BUFFER_CAP))))
                pl, vl = train_batches(net, opt, buffer, k, device, rng)
                train_steps += k

            scores.append(score)
            best_score = max(best_score, score)
            mean = float(np.mean(scores[-MEAN_WINDOW:]))

            if len(scores) >= MEAN_WINDOW and mean > best_mean:
                best_mean = mean
                net.save(CKPT_BEST, meta=_meta(n_games, train_steps,
                                               best_mean, best_score))
                _save_train_state(CKPT_BEST, opt, scores, MEAN_WINDOW)
                print(f"  ★ New best mean-50: {best_mean:.1f} - saved {CKPT_BEST}")

            if n_games % SAVE_LATEST_EVERY == 0:
                net.save(CKPT_LATEST, meta=_meta(n_games, train_steps,
                                                 best_mean, best_score))
                _save_train_state(CKPT_LATEST, opt, scores, MEAN_WINDOW)

            print(f"Game {n_games:5d} | Score {score:3d} | Steps {steps:5d} | "
                  f"{mps:5.1f} mv/s | Mean-50 {mean:5.1f} | "
                  f"Best mean {best_mean:5.1f} | Best {best_score:3d} | "
                  f"πL {pl:5.3f} | vL {vl:5.3f} | buf {len(buffer):6d}",
                  flush=True)

    except KeyboardInterrupt:
        net.save(CKPT_LATEST, meta=_meta(n_games, train_steps,
                                         best_mean, best_score))
        _save_train_state(CKPT_LATEST, opt, scores, MEAN_WINDOW)
        print(f"\n✓ Interrupted - progress saved to {CKPT_LATEST} "
              f"(games={n_games}, best mean-50={best_mean:.1f})")


if __name__ == "__main__":
    main()
