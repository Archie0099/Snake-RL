"""
evaluate.py - honest benchmark of the trained agent: no search.

    python evaluate.py --games 200
    python evaluate.py --games 200 --weights random    # same sensors, untrained net
    python evaluate.py --temp 0     # always the top move; can circle until it starves
"""

import argparse
import os
import time

import numpy as np

import engine as E
from net import act_all, load_weights

HERE = os.path.dirname(os.path.abspath(__file__))
ENDS = {E.DIED: "died", E.STARVED: "starved", E.WON: "won", 0: "unfinished"}


def play_games(w, n, seed=0, max_seconds=None, temp=1.0):
    """Play n games once each. Games cut off by max_seconds count with the score
    they had, marked as unfinished."""
    g = E.Games(n, seed=seed)
    act, t0 = np.zeros(n, np.int64), time.time()
    out = dict(score=np.zeros(n, np.int64), steps=np.zeros(n, np.int64), end=np.zeros(n, np.int64))
    running = np.ones(n, bool)
    while running.any():
        if max_seconds and time.time() - t0 > max_seconds:
            out["score"][running], out["steps"][running] = g.st[running, E.SCORE], g.st[running, E.T]
            break
        act_all(*g.observe(), w, act, temp)
        _, done = g.step(act)
        new = running & (done > 0)
        out["score"][new], out["steps"][new], out["end"][new] = g.final_score[new], g.final_steps[new], done[new]
        running &= ~new
    return out


def random_weights(seed=0):
    import torch
    from net import Agent
    torch.manual_seed(seed)
    return tuple(p.detach().numpy().copy() for p in Agent().policy.parameters())


def report(r):
    s = r["score"]
    half = 1.96 * s.std(ddof=1) / len(s) ** 0.5
    ends = {name: int((r["end"] == k).sum()) for k, name in ENDS.items() if (r["end"] == k).any()}
    print(f"games {len(s)}   mean {s.mean():.1f} (95% CI {s.mean()-half:.1f} to {s.mean()+half:.1f})   "
          f"median {np.median(s):.0f}   min {s.min()}   max {s.max()}")
    print(f"steps per food {r['steps'].sum() / max(1, s.sum()):.1f}   endings {ends}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--weights", default=os.path.join(HERE, "agent.npz"), help="a .npz file, or 'random'")
    ap.add_argument("--temp", type=float, default=1.0, help="1 = play the policy as trained, 0 = always the top move")
    a = ap.parse_args()
    t = time.time()
    report(play_games(random_weights() if a.weights == "random" else load_weights(a.weights), a.games, a.seed, temp=a.temp))
    print(f"{time.time() - t:.1f} s")
