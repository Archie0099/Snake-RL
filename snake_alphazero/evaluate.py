"""
evaluate.py - headless benchmark for the AlphaZero agent.

Runs full-strength play (no Dirichlet noise, greedy move selection) and
reports the honest score. Use this to track real progress between
training sessions and to compare against the DQN project.

    python evaluate.py                       # 10 games, 128 sims
    python evaluate.py --games 20 --sims 200
    python evaluate.py --sims 1              # ≈ raw policy head, no search
"""

import os
import time
import argparse
import numpy as np
import torch

from snake_core import SnakeSim
from aznet import PolicyValueNet
from mcts import MCTS

HERE        = os.path.dirname(os.path.abspath(__file__))
CKPT_BEST   = os.path.join(HERE, "az_best.pth")
CKPT_LATEST = os.path.join(HERE, "az_latest.pth")
MAX_STEPS   = 20_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--sims",  type=int, default=128)
    ap.add_argument("--ckpt",  type=str, default=None,
                    help="explicit checkpoint path to evaluate "
                         "(default: az_best.pth, then az_latest.pth)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net    = PolicyValueNet().to(device)
    net.eval()

    if args.ckpt:
        path = args.ckpt if os.path.exists(args.ckpt) else None
        if path is None:
            print(f"--ckpt '{args.ckpt}' not found.")
            return
    else:
        path = next((p for p in (CKPT_BEST, CKPT_LATEST) if os.path.exists(p)), None)
    if path:
        meta = net.load(path)
        print(f"Loaded {path}  (games trained: {meta.get('n_games', '?')})")
    else:
        print("No checkpoint found - evaluating an UNTRAINED network "
              "(pure search + masking).")

    rng    = np.random.default_rng(0)
    scores, steps_per_food = [], []
    t0 = time.time()

    for g in range(1, args.games + 1):
        sim  = SnakeSim(seed=g)
        mcts = MCTS(net, device, sims=args.sims, batch=8, rng=rng)
        moves = 0
        while not sim.done and moves < MAX_STEPS:
            visits, _ = mcts.run(sim, add_noise=False)
            sim.step(int(np.argmax(visits)))
            moves += 1
        scores.append(sim.score)
        if sim.score > 0:
            steps_per_food.append(moves / sim.score)
        print(f"Game {g:3d} | Score {sim.score:3d} | Steps {moves:5d}",
              flush=True)

    spf = np.mean(steps_per_food) if steps_per_food else float("nan")
    print(f"\nMean  : {np.mean(scores):.1f}   Best: {max(scores)}   "
          f"Min: {min(scores)}")
    print(f"Steps/food: {spf:.0f}  (lower = more efficient hunting)")
    print(f"Total time: {(time.time()-t0)/60:.1f} min  "
          f"({args.sims} sims/move)")


if __name__ == "__main__":
    main()
