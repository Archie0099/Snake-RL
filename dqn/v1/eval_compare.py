"""v1 eval - same 3-way comparison as v2, run inside the Snake/ (v1) folder.

  A. Watch-mode hybrid  (3-tier BFS search + CNN tie-break)
  B. Training policy     (CNN + flood-fill safety, greedy)
  C. Pure CNN            (argmax Q, no safety, no search)

v1 specifics: 3-channel state, vanilla-DQN single-head net, flood fill is
NOT eat-aware (exclude_tail=True everywhere), best_model.pth has no metadata.
"""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import random
import numpy as np
import torch
from collections import deque
from snake_game import SnakeGame
from model import CNNQNet
import watch as W

device = torch.device("cpu")
model = CNNQNet().to(device)
model.load(W.BEST_MODEL_PATH)          # v1 load: bare state_dict, no meta
model.eval()
print("loaded v1 best_model.pth\n", flush=True)


def summary(name, scores):
    s = np.array(scores, dtype=float)
    print(f"\n=== {name} ===  games={len(s)}  "
          f"MEAN={s.mean():.1f}  median={np.median(s):.0f}  "
          f"min={s.min():.0f}  max={s.max():.0f}\n", flush=True)


def _space_v1(game):
    """v1-style reachable count per action (exclude_tail default = True)."""
    body = set(tuple(p) for p in game.snake[:-1])
    sp = []
    for a in (0, 1, 2):
        nr, nc = game.get_next_head(a)
        if game._is_wall(nr, nc) or (nr, nc) in body:
            sp.append(-1)
        else:
            sp.append(game.flood_fill_count((nr, nc)))
    return sp


def run_watch(n_games=12, max_steps=25000):
    game = SnakeGame(render=False)
    scores = []
    for g in range(n_games):
        board = game.reset()
        pos_history = deque(maxlen=40)
        steps = 0
        while True:
            head = game.snake[0]
            pos_history.append(head)
            if pos_history.count(head) >= 5:
                space = _space_v1(game)
                ns = [a for a in (1, 2) if space[a] > 0]
                action = max(ns, key=lambda a: space[a]) if ns else int(np.argmax(space))
                pos_history.clear()
            else:
                action = W._smart_action(board, game, model, device)
            board, _, done = game.step(action)
            steps += 1
            if done or steps >= max_steps:
                break
        flag = " (STEP CAP)" if steps >= max_steps else ""
        scores.append(game.score)
        print(f"A watch  game {g+1:2d}: score {game.score:3d}  steps {steps}{flag}", flush=True)
    return scores


def run_train_policy(n_games=30):
    game = SnakeGame(render=False)
    scores = []
    for g in range(n_games):
        board = game.reset()
        while True:
            L = len(game.snake)
            body = set(tuple(p) for p in game.snake[:-1])
            safe, space = [], []
            for a in (0, 1, 2):
                nr, nc = game.get_next_head(a)
                if game._is_wall(nr, nc) or (nr, nc) in body:
                    space.append(0); continue
                cnt = game.flood_fill_count((nr, nc))   # v1: not eat-aware
                space.append(cnt)
                if cnt >= L:
                    safe.append(a)
            with torch.no_grad():
                q = model(torch.tensor(board).unsqueeze(0)).squeeze(0).numpy()
            action = max(safe, key=lambda a: q[a]) if safe else int(np.argmax(space))
            board, _, done = game.step(action)
            if done:
                break
        scores.append(game.score)
        print(f"B train  game {g+1:2d}: score {game.score:3d}", flush=True)
    return scores


def run_pure_cnn(n_games=30):
    game = SnakeGame(render=False)
    scores = []
    for g in range(n_games):
        board = game.reset()
        while True:
            with torch.no_grad():
                q = model(torch.tensor(board).unsqueeze(0)).squeeze(0).numpy()
            board, _, done = game.step(int(np.argmax(q)))
            if done:
                break
        scores.append(game.score)
        print(f"C cnn    game {g+1:2d}: score {game.score:3d}", flush=True)
    return scores


random.seed(0); np.random.seed(0)
c = run_pure_cnn();     summary("C  PURE CNN  (no safety, no search)", c)
b = run_train_policy(); summary("B  TRAIN POLICY  (CNN + flood-fill safety)", b)
a = run_watch();        summary("A  WATCH HYBRID  (3-tier BFS + CNN tie-break)", a)
