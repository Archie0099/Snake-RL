"""
record_games.py - record real games for the demo's "recorded" players.

    python web/record_games.py alphazero 3     # play 3 games, keep the median one
    python web/record_games.py dqn 3
    python web/record_games.py lookahead 3

Plays a few games and keeps the MEDIAN by score, so the page shows a typical game
and not a lucky one. Adds it to web/replays.js. Moves are stored as digits
(0 straight, 1 right, 2 left) and foods as cells (row * 20 + column).
"""

import json
import os
import random
import sys
from collections import deque

import numpy as np

WEB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(WEB)
OUT = os.path.join(WEB, "replays.js")
HEAD = "window.SNAKE_REPLAYS = "


def cell(p):
    return int(p[0]) * 20 + int(p[1])


def alphazero(seed, sims=64):
    sys.path.insert(0, os.path.join(ROOT, "snake_alphazero"))
    import torch
    from aznet import PolicyValueNet
    from mcts import MCTS
    from snake_core import SnakeSim
    net = PolicyValueNet()
    net.load(os.path.join(ROOT, "snake_alphazero", "az_best.pth"))
    net.eval()
    sim = SnakeSim(seed=seed)
    search = MCTS(net, torch.device("cpu"), sims=sims, rng=np.random.default_rng(seed))
    moves, foods = [], [cell(sim.food)]
    while not sim.done:
        a, before = int(np.argmax(search.run(sim, add_noise=False)[0])), sim.score
        sim.step(a)
        moves.append(a)
        if sim.score > before and sim.food:
            foods.append(cell(sim.food))
    return sim.score, moves, foods


def dqn(seed):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    sys.path.insert(0, os.path.join(ROOT, "dqn", "v2"))
    import torch
    import watch as W
    from model import CNNQNet
    from snake_game import SnakeGame
    net = CNNQNet()
    net.load(W.CKPT_BEST)
    net.eval()
    random.seed(seed)
    game = SnakeGame()
    board, done, seen = game.reset(), False, deque(maxlen=40)
    moves, foods = [], [cell(game.food)]
    while not done:
        head = game.snake[0]
        seen.append(head)
        if seen.count(head) >= 5:                    # same loop breaker as watch.py
            space = W._space_counts(game)
            turns = [a for a in (1, 2) if space[a] > 0]
            a = max(turns, key=lambda k: space[k]) if turns else int(np.argmax(space))
            seen.clear()
        else:
            a = W._smart_action(board, game, net, torch.device("cpu"))
        before = game.score
        board, _, done = game.step(a)
        moves.append(a)
        if game.score > before and game.food:
            foods.append(cell(game.food))
    return game.score, moves, foods


def lookahead(seed, plays=12, laps=2.0):
    sys.path.insert(0, os.path.join(ROOT, "snake_fast"))
    import engine as E
    import lookahead as L
    from net import load_weights
    w = load_weights(os.path.join(ROOT, "snake_fast", "agent.npz"))
    score, moves, foods = L.record(w, seed, plays, laps)
    return score, moves, foods


PLAYERS = {
    "alphazero": (alphazero, "Old AlphaZero (recorded)", "Small network plus 64 search steps per move, learned by self-play."),
    "dqn": (dqn, "Old DQN hybrid (recorded)", "Mostly hand-written search. The network only breaks ties."),
    "lookahead": (lookahead, "Learned agent + look-ahead (recorded)", "The learned agent, imagining its own next moves before it commits."),
}

if __name__ == "__main__":
    who, n = sys.argv[1], int(sys.argv[2])
    play, name, note = PLAYERS[who]
    games = sorted((play(s) for s in range(1, n + 1)), key=lambda g: g[0])
    score, moves, foods = games[(n - 1) // 2]
    text = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
    old = json.loads(text[text.index(HEAD) + len(HEAD):].rstrip().rstrip(";")) if HEAD in text else []
    kept = [r for r in old if r["id"] != who]
    kept.append(dict(id=who, name=name, note=f"{note} Median of {n} games: {score}.", foods=foods, moves="".join(map(str, moves))))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Written by record_games.py. Real games, the median of a few, not the best one.\n")
        f.write(HEAD + json.dumps(kept, separators=(",", ":")) + ";\n")
    print(who, "scores", [g[0] for g in games], "kept", score, "moves", len(moves))
