import sys

import numpy as np

from conftest import ROOT
from test_fast_engine import place

sys.path.insert(0, str(ROOT / "snake_fast"))
import engine as E  # noqa: E402
import evaluate as V  # noqa: E402
import lookahead as L  # noqa: E402


def scratch():
    return (np.zeros((3, E.N_FEAT), np.float32), np.zeros(3, np.bool_), np.empty(400, np.int32),
            np.empty(400, np.int32), np.empty(3, np.float32), np.empty(400, np.int32),
            np.empty(400, np.int32), np.zeros(8, np.int64))


def test_walks_out_of_a_trap_the_policy_would_enter():
    """The head sits at the mouth of a two-cell dead end. Straight on is certain
    death, so whatever the network prefers, look-ahead must turn away."""
    snake = [(5, 5), (6, 5), (6, 4), (5, 4), (4, 4), (3, 4), (2, 4), (1, 4), (1, 5), (1, 6), (2, 6), (3, 6),
             (4, 6), (4, 7), (4, 8), (4, 9), (4, 10), (4, 11), (4, 12), (4, 13)]
    game = E.Games(1, seed=1)
    place(game, snake, 3, (15, 15))                    # facing up into (4,5), (3,5), (2,5)
    np.random.seed(0)
    # A network that always loves going straight: only the "is straight" input counts.
    w = [np.zeros_like(p) for p in V.random_weights()]
    w[0][0, 1] = w[2][0, 0] = w[4][0, 0] = 5.0
    before = game.stamp.copy(), game.body.copy(), game.st.copy()
    move, _, changed = L.choose(game.stamp[0], game.body[0], game.st[0], 6, 2.0, tuple(w), scratch())
    assert move == 1 and changed                       # right is the only way out
    assert all((a == b).all() for a, b in zip(before, (game.stamp, game.body, game.st)))


def test_games_finish_and_repeat_with_the_same_seed():
    w = V.random_weights()
    a, b = L.play_games(w, 2, plays=2, laps=0.5, seed=3), L.play_games(w, 2, plays=2, laps=0.5, seed=3)
    assert (a["end"] > 0).all() and (a["score"] == b["score"]).all()


def test_a_recorded_game_replays_to_the_same_score():
    score, moves, foods = L.record(V.random_weights(), 3, plays=2, laps=0.5)
    game = E.Games(1, seed=9)
    game.st[0, E.FOOD] = foods[0]
    for a in moves:
        assert game.st[0, E.DONE] == 0
        E.step(game.stamp[0], game.body[0], game.st[0], a, foods[min(game.st[0, E.SCORE] + 1, len(foods) - 1)])
    assert game.st[0, E.SCORE] == score and game.st[0, E.DONE] != 0
