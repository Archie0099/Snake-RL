"""The compiled engine must play exactly like snake_alphazero/snake_core.py."""
import random
import sys

import numpy as np
import pytest

from conftest import ROOT, load
from test_regressions import full_cycle

sys.path.insert(0, str(ROOT / "snake_fast"))
import engine as E  # noqa: E402

core = load("snake_alphazero", "snake_core")


def place(game, cells, direction, food):
    """Put one fast-engine game into a given position (cells head first)."""
    L = len(cells)
    game.stamp[0] = E.FREE
    for i, (r, c) in enumerate(cells):
        game.stamp[0, r * 20 + c] = -i
        game.body[0, L - 1 - i] = r * 20 + c
    game.st[0] = 0
    game.st[0, E.LEN], game.st[0, E.HP] = L, L - 1
    game.st[0, E.DIR], game.st[0, E.FOOD] = direction, food[0] * 20 + food[1]


def pair(rng, long_start):
    """The same position in both engines."""
    sim, game = core.SnakeSim(seed=rng.random()), E.Games(1, seed=1)
    if long_start:
        loop = full_cycle()
        k, L = rng.randrange(400), rng.randrange(50, 380)
        cells = [loop[(k - i) % 400] for i in range(L)]
        step = (cells[0][0] - cells[1][0], cells[0][1] - cells[1][1])
        sim.snake, sim.dir_idx = cells, core.DIRS.index(step)
        sim._place_food()
    place(game, sim.snake, sim.dir_idx, sim.food)
    return sim, game


@pytest.mark.parametrize("long_start", [False, True])
def test_same_game_as_the_original_simulator(long_start):
    rng = random.Random(3 + long_start)
    ends = set()
    for _ in range(60):
        sim, game = pair(rng, long_start)
        while not sim.done:
            mask = sim.fatal_mask()
            _, legal = game.observe()
            assert list(legal[0]) == [not m for m in mask]
            ok = [a for a in range(3) if not mask[a]]
            # mostly legal moves, so games run long; sometimes a fatal one
            a = rng.choice(ok) if ok and rng.random() < 0.999 else rng.randrange(3)
            sim.step(a)
            food = -1 if sim.food is None else sim.food[0] * 20 + sim.food[1]
            E.step(game.stamp[0], game.body[0], game.st[0], a, food)
            assert bool(game.st[0, E.DONE]) == sim.done
            assert game.st[0, E.SCORE] == sim.score
            if not sim.done:
                assert game.snake() == sim.snake
        ends.add(int(game.st[0, E.DONE]))
    assert E.DIED in ends


def test_starvation_happens_on_the_same_move():
    sim, game = core.SnakeSim(seed=1), E.Games(1, seed=1)
    sim.food = (0, 0)
    place(game, sim.snake, 0, sim.food)
    n = 0
    while not sim.done:                              # turn right for ever
        sim.step(1)
        E.step(game.stamp[0], game.body[0], game.st[0], 1, 0)
        n += 1
        assert bool(game.st[0, E.DONE]) == sim.done
    assert n == 301 and game.st[0, E.DONE] == E.STARVED


def test_filling_the_last_cell_wins():
    loop, game = full_cycle(), E.Games(1, seed=1)
    place(game, loop[1:], 2, loop[0])
    assert E.step(game.stamp[0], game.body[0], game.st[0], 0, -1) == 1
    assert game.st[0, E.DONE] == E.WON and game.st[0, E.SCORE] == 1


def test_food_lands_only_on_empty_cells_and_reaches_all_of_them():
    game = E.Games(1, seed=5)
    loop = full_cycle()
    place(game, loop[10:], 2, loop[0])
    seen = set()
    for _ in range(500):
        E.place_food(game.stamp[0], game.st[0])
        seen.add(divmod(int(game.st[0, E.FOOD]), 20))
    assert seen == set(loop[:10])


def test_looking_does_not_change_the_game():
    game = E.Games(8, seed=2)
    before = game.stamp.copy(), game.body.copy(), game.st.copy()
    game.observe()
    assert all((a == b).all() for a, b in zip(before, (game.stamp, game.body, game.st)))


def test_sensors_on_a_known_position():
    game = E.Games(1, seed=1)
    place(game, [(0, 2), (0, 1), (0, 0)], 0, (0, 5))
    x, legal = game.observe()
    assert list(legal[0]) == [True, True, False]     # up is a wall
    assert x[0, 0, 9] * 40 == pytest.approx(2)        # straight: food 2 moves on
    assert x[0, 1, 9] * 40 == pytest.approx(4)
    assert x[0, 0, 6] == 1 and x[0, 1, 6] == 0
    assert x[0, 0, 15] == 1.0                         # every empty cell in reach
    assert (x[0, 2] == 0).all()
