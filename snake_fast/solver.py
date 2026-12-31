"""
solver.py - a hand-written player that always fills the board (score 397).

No learning here. It is the ceiling the learned agent is measured against.

It follows one closed loop through all 400 cells. The body always lies on the loop
in order, so every cell between the head and the tail (going forwards) is empty,
and jumping ahead inside that gap can never hit anything. It jumps as far as it
can without passing the food or the tail.

Why it cannot lose:
  collision   every move lands inside the empty gap, or on the tail cell as the
              tail leaves it.
  starvation  every move gets closer to the food along the loop, so food takes at
              most 399 moves. The limit is 100 * length, at least 400 from length 4
              on. For length 3 the tests try all 397 possible first foods.

    python solver.py --games 200
"""

import argparse

import numpy as np
from numba import njit, prange

import engine as E
from engine import CELLS, DIR, DONE, FOOD, HP, LEN, N, NBR, SCORE, T, TURN


def loop_order():
    """Position of every cell on a closed loop: along the top row, snake down
    through columns 1-19, back up column 0."""
    cells = [(0, c) for c in range(N)]
    for r in range(1, N):
        cells += [(r, c) for c in (range(N - 1, 0, -1) if r % 2 else range(1, N))]
    cells += [(r, 0) for r in range(N - 1, 0, -1)]
    order = np.empty(CELLS, np.int32)
    for i, (r, c) in enumerate(cells):
        order[r * N + c] = i
    return order


ORDER = loop_order()


@njit(cache=True)
def solver_move(body, st, order):
    head = body[st[HP]]
    tail = body[(st[HP] - st[LEN] + 1) % CELLS]
    to_tail = (order[tail] - order[head]) % CELLS
    to_food = (order[st[FOOD]] - order[head]) % CELLS
    best, move = 0, 0
    for a in range(3):
        n = NBR[head, (st[DIR] + TURN[a]) % 4]
        if n < 0:
            continue
        jump = (order[n] - order[head]) % CELLS
        if jump > best and jump <= to_food and (jump == 1 or jump < to_tail):
            best, move = jump, a
    return move


@njit(cache=True, parallel=True)
def play(n, seed, order, first_food):
    """Play n games. first_food[i] >= 0 forces the first food of game i."""
    out = np.zeros((n, 3), np.int64)
    for i in prange(n):
        np.random.seed(seed + i)
        stamp, body, st = np.empty(CELLS, np.int32), np.empty(CELLS, np.int32), np.zeros(8, np.int64)
        E.reset(stamp, body, st)
        if first_food[i] >= 0:
            st[FOOD] = first_food[i]
        while st[DONE] == 0:
            E.step(stamp, body, st, solver_move(body, st, order), -1)
        out[i, 0], out[i, 1], out[i, 2] = st[SCORE], st[T], st[DONE]
    return out


def play_games(n, seed=0):
    r = play(n, seed, ORDER, np.full(n, -1))
    return dict(score=r[:, 0], steps=r[:, 1], end=r[:, 2])


if __name__ == "__main__":
    from evaluate import report
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    report(play_games(a.games, a.seed))
