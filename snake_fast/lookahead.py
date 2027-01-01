"""
lookahead.py - the learned agent, checking its own plans before it commits.

The agent plays ahead in its head: `plays` imagined futures, all played by the
same learned policy, each with its own random food. Each is 50 moves plus `laps`
times the snake's length, because a trap only shows once the tail has moved on. If its favourite
move survives every one, it plays on. If not, it tries the other legal moves the
same way and takes the one that dies least often.

There is still no hand-written strategy: the only judge is "did I survive when I
played on from here?". The next food is known, the ones after it are drawn at
random, so it cannot peek at the real game's future. Between two meals nothing is
random, so a plan that survived stays valid until the next food is eaten and is
not checked again. That makes this cheap.

    python lookahead.py --games 24 --plays 12 --laps 2
"""

import argparse
import os
import time

import numpy as np
from numba import get_num_threads, njit, prange

import engine as E
from engine import CELLS, DONE, FOOD, LEN, N_FEAT, SCORE, WON
from evaluate import HERE, report
from net import load_weights, score_moves


@njit(cache=True)
def favourite(stamp, body, st, w, x, legal, dist, queue, out):
    E.features(stamp, body, st, x, legal, dist, queue)
    score_moves(x, legal, w, out)
    return np.argmax(out)


@njit(cache=True)
def try_move(stamp, body, st, move, plays, laps, w, scratch):
    """Imagine `plays` futures that start with `move`. Returns (deaths, food)."""
    x, legal, dist, queue, out, s2, b2, t2 = scratch
    deaths = food = 0
    depth = 50 + int(laps * st[LEN])
    for _ in range(plays):
        s2[:], b2[:], t2[:] = stamp, body, st
        a = move
        for _ in range(depth):
            E.step(s2, b2, t2, a, -1)
            if t2[DONE]:
                break
            a = favourite(s2, b2, t2, w, x, legal, dist, queue, out)
        deaths += t2[DONE] != 0 and t2[DONE] != WON
        food += t2[SCORE] - st[SCORE]
    return deaths, food


@njit(cache=True)
def choose(stamp, body, st, plays, laps, w, scratch):
    """Returns (move, plan_is_safe, changed_its_mind)."""
    x, legal, dist, queue, out = scratch[:5]
    first = favourite(stamp, body, st, w, x, legal, dist, queue, out)
    options = legal.copy()
    if options.sum() <= 1:
        return first, False, False
    best, (deaths, food) = first, try_move(stamp, body, st, first, plays, laps, w, scratch)
    if deaths == 0:
        return first, True, False
    for a in range(3):
        if options[a] and a != first:
            d, f = try_move(stamp, body, st, a, plays, laps, w, scratch)
            if d < deaths or (d == deaths and f > food):
                best, deaths, food = a, d, f
    return best, deaths == 0, best != first


@njit(cache=True)
def one_game(seed, plays, laps, w, moves, foods):
    """Play one game. Moves and foods are written down as far as the arrays reach.
    Returns (score, moves played, how it ended, times it changed its mind)."""
    np.random.seed(seed)
    scratch = (np.zeros((3, N_FEAT), np.float32), np.zeros(3, np.bool_), np.empty(CELLS, np.int32),
               np.empty(CELLS, np.int32), np.empty(3, np.float32), np.empty(CELLS, np.int32),
               np.empty(CELLS, np.int32), np.zeros(8, np.int64))
    x, legal, dist, queue, out = scratch[:5]
    stamp, body, st = np.empty(CELLS, np.int32), np.empty(CELLS, np.int32), np.zeros(8, np.int64)
    E.reset(stamp, body, st)
    if foods.size:
        foods[0] = st[FOOD]
    safe, minds, n = False, 0, 0
    while st[DONE] == 0:
        if safe:
            a = favourite(stamp, body, st, w, x, legal, dist, queue, out)
        else:
            a, safe, changed = choose(stamp, body, st, plays, laps, w, scratch)
            minds += changed
        if n < moves.size:
            moves[n] = a
        n += 1
        if E.step(stamp, body, st, a, -1):
            safe = False                     # new food: the old plan says nothing
            if st[SCORE] < foods.size:
                foods[st[SCORE]] = st[FOOD]
    return st[SCORE], n, st[DONE], minds


@njit(cache=True, parallel=True)
def play(n, seed, plays, laps, w):
    out, none = np.zeros((n, 4), np.int64), np.empty(0, np.int64)
    for i in prange(n):
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = one_game(seed + i, plays, laps, w, none, none)
    return out


def record(w, seed, plays=12, laps=2.0):
    """One game as (score, moves, foods), for the browser demo."""
    moves, foods = np.empty(CELLS * CELLS, np.int64), np.empty(CELLS, np.int64)
    score, n, end, _ = one_game(seed, plays, laps, w, moves, foods)
    return int(score), moves[:n].tolist(), [f for f in foods[:score + 1].tolist() if f >= 0]


def play_games(w, n, plays=12, laps=2.0, seed=0):
    r = play(n, seed, plays, laps, w)
    return dict(score=r[:, 0], steps=r[:, 1], end=r[:, 2], changed=r[:, 3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--plays", type=int, default=12, help="imagined futures per check")
    ap.add_argument("--laps", type=float, default=2.0, help="length of each future, in snake lengths")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--weights", default=os.path.join(HERE, "agent.npz"))
    a = ap.parse_args()
    t = time.time()
    r = play_games(load_weights(a.weights), a.games, a.plays, a.laps, a.seed)
    report(r)
    dt = time.time() - t
    print(f"changed its mind {r['changed'].mean():.0f} times per game   "
          f"{dt:.0f} s, {1000 * dt * get_num_threads() / r['steps'].sum():.2f} ms per move and thread")
