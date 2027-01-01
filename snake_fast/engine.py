"""
engine.py - compiled Snake rules plus the sensors the agent looks at.

Same rules as snake_alphazero/snake_core.py (tests/test_fast_engine.py plays both
move by move): 20 x 20 board, start length 3 heading right, relative actions
0 straight / 1 right / 2 left, death on wall, body or 100 * length moves without
food. Everything is flat numpy arrays and numba, so thousands of games can run
side by side.

One game is one row of these arrays:
    stamp[400]  move number on which the head entered the cell (FREE if never)
    body[400]   ring buffer of cells, newest at index `hp`
    st[8]       T, length, dir, food, since_food, hp, score, done
A body cell empties itself: with length L at move T, a cell entered at move s can
be entered again on the k-th move from now if k >= s + L - T.
"""

import hashlib
import os

import numba
import numpy as np
from numba import njit, prange


def _cache_folder():
    """A folder for compiled code, named after everything that goes into it. numba only
    notices changes in the file a function lives in, so after an edit here the solver
    and the look-ahead would go on playing by the old rules."""
    here = os.path.dirname(os.path.abspath(__file__))
    digest = hashlib.sha256(numba.__version__.encode())
    for name in sorted(os.listdir(here)):
        if name.endswith(".py"):
            with open(os.path.join(here, name), "rb") as f:
                digest.update(f.read())
    base = numba.config.CACHE_DIR or os.path.join(here, "__pycache__")
    return os.path.join(base, "numba-" + digest.hexdigest()[:12])


numba.config.CACHE_DIR = _cache_folder()       # before the first @njit, here and in net.py

N, CELLS = 20, 400
FREE = -100000
T, LEN, DIR, FOOD, SINCE, HP, SCORE, DONE = range(8)
ALIVE, DIED, STARVED, WON = 0, 1, 2, 3

# Clockwise: right, down, left, up. NBR[c, d] is the neighbour cell or -1.
DR, DC = np.array([0, 1, 0, -1]), np.array([1, 0, -1, 0])
NBR = np.full((CELLS, 4), -1, dtype=np.int32)
for _c in range(CELLS):
    for _d in range(4):
        _r, _k = _c // N + DR[_d], _c % N + DC[_d]
        if 0 <= _r < N and 0 <= _k < N:
            NBR[_c, _d] = _r * N + _k
TURN = np.array([0, 1, 3])                 # action -> change of direction

WIN = 7                                    # local window, WIN x WIN around the head
N_SCALAR = 22
N_FEAT = N_SCALAR + WIN * WIN              # per candidate move


@njit(cache=True)
def place_food(stamp, st):
    """Uniform over empty cells; -1 when the board is full."""
    L = st[LEN]
    if L >= CELLS:
        st[FOOD] = -1
        return
    k = np.random.randint(0, CELLS - L)
    for c in range(CELLS):
        if stamp[c] + L - st[T] <= 0:
            if k == 0:
                st[FOOD] = c
                return
            k -= 1


@njit(cache=True)
def reset(stamp, body, st):
    stamp[:] = FREE
    head = (N // 2) * N + N // 2
    for i in range(3):
        stamp[head - i] = -i
        body[2 - i] = head - i
    st[:] = 0
    st[LEN], st[HP] = 3, 2
    place_food(stamp, st)


@njit(cache=True)
def step(stamp, body, st, action, new_food):
    """Play one move. Returns 1 when food was eaten, else 0. Sets st[DONE].
    new_food >= 0 forces the next food cell (used by the tests); -1 = random."""
    st[DIR] = (st[DIR] + TURN[action]) % 4
    nc = NBR[body[st[HP]], st[DIR]]
    st[SINCE] += 1
    if nc < 0 or stamp[nc] + st[LEN] - st[T] > 1:
        st[DONE] = DIED
        return 0
    if st[SINCE] > 100 * st[LEN]:
        st[DONE] = STARVED
        return 0
    st[T] += 1
    st[HP] = (st[HP] + 1) % CELLS
    body[st[HP]] = nc
    stamp[nc] = st[T]
    if nc != st[FOOD]:
        return 0
    st[LEN] += 1
    st[SCORE] += 1
    st[SINCE] = 0
    if new_food >= 0:
        st[FOOD] = new_food
    else:
        place_food(stamp, st)
    if st[FOOD] < 0:
        st[DONE] = WON
    return 1


@njit(cache=True)
def _reach(stamp, vac_off, start, food, tail, dist, queue, timed):
    """Breadth-first search from the new head. timed=True lets the search enter a
    body cell once the tail has passed it. Returns
    (cells reached, farthest distance, distance to food, distance to tail,
     body cells entered)."""
    dist[:] = -1
    dist[start] = 0
    queue[0] = start
    lo, hi = 0, 1
    d_food = d_tail = -1
    entered = 0
    while lo < hi:
        c = queue[lo]
        lo += 1
        k = dist[c] + 1
        for d in range(4):
            n = NBR[c, d]
            if n < 0 or dist[n] >= 0:
                continue
            vac = stamp[n] + vac_off          # moves until the cell is empty
            if n == tail and d_tail < 0:
                d_tail = k
            if vac > (k if timed else 0):
                continue
            if vac > 0:
                entered += 1
            dist[n] = k
            if n == food:
                d_food = k
            queue[hi] = n
            hi += 1
    return hi, dist[queue[hi - 1]], d_food, d_tail, entered


@njit(cache=True)
def features(stamp, body, st, out, legal, dist, queue):
    """Fill out[3, N_FEAT] with what the board looks like after each move, and
    legal[3]. Sensors only: nothing here ranks the moves."""
    head, L0, t0, food = body[st[HP]], st[LEN], st[T], st[FOOD]
    fr, fc = food // N, food % N
    d0 = abs(head // N - fr) + abs(head % N - fc)
    for a in range(3):
        f = out[a]
        f[:] = 0.0
        dr = (st[DIR] + TURN[a]) % 4
        nc = NBR[head, dr]
        legal[a] = nc >= 0 and stamp[nc] + L0 - t0 <= 1
        if not legal[a]:
            continue
        eat = nc == food
        L, t1 = L0 + (1 if eat else 0), t0 + 1
        old = stamp[nc]
        stamp[nc] = t1                       # try the move, undone below
        off = L - t1
        tail = body[(st[HP] - L0 + 1 + (0 if eat else 1)) % CELLS]
        if L0 == 1:
            tail = nc
        target = -1 if eat else food
        free = CELLS - L

        r1, far, food1, tail1, entered = _reach(stamp, off, nc, target, tail, dist, queue, True)
        r2, _, food2, tail2, _ = _reach(stamp, off, nc, target, tail, dist, queue, False)
        # dist now marks the pocket the head is in, ignoring that the tail moves
        lone = edges = split = 0
        for c in range(CELLS):
            if stamp[c] + off > 0:
                continue
            nfree = 0
            for d in range(4):
                n = NBR[c, d]
                if n >= 0 and (stamp[n] + off <= 0 or n == nc):
                    nfree += 1
            edges += 4 - nfree
            lone += nfree <= 1
            split += dist[c] < 0
        exits = 0
        for d in range(4):
            n = NBR[nc, d]
            exits += n >= 0 and stamp[n] + off <= 1

        f[0] = 1.0
        f[1] = a == 0
        f[2] = a == 1
        f[3] = eat
        f[4] = L / CELLS
        f[5] = min(1.0, (st[SINCE] + 1) / (100.0 * L0))
        f[6] = 1.0 if (abs(nc // N - fr) + abs(nc % N - fc)) < d0 else 0.0
        f[7] = food1 >= 0
        f[8] = 1.0 / food1 if food1 > 0 else 0.0
        f[9] = food1 / 40.0 if food1 >= 0 else 2.0
        f[10] = food2 >= 0
        f[11] = tail1 >= 0
        f[12] = tail2 >= 0
        f[13] = tail2 / 40.0 if tail2 >= 0 else 2.0
        f[14] = (r1 - 1) / CELLS
        f[15] = (r2 - 1) / max(free, 1)
        f[16] = 1.0 if r2 - 1 >= L else 0.0
        f[17] = entered / L
        f[18] = min(1.0, lone / 8.0)
        f[19] = edges / (2.0 * free) if free else 0.0
        f[20] = split / max(free, 1)
        f[21] = exits / 3.0

        # Local window seen from the new head, facing `dr`: how long until each
        # cell is empty (0 = empty now, 1 = a wall or a fresh body cell).
        r, c, h = nc // N, nc % N, WIN // 2
        i = N_SCALAR
        for ahead in range(h, -h - 1, -1):
            for side in range(-h, h + 1):
                rr = r + ahead * DR[dr] + side * DR[(dr + 1) % 4]
                cc = c + ahead * DC[dr] + side * DC[(dr + 1) % 4]
                if 0 <= rr < N and 0 <= cc < N:
                    vac = stamp[rr * N + cc] + off
                    if vac > 0:
                        f[i] = 0.3 + 0.7 * vac / L
                else:
                    f[i] = 1.0
                i += 1
        stamp[nc] = old


@njit(cache=True, parallel=True)
def reset_all(stamp, body, st):
    for i in prange(st.shape[0]):
        reset(stamp[i], body[i], st[i])


@njit(cache=True, parallel=True)
def features_all(stamp, body, st, out, legal, dist, queue):
    for i in prange(st.shape[0]):
        features(stamp[i], body[i], st[i], out[i], legal[i], dist[i], queue[i])


@njit(cache=True, parallel=True)
def step_all(stamp, body, st, actions, ate, done, final_score, final_steps):
    """Step every game; finished games are recorded and restarted."""
    for i in prange(st.shape[0]):
        ate[i] = step(stamp[i], body[i], st[i], actions[i], -1)
        done[i] = st[i, DONE]
        if done[i]:
            final_score[i], final_steps[i] = st[i, SCORE], st[i, T]
            reset(stamp[i], body[i], st[i])


@njit(cache=True, parallel=True)
def seed_all(seed):
    """Seed numba's generator in every worker thread."""
    for i in prange(64):
        np.random.seed(seed + i)


class Games:
    """A batch of games with the scratch space the compiled code needs."""

    def __init__(self, n, seed=None):
        self.n = n
        self.stamp = np.empty((n, CELLS), np.int32)
        self.body = np.empty((n, CELLS), np.int32)
        self.st = np.zeros((n, 8), np.int64)
        self.x = np.zeros((n, 3, N_FEAT), np.float32)
        self.legal = np.zeros((n, 3), np.bool_)
        self._d, self._q = np.empty((n, CELLS), np.int32), np.empty((n, CELLS), np.int32)
        self.ate, self.done = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.final_score, self.final_steps = np.zeros(n, np.int64), np.zeros(n, np.int64)
        if seed is not None:
            seed_all(seed)
        reset_all(self.stamp, self.body, self.st)

    def observe(self):
        features_all(self.stamp, self.body, self.st, self.x, self.legal, self._d, self._q)
        return self.x, self.legal

    def step(self, actions):
        step_all(self.stamp, self.body, self.st, actions, self.ate, self.done,
                 self.final_score, self.final_steps)
        return self.ate, self.done

    def snake(self, i=0):
        """Cells from head to tail as (row, col), for drawing and tests."""
        hp, L = self.st[i, HP], self.st[i, LEN]
        return [divmod(int(self.body[i, (hp - k) % CELLS]), N) for k in range(L)]
