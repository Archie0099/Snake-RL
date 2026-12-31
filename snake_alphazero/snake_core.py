"""
snake_core.py - fast, dependency-free Snake simulator for MCTS.

No pygame, no rendering. Built for thousands of cheap clone() + step()
calls per move inside the search tree.

Reward scheme (AlphaZero version):
    +1.0   eat food
    -1.0   death (collision or starvation)
    ±0.05  small distance shaping - gives the search tree a gradient
           toward food at shallow depths, before the value head has
           learned anything. Tiny vs ±1 so it can't dominate.

The game is DETERMINISTIC except for food placement after eating.
Inside the tree each clone samples its own food placement - standard
"determinized" single-player MCTS.
"""

import random
import numpy as np

GRID       = 20
N_CHANNELS = 7          # head | body gradient | food | 4 direction planes
SHAPING    = 0.05
FOOD_R     = 1.0
DEATH_R    = -1.0

# Clockwise: RIGHT, DOWN, LEFT, UP - plane order for channels 3-6
DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]


class SnakeSim:
    __slots__ = ("snake", "dir_idx", "food", "score",
                 "steps_since_food", "steps", "done", "rng", "fork_rng")

    def __init__(self, seed=None):
        self.rng = random.Random(seed)              # real food placement
        self.fork_rng = random.Random(None if seed is None else f"fork-{seed}")
        self.reset()

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def reset(self):
        mid = GRID // 2
        self.snake            = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]
        self.dir_idx          = 0          # RIGHT
        self.score            = 0
        self.steps_since_food = 0
        self.steps            = 0
        self.done             = False
        self._place_food()
        return self.get_state()

    def clone(self):
        """Cheap copy with an independent RNG stream. Seeds come from fork_rng,
        never from rng: drawing from rng would make the real food sequence
        depend on how much was searched."""
        c = SnakeSim.__new__(SnakeSim)
        c.snake            = list(self.snake)
        c.dir_idx          = self.dir_idx
        c.food             = self.food
        c.score            = self.score
        c.steps_since_food = self.steps_since_food
        c.steps            = self.steps
        c.done             = self.done
        c.rng              = random.Random(self.fork_rng.random())
        c.fork_rng         = c.rng          # only matters inside the tree
        return c

    def _place_food(self):
        body  = set(self.snake)
        empty = [(r, c) for r in range(GRID) for c in range(GRID)
                 if (r, c) not in body]
        self.food = self.rng.choice(empty) if empty else None

    # ── Geometry ───────────────────────────────────────────────────────────────

    def next_dir(self, action):
        """action: 0=straight, 1=right turn, 2=left turn."""
        if action == 1:
            return (self.dir_idx + 1) % 4
        if action == 2:
            return (self.dir_idx - 1) % 4
        return self.dir_idx

    def next_head(self, action):
        dr, dc = DIRS[self.next_dir(action)]
        hr, hc = self.snake[0]
        return (hr + dr, hc + dc)

    def is_fatal(self, pos):
        r, c = pos
        if not (0 <= r < GRID and 0 <= c < GRID):
            return True
        # Tail vacates next tick (food is never on the snake, so the
        # eating move can't target the tail cell).
        return pos in self.snake[:-1]

    def fatal_mask(self):
        """Bool (3,) - True where the action dies immediately.
        This is move LEGALITY (like chess illegal-move masking), not a
        strategy crutch: no flood fill, no lookahead."""
        return np.array([self.is_fatal(self.next_head(a)) for a in (0, 1, 2)],
                        dtype=bool)

    # ── Dynamics ───────────────────────────────────────────────────────────────

    def step(self, action):
        """Returns (reward, done). State queried via get_state()."""
        self.dir_idx = self.next_dir(action)
        hr, hc = self.snake[0]
        fr, fc = self.food
        old_d  = abs(hr - fr) + abs(hc - fc)

        dr, dc   = DIRS[self.dir_idx]
        new_head = (hr + dr, hc + dc)
        self.steps            += 1
        self.steps_since_food += 1

        if self.is_fatal(new_head) or self.steps_since_food > 100 * len(self.snake):
            self.done = True
            return DEATH_R, True

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score            += 1
            self.steps_since_food  = 0
            self._place_food()
            if self.food is None:            # board completely full - perfect game
                self.done = True
                return FOOD_R + 5.0, True
            return FOOD_R, False

        self.snake.pop()
        new_d = abs(new_head[0] - fr) + abs(new_head[1] - fc)
        return (SHAPING if new_d < old_d else -SHAPING), False

    # ── Observation ────────────────────────────────────────────────────────────

    def get_state(self):
        """(7, 20, 20) float32 - same encoding as the DQN v2 project:
        head | body gradient (neck 1.0 → tail ≈ 0) | food | direction planes."""
        board = np.zeros((N_CHANNELS, GRID, GRID), dtype=np.float32)
        hr, hc = self.snake[0]
        board[0, hr, hc] = 1.0

        L = len(self.snake)
        for i, (r, c) in enumerate(self.snake[1:], start=1):
            board[1, r, c] = (L - i) / max(L - 1, 1)

        if self.food is not None:
            fr, fc = self.food
            board[2, fr, fc] = 1.0

        board[3 + self.dir_idx, :, :] = 1.0
        return board
