from enum import Enum
import numpy as np
import random
import pygame
from collections import deque

CELL_SIZE = 30
BLACK      = (  0,   0,   0)
WHITE      = (255, 255, 255)
GRID_COLOR = ( 30,  30,  30)
HEAD_COLOR = (  0, 220,   0)
BODY_COLOR = (  0, 150,   0)
FOOD_COLOR = (220,  50,  50)


class Direction(Enum):
    RIGHT = ( 0,  1)
    LEFT  = ( 0, -1)
    UP    = (-1,  0)
    DOWN  = ( 1,  0)


class SnakeGame:
    def __init__(self, grid_size=20, render=False):
        self.grid_size   = grid_size
        self.render_mode = render

        if render:
            pygame.init()
            self.screen = pygame.display.set_mode(
                (grid_size * CELL_SIZE, grid_size * CELL_SIZE)
            )
            pygame.display.set_caption("Snake CNN DQN")
            self.font = pygame.font.SysFont("Arial", 20)

        self.reset()

    # ── Reset / Init ───────────────────────────────────────────────────────────

    def reset(self):
        mid = self.grid_size // 2
        self.direction      = Direction.RIGHT
        self.snake          = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]
        self.score          = 0
        self.steps_since_food = 0
        self._place_food()
        return self.get_state()

    def _place_food(self):
        body_set = set(self.snake)
        empty = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in body_set
        ]
        self.food = random.choice(empty) if empty else None   # None = board full

    # ── Direction helpers ──────────────────────────────────────────────────────

    def _turn_right(self, direction):
        cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        return cw[(cw.index(direction) + 1) % 4]

    def _turn_left(self, direction):
        cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        return cw[(cw.index(direction) - 1) % 4]

    def _get_next_cell(self):
        dr, dc = self.direction.value
        hr, hc = self.snake[0]
        return (hr + dr, hc + dc)

    # ── Collision ──────────────────────────────────────────────────────────────

    def _is_collision(self, pos):
        r, c = pos
        if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
            return True
        # Exclude tail: it vacates on the next tick (unless eating, but food
        # is never placed on the snake, so new_head ≠ food ∩ tail).
        return pos in self.snake[:-1]

    # ── Step ───────────────────────────────────────────────────────────────────

    def step(self, action):
        # 1. Apply relative action
        if action == 1:
            self.direction = self._turn_right(self.direction)
        elif action == 2:
            self.direction = self._turn_left(self.direction)

        # 2. Distance shaping baseline
        hr, hc = self.snake[0]
        fr, fc = self.food
        old_dist = abs(hr - fr) + abs(hc - fc)

        new_head = self._get_next_cell()
        self.steps_since_food += 1

        # 3. Termination: collision or starvation
        if self._is_collision(new_head) or self.steps_since_food > 100 * len(self.snake):
            if self.render_mode:
                self._render()
            return self.get_state(), -10, True

        # 4. Advance snake
        self.snake.insert(0, new_head)

        # 5. Food check
        if new_head == self.food:
            self.score += 1
            self.steps_since_food = 0
            reward = 10
            self._place_food()
            if self.food is None:          # every cell filled: perfect game
                if self.render_mode:
                    self._render()
                return self.get_state(), reward, True
        else:
            self.snake.pop()
            nr, nc = new_head
            new_dist = abs(nr - fr) + abs(nc - fc)
            reward = 1 if new_dist < old_dist else -1

        if self.render_mode:
            self._render()
        return self.get_state(), reward, False

    # ── State ──────────────────────────────────────────────────────────────────

    def get_state(self):
        """Returns np.ndarray shape (3, 20, 20), dtype float32.
        Ch0: head  Ch1: body (not head)  Ch2: food
        """
        board = np.zeros((3, self.grid_size, self.grid_size), dtype=np.float32)
        hr, hc = self.snake[0]
        board[0, hr, hc] = 1.0
        for r, c in self.snake[1:]:
            board[1, r, c] = 1.0
        if self.food is not None:
            fr, fc = self.food
            board[2, fr, fc] = 1.0
        return board

    # ── Flood fill helpers ─────────────────────────────────────────────────────

    def flood_fill_count(self, start_pos, exclude_tail=True):
        """BFS from start_pos; return number of reachable cells."""
        r, c = start_pos
        if self._is_wall(r, c):
            return 0

        body = set(tuple(p) for p in self.snake)
        if exclude_tail and len(self.snake) > 1:
            body.discard(tuple(self.snake[-1]))  # tail will vacate

        visited = {(r, c)}
        queue   = deque([(r, c)])
        while queue:
            cr, cc = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if (
                    0 <= nr < self.grid_size
                    and 0 <= nc < self.grid_size
                    and (nr, nc) not in visited
                    and (nr, nc) not in body
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return len(visited)

    def get_next_head(self, action):
        """Simulate head position for *action* without mutating state."""
        new_dir = self._apply_action(self.direction, action)
        dr, dc  = new_dir.value
        hr, hc  = self.snake[0]
        return (hr + dr, hc + dc)

    def _apply_action(self, direction, action):
        if action == 0:
            return direction
        if action == 1:
            return self._turn_right(direction)
        return self._turn_left(direction)

    def _is_wall(self, r, c):
        return not (0 <= r < self.grid_size and 0 <= c < self.grid_size)

    # ── Render ─────────────────────────────────────────────────────────────────

    def _render(self):
        self.screen.fill(BLACK)
        gs, cs = self.grid_size, CELL_SIZE
        n      = len(self.snake)

        # Grid lines
        for i in range(gs + 1):
            pygame.draw.line(self.screen, GRID_COLOR, (i*cs, 0),  (i*cs, gs*cs))
            pygame.draw.line(self.screen, GRID_COLOR, (0, i*cs),  (gs*cs, i*cs))

        # Food - bright red with white highlight dot
        if self.food is not None:
            fr, fc = self.food
            pygame.draw.rect(self.screen, FOOD_COLOR,
                             (fc*cs+2, fr*cs+2, cs-4, cs-4), border_radius=4)
            pygame.draw.circle(self.screen, (255, 200, 200),
                               (fc*cs + cs//3, fr*cs + cs//3), 3)

        # Snake - head → body gradient → distinct tail
        for i, (r, c) in enumerate(self.snake):
            if i == 0:
                color = (80, 255, 80)          # bright lime head
            elif i == n - 1:
                color = (0, 40, 10)          # teal tail - clearly distinct
            else:
                ratio = i / max(n - 1, 1)     # 0 at neck → 1 at tail
                g = int(190 - 130 * ratio)     # 190 → 60
                color = (0, g, 20)
            pygame.draw.rect(self.screen, color,
                             (c*cs+1, r*cs+1, cs-2, cs-2), border_radius=3)

        # Eyes on head - two small white dots offset in direction of travel
        hr, hc   = self.snake[0]
        dr, dc   = self.direction.value
        # Perpendicular offset for two eyes
        pr, pc   = dc, -dr          # rotate 90°
        cx       = hc*cs + cs//2
        cy       = hr*cs + cs//2
        fwd      = cs // 4          # forward offset
        side     = cs // 5          # sideways offset
        for sign in (+1, -1):
            ex = cx + dc*fwd + pc*side*sign
            ey = cy + dr*fwd + pr*side*sign
            pygame.draw.circle(self.screen, (255, 255, 255), (ex, ey), 3)
            pygame.draw.circle(self.screen, (0,   0,   0  ), (ex, ey), 1)

        # HUD
        txt = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(txt, (5, 5))
        pygame.display.flip()
