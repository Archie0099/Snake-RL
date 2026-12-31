import os
import torch
import numpy as np
import pygame
from collections import deque
from snake_game import SnakeGame, Direction
from model import CNNQNet

HERE        = os.path.dirname(os.path.abspath(__file__))
CKPT_BEST   = os.path.join(HERE, "checkpoint_best.pth")
CKPT_LATEST = os.path.join(HERE, "checkpoint_latest.pth")
SPEED_MIN, SPEED_MAX, SPEED_STEP = 5, 3000, 10
DESPERATION_RATIO = 0.55   # after 55% of timeout budget, force food-seeking


# ── BFS utilities ──────────────────────────────────────────────────────────────

def _bfs_action(game, target, blocked=None):
    """BFS shortest path from head to target. Returns relative action or None."""
    head = game.snake[0]
    if head == target:
        return None
    if blocked is None:
        blocked = set(tuple(p) for p in game.snake[:-1])

    queue   = deque([(head, None)])
    visited = {head}
    n       = game.grid_size

    while queue:
        pos, first_d = queue.popleft()
        r, c = pos
        for d in Direction:
            dr, dc = d.value
            npos   = (r+dr, c+dc)
            nr, nc = npos
            if not (0 <= nr < n and 0 <= nc < n): continue
            if npos in visited or npos in blocked:  continue
            fd = d if first_d is None else first_d
            if npos == target:
                cur = game.direction
                if fd == cur:                    return 0
                if fd == game._turn_right(cur):  return 1
                return 2
            visited.add(npos)
            queue.append((npos, fd))
    return None


def _reachable(game, start, target, blocked):
    """BFS reachability check."""
    if start == target:
        return True
    queue = deque([start])
    vis   = {start}
    n     = game.grid_size
    while queue:
        r, c = queue.popleft()
        for d in Direction:
            dr, dc = d.value
            npos   = (r+dr, c+dc)
            nr, nc = npos
            if not (0 <= nr < n and 0 <= nc < n): continue
            if npos in vis or npos in blocked:      continue
            if npos == target:                      return True
            vis.add(npos)
            queue.append(npos)
    return False


def _space_counts(game):
    """Reachable-cell count for each of the 3 actions (eat-aware)."""
    body_set = set(tuple(p) for p in game.snake[:-1])
    space    = []
    for a in (0, 1, 2):
        nr, nc = game.get_next_head(a)
        if game._is_wall(nr, nc) or (nr, nc) in body_set:
            space.append(-1)
        else:
            # Eating means the tail does NOT vacate this tick.
            eats = (nr, nc) == game.food
            space.append(game.flood_fill_count((nr, nc), exclude_tail=not eats))
    return space


# ── Smart action ───────────────────────────────────────────────────────────────

def _smart_action(board, game, model, device):
    """
    Three-tier decision hierarchy:

    Tier 1 - BFS to food (if safe, or desperate)
        Safe = tail still reachable after eating (prevents late-game traps).
        Desperate = 55%+ of timeout used → eat now regardless, or die anyway.

    Tier 2 - Maximize accessible space
        Among valid moves, pick the one with the most reachable cells via
        flood fill. Ties broken by CNN Q-values (learned intuition).

    Tier 3 - Least bad
        All moves are unsafe. Pick the one that keeps the most space.
    """
    tail         = game.snake[-1]
    food         = game.food
    snake_length = len(game.snake)
    timeout      = 100 * snake_length
    desperate    = game.steps_since_food > DESPERATION_RATIO * timeout

    # ── Tier 1: Go to food ────────────────────────────────────────────────────
    food_action = _bfs_action(game, food)
    if food_action is not None:
        if desperate:
            # Running out of time - eat now or die from timeout
            return food_action

        new_head       = game.get_next_head(food_action)
        blocked_after  = set(tuple(p) for p in game.snake[:-1]) | {tuple(new_head)}
        tail_reachable = _reachable(game, new_head, tail, blocked_after)
        if tail_reachable:
            return food_action

    # ── Tier 2: Maximize accessible space ────────────────────────────────────
    space      = _space_counts(game)
    best_space = max(space)
    if best_space > 0:
        candidates = [a for a in (0, 1, 2) if space[a] == best_space]
        if len(candidates) == 1:
            return candidates[0]
        # Tie-break: CNN picks among equally-good moves
        with torch.no_grad():
            t = torch.tensor(board, dtype=torch.float32).unsqueeze(0).to(device)
            q = model(t).squeeze(0).cpu().numpy()
        return max(candidates, key=lambda a: q[a])

    # ── Tier 3: Least bad (all unsafe) ───────────────────────────────────────
    valid = [a for a in (0, 1, 2) if space[a] >= 0]
    if valid:
        return max(valid, key=lambda a: space[a])
    return 0


# ── Main ───────────────────────────────────────────────────────────────────────

def watch():
    device = torch.device("cpu")
    model  = CNNQNet().to(device)

    path = next((p for p in (CKPT_BEST, CKPT_LATEST) if os.path.exists(p)), None)
    if path is None:
        print("No checkpoint found (checkpoint_best.pth / checkpoint_latest.pth).")
        print("Train first:  python main.py")
        return
    meta = model.load(path)
    model.eval()
    if meta:
        print(f"Loaded {path}  (games={meta.get('n_games', '?')}, "
              f"best mean-100={meta.get('best_mean', 0):.1f}, "
              f"best={meta.get('best_score', '?')})")

    game  = SnakeGame(render=True)
    clock = pygame.time.Clock()
    fps   = 15
    best  = 0
    n     = 0

    # Loop detector: position-based as a safety net (covers edge cases)
    pos_history = deque(maxlen=40)

    print("Controls:  ↑/↓  or  +/-  to change speed  |  Q / Esc to quit")
    print(f"Speed: {fps} fps\n")

    while True:
        board = game.reset()
        n    += 1
        pos_history.clear()

        while True:
            # ── Input ─────────────────────────────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        pygame.quit(); return
                    elif event.key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS):
                        fps = min(fps + SPEED_STEP, SPEED_MAX)
                        print(f"Speed: {fps} fps")
                    elif event.key in (pygame.K_DOWN, pygame.K_MINUS):
                        fps = max(fps - SPEED_STEP, SPEED_MIN)
                        print(f"Speed: {fps} fps")

            # ── Safety-net loop detector ──────────────────────────────────────
            head = game.snake[0]
            pos_history.append(head)
            # If same position appears 5+ times in last 40 steps without
            # the desperation mode triggering: force a break-out
            if pos_history.count(head) >= 5:
                space = _space_counts(game)
                # Prefer the safe non-straight move with the most space
                non_straight = [a for a in (1, 2) if space[a] > 0]
                action = max(non_straight, key=lambda a: space[a]) \
                         if non_straight else int(np.argmax(space))
                pos_history.clear()
            else:
                action = _smart_action(board, game, model, device)

            board, _, done = game.step(action)
            clock.tick(fps)

            if done:
                if game.score > best:
                    best = game.score
                print(f"Game {n:4d} | Score {game.score:3d} | Best {best:3d}")
                pos_history.clear()
                pygame.time.wait(500)
                break


if __name__ == "__main__":
    watch()
