"""
watch_hybrid.py - AlphaZero brain + DQN flood-fill safety net.

THE FUSION:
  • The AlphaZero network + MCTS choose the move (the learned "brain").
  • A flood-fill safety net VETOES any move that would trap the snake in a
    pocket smaller than its own body - the same guard from the DQN project.

Pure AlphaZero (~55 full strength) dies mainly from late-game self-traps the
value head doesn't see far enough to avoid. The safety net removes exactly
those deaths, so the learned agent can stretch much longer. The brain still
drives; the net just catches it.

This folder is SELF-CONTAINED: it has its own copies of aznet.py / mcts.py /
snake_core.py / az_best.pth. It does NOT touch the dqn/ or snake_alphazero/
projects. To use a freshly-trained net, copy a newer az_best.pth in here.

    python watch_hybrid.py                 # 48 sims/move (default)
    python watch_hybrid.py --sims 96       # stronger, slower
    python watch_hybrid.py --sims 24       # smoother to watch

Controls:  ↑/= faster · ↓/- slower · Q/Esc quit
HUD:  Score · V: (the net's own future-score estimate) · [SAFE] when the
      safety net overrode the brain's pick this move.
"""

import os
import argparse
from collections import deque

import numpy as np
import torch
import pygame

from snake_core import SnakeSim, DIRS, GRID
from aznet import PolicyValueNet
from mcts import MCTS

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "az_best.pth")
CELL = 30
SPEED_MIN, SPEED_MAX, SPEED_STEP = 1, 120, 3


# ── Flood-fill safety net (from the DQN project) ────────────────────────────────

def flood_fill_count(snake, start, exclude_tail=True):
    """BFS reachable-cell count from `start`, blocked by the snake body.
    exclude_tail=True assumes the tail vacates next tick (a normal move);
    pass False when the evaluated move EATS (snake grows, tail stays)."""
    r, c = start
    if not (0 <= r < GRID and 0 <= c < GRID):
        return 0
    body = set(snake)
    if exclude_tail and len(snake) > 1:
        body.discard(snake[-1])
    if start in body:
        return 0
    visited = {start}
    queue = deque([start])
    while queue:
        cr, cc = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if (0 <= nr < GRID and 0 <= nc < GRID
                    and (nr, nc) not in visited and (nr, nc) not in body):
                visited.add((nr, nc))
                queue.append((nr, nc))
    return len(visited)


def choose_action(sim, mcts):
    """AlphaZero picks; flood-fill vetoes traps.
    Returns (action, value, overridden)."""
    visits, value = mcts.run(sim, add_noise=False)
    mcts_top = int(np.argmax(visits))

    L = len(sim.snake)
    fatal = sim.fatal_mask()
    space = []
    for a in (0, 1, 2):
        if fatal[a]:
            space.append(-1)
            continue
        nh = sim.next_head(a)
        eats = (nh == sim.food)
        space.append(flood_fill_count(sim.snake, nh, exclude_tail=not eats))

    # "Safe" = not immediately fatal AND leaves at least body-length of room.
    safe = [a for a in (0, 1, 2) if not fatal[a] and space[a] >= L]
    if safe:
        # Among safe moves, trust the brain's ranking (MCTS visit counts).
        action = max(safe, key=lambda a: visits[a])
    else:
        # No safe move - least-bad: keep the most space; if all fatal, brain's pick.
        nonfatal = [a for a in (0, 1, 2) if not fatal[a]]
        action = max(nonfatal, key=lambda a: space[a]) if nonfatal else mcts_top

    return action, value, (action != mcts_top)


# ── Rendering (same style as watch_az.py) ───────────────────────────────────────

def draw(screen, font, sim, score_txt):
    screen.fill((0, 0, 0))
    cs = CELL
    for i in range(GRID + 1):
        pygame.draw.line(screen, (30, 30, 30), (i*cs, 0), (i*cs, GRID*cs))
        pygame.draw.line(screen, (30, 30, 30), (0, i*cs), (GRID*cs, i*cs))
    if sim.food:
        fr, fc = sim.food
        pygame.draw.rect(screen, (220, 50, 50),
                         (fc*cs+2, fr*cs+2, cs-4, cs-4), border_radius=4)
        pygame.draw.circle(screen, (255, 200, 200),
                           (fc*cs + cs//3, fr*cs + cs//3), 3)
    n = len(sim.snake)
    for i, (r, c) in enumerate(sim.snake):
        if i == 0:
            color = (80, 255, 80)
        elif i == n - 1:
            color = (0, 40, 10)
        else:
            ratio = i / max(n - 1, 1)
            color = (0, int(190 - 130 * ratio), 20)
        pygame.draw.rect(screen, color,
                         (c*cs+1, r*cs+1, cs-2, cs-2), border_radius=3)
    hr, hc = sim.snake[0]
    dr, dc = DIRS[sim.dir_idx]
    pr, pc = dc, -dr
    cx, cy = hc*cs + cs//2, hr*cs + cs//2
    for sign in (+1, -1):
        ex = cx + dc*(cs//4) + pc*(cs//5)*sign
        ey = cy + dr*(cs//4) + pr*(cs//5)*sign
        pygame.draw.circle(screen, (255, 255, 255), (ex, ey), 3)
        pygame.draw.circle(screen, (0, 0, 0), (ex, ey), 1)
    screen.blit(font.render(score_txt, True, (255, 255, 255)), (5, 5))
    pygame.display.flip()


# ── Main ────────────────────────────────────────────────────────────────────────

def watch():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=48,
                    help="MCTS simulations per move (default 48)")
    args = ap.parse_args()

    device = torch.device("cpu")
    net = PolicyValueNet().to(device)
    net.eval()
    if os.path.exists(CKPT):
        meta = net.load(CKPT)
        print(f"Loaded {CKPT}  (games trained: {meta.get('n_games', '?')}, "
              f"best mean-50: {meta.get('best_mean', 0):.1f})")
    else:
        print("No az_best.pth here - copy one from ../snake_alphazero/. "
              "Running an UNTRAINED net (still safe via the flood-fill net).")

    pygame.init()
    screen = pygame.display.set_mode((GRID*CELL, GRID*CELL))
    pygame.display.set_caption("Snake - AlphaZero + Flood-Fill Safety (hybrid)")
    font = pygame.font.SysFont("Arial", 20)
    clock = pygame.time.Clock()
    fps = 15
    best = 0
    n = 0
    rng = np.random.default_rng()

    print("Controls:  up/down or +/- speed  |  Q / Esc quit")
    print(f"Speed: {fps} fps  |  {args.sims} sims/move  |  AlphaZero brain + flood-fill safety\n")

    while True:
        sim = SnakeSim()
        mcts = MCTS(net, device, sims=args.sims, batch=8, rng=rng)
        n += 1
        moves = saves = 0

        while not sim.done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        pygame.quit(); return
                    elif event.key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS):
                        fps = min(fps + SPEED_STEP, SPEED_MAX); print(f"Speed: {fps} fps")
                    elif event.key in (pygame.K_DOWN, pygame.K_MINUS):
                        fps = max(fps - SPEED_STEP, SPEED_MIN); print(f"Speed: {fps} fps")

            action, value, overridden = choose_action(sim, mcts)
            saves += int(overridden)
            sim.step(action)
            moves += 1

            draw(screen, font, sim,
                 f"Score: {sim.score}   V:{value:+.1f}"
                 f"{'   [SAFE]' if overridden else ''}")
            clock.tick(fps)

        best = max(best, sim.score)
        print(f"Game {n:4d} | Score {sim.score:3d} | Steps {moves:5d} | "
              f"safety-saves {saves:4d} | Best {best:3d}", flush=True)
        pygame.time.wait(600)


if __name__ == "__main__":
    watch()
