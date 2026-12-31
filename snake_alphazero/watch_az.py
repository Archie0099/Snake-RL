"""
watch_az.py - watch the AlphaZero agent play, with live MCTS per move.

    python watch_az.py                 # 96 sims/move
    python watch_az.py --sims 200      # stronger, slower

Works even with NO checkpoint: an untrained net + search + legality
masking already plays respectably - that's the Phase-2 sanity check.

Controls:  ↑/= faster · ↓/- slower · Q/Esc quit
"""

import os
import argparse
import numpy as np
import torch
import pygame

from snake_core import SnakeSim, DIRS, GRID
from aznet import PolicyValueNet
from mcts import MCTS

HERE        = os.path.dirname(os.path.abspath(__file__))
CKPT_BEST   = os.path.join(HERE, "az_best.pth")
CKPT_LATEST = os.path.join(HERE, "az_latest.pth")
CELL = 30
SPEED_MIN, SPEED_MAX, SPEED_STEP = 1, 60, 3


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

    # Eyes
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


def watch():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=96)
    args = ap.parse_args()

    device = torch.device("cpu")
    net    = PolicyValueNet().to(device)
    net.eval()

    path = next((p for p in (CKPT_BEST, CKPT_LATEST) if os.path.exists(p)), None)
    if path:
        meta = net.load(path)
        print(f"Loaded {path}  (games trained: {meta.get('n_games', '?')}, "
              f"best mean-50: {meta.get('best_mean', 0):.1f})")
    else:
        print("No checkpoint — UNTRAINED network. You're watching pure "
              "search + legality masking (Phase-2 sanity check).")

    pygame.init()
    screen = pygame.display.set_mode((GRID*CELL, GRID*CELL))
    pygame.display.set_caption("Snake AlphaZero")
    font  = pygame.font.SysFont("Arial", 20)
    clock = pygame.time.Clock()
    fps   = 12
    best  = 0
    n     = 0
    rng   = np.random.default_rng()

    print("Controls:  ↑/↓ or +/- speed  |  Q / Esc quit")
    print(f"Speed: {fps} fps  |  {args.sims} sims/move\n")

    while True:
        sim   = SnakeSim()
        mcts  = MCTS(net, device, sims=args.sims, batch=8, rng=rng)
        n    += 1
        moves = 0

        while not sim.done:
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

            visits, value = mcts.run(sim, add_noise=False)
            sim.step(int(np.argmax(visits)))
            moves += 1

            draw(screen, font, sim,
                 f"Score: {sim.score}   V: {value:+.1f}")
            clock.tick(fps)

        best = max(best, sim.score)
        print(f"Game {n:4d} | Score {sim.score:3d} | Steps {moves:5d} | "
              f"Best {best:3d}")
        pygame.time.wait(600)


if __name__ == "__main__":
    watch()
