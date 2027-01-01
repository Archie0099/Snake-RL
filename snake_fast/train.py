"""
train.py - teach the agent from scratch by playing itself (PPO).

    python train.py --hours 2.5        # starts from random weights
    python train.py --hours 1 --resume

Reward: +1 per food, -1 for dying, +5 for filling the board, and a tiny cost per
move. Without that cost, circling for ever on a nearly full board is free while
going for the last foods is risky, and the agent learns to stall until it starves.
No examples, no teacher and no distance shaping. A new agent dies long before the board gets
crowded, so half of the new games start from longer positions the agent reached
itself earlier in training (see Positions). Writes to --out:
    agent.npz    best policy so far by test games (this is what plays)
    last.pt      network, optimiser and counters, for --resume (saved positions are
                 not kept, a resumed run collects new ones)
    history.jsonl  one line per report
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import engine as E
from evaluate import play_games
from net import Agent, export, load_weights

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA, LAMBDA, CLIP = 0.998, 0.97, 0.2
MAP_SENSORS = slice(7, 21)                  # inputs that need a search over the whole board
FOOD, DEATH, WIN = 1.0, -1.0, 5.0


def advantages(rew, val, done, last_val):
    """Generalised advantage estimation over a (steps, games) block."""
    adv, g = np.zeros_like(rew), np.zeros(rew.shape[1], np.float32)
    nxt = last_val
    for t in reversed(range(len(rew))):
        alive = 1.0 - done[t]
        g = rew[t] + GAMMA * nxt * alive - val[t] + GAMMA * LAMBDA * alive * g
        adv[t], nxt = g, val[t]
    return adv


class Positions:
    """Positions from the agent's own games, grouped by snake length. Drawing a
    length first and a position second gives rare long snakes as much practice as
    common short ones."""

    WIDTH, KEEP = 20, 256

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.groups = {}

    def save(self, games, count=24, min_len=60):
        for i in self.rng.permutation(np.flatnonzero(games.st[:, E.LEN] >= min_len))[:count]:
            group = self.groups.setdefault(int(games.st[i, E.LEN]) // self.WIDTH, [])
            item = games.stamp[i].copy(), games.body[i].copy(), games.st[i].copy()
            if len(group) < self.KEEP:
                group.append(item)
            else:
                group[self.rng.integers(self.KEEP)] = item

    def restart(self, games, i):
        """Put a saved position into slot i. False if there is none yet."""
        if not self.groups:
            return False
        group = self.groups[self.rng.choice(list(self.groups))]
        games.stamp[i], games.body[i], games.st[i] = group[self.rng.integers(len(group))]
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-every", type=float, default=12.0, help="minutes between tests of 64 full games")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--restarts", type=float, default=0.5, help="share of games started from saved positions")
    ap.add_argument("--move-cost", type=float, default=0.002)
    ap.add_argument("--no-map", action="store_true",
                    help="experiment: hide the path and flood-fill sensors, leaving only the local view")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f_agent, f_last, f_hist = (os.path.join(a.out, n) for n in ("agent.npz", "last.pt", "history.jsonl"))

    torch.manual_seed(a.seed)
    agent = Agent()
    if a.no_map:                                # so the saved network ignores them too
        agent.policy[0].weight.data[:, MAP_SENSORS] = 0.0
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    spent, frames, best = 0.0, 0, -1.0
    if a.resume and os.path.exists(f_last):
        ck = torch.load(f_last, weights_only=True)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        spent, frames, best = ck["spent"], ck["frames"], ck["best"]
    games = E.Games(a.games, seed=a.seed + int(spent))
    shape = (a.steps, a.games)
    X = np.zeros(shape + (3, E.N_FEAT), np.float32)
    LEG = np.zeros(shape + (3,), np.bool_)
    ACT, LOGP = np.zeros(shape, np.int64), np.zeros(shape, np.float32)
    VAL, REW, DONE = (np.zeros(shape, np.float32) for _ in range(3))
    recent, t0, budget = [], time.time() - spent, a.hours * 3600
    pool, coin = Positions(a.seed), np.random.default_rng(a.seed)
    fresh = np.ones(a.games, bool)              # only full games count in the log
    last_report = last_test = time.time()
    trained = None                              # seconds of training, set once it is over

    def save():
        torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(),
                    "spent": trained or time.time() - t0, "frames": frames, "best": best}, f_last)

    def test():
        """Score 64 full games and keep the agent if it is the best so far. No time
        limit: that would hide how the longest games finish."""
        nonlocal best
        tmp = os.path.join(a.out, "candidate.npz")
        export(agent, tmp)
        r = play_games(load_weights(tmp), 64, seed=12345)
        score = round(float(r["score"].mean()), 1)
        if score > best:
            best = score
            export(agent, f_agent, frames=frames, test=best)
        return dict(test=score, test_won=int((r["end"] == E.WON).sum()))

    try:
        while time.time() - t0 < budget:
            left = max(0.0, 1.0 - (time.time() - t0) / budget)
            for g in opt.param_groups:
                g["lr"] = a.lr * (0.05 + 0.95 * left)
            ent_coef = 0.001 + 0.009 * left

            # play
            for t in range(a.steps):
                x, legal = games.observe()
                if a.no_map:
                    x[:, :, MAP_SENSORS] = 0.0
                X[t], LEG[t] = x, legal
                with torch.no_grad():
                    logp, v = agent(torch.from_numpy(X[t]), torch.from_numpy(LEG[t]))
                    act = torch.multinomial(logp.exp(), 1)
                ACT[t], LOGP[t], VAL[t] = act[:, 0].numpy(), logp.gather(1, act)[:, 0].numpy(), v.numpy()
                ate, done = games.step(ACT[t])
                REW[t] = FOOD * ate - a.move_cost + np.where(done == E.WON, WIN, np.where(done > 0, DEATH, 0.0))
                DONE[t] = done > 0
                over = done > 0
                recent += [(int(s), int(d)) for s, d in zip(games.final_score[over & fresh], done[over & fresh])]
                for i in np.flatnonzero(over):
                    fresh[i] = not (coin.random() < a.restarts and pool.restart(games, i))
            pool.save(games)
            x, legal = games.observe()
            if a.no_map:
                x[:, :, MAP_SENSORS] = 0.0
            with torch.no_grad():
                last_v = agent(torch.from_numpy(x), torch.from_numpy(legal))[1].numpy()
            frames += a.steps * a.games
            adv = advantages(REW, VAL, DONE, last_v)
            ret = adv + VAL

            # learn
            flat = [torch.from_numpy(z.reshape((-1,) + z.shape[2:])) for z in (X, LEG, ACT, LOGP, adv, ret)]
            n = len(flat[0])
            for _ in range(a.epochs):
                for idx in torch.randperm(n).split(a.batch):
                    bx, bl, ba, bp, bd, br = (z[idx] for z in flat)
                    logp, v = agent(bx, bl)
                    ratio = (logp.gather(1, ba[:, None])[:, 0] - bp).exp()
                    bd = (bd - bd.mean()) / (bd.std() + 1e-8)
                    pg = -torch.min(ratio * bd, ratio.clamp(1 - CLIP, 1 + CLIP) * bd).mean()
                    ent = -(logp.exp() * logp).sum(1).mean()
                    loss = pg + 0.005 * (v - br).pow(2).mean() - ent_coef * ent
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    opt.step()

            now = time.time()
            if now - last_report > 60:
                last_report = now
                recent = recent[-400:]
                s = [r[0] for r in recent] or [0]
                row = dict(min=round((now - t0) / 60, 1), frames=frames, mean=round(float(np.mean(s)), 1),
                           max=max(s), longest=max(pool.groups, default=0) * pool.WIDTH, entropy=round(ent.item(), 3),
                           starved=sum(r[1] == E.STARVED for r in recent), won=sum(r[1] == E.WON for r in recent))
                if now - last_test > a.test_every * 60:
                    last_test = now
                    row.update(test())
                    save()
                with open(f_hist, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
        trained = time.time() - t0              # a resumed run should not pay for this last test
        print("final test", test())
    except KeyboardInterrupt:
        if not os.path.exists(f_agent):
            export(agent, f_agent, frames=frames)
        print("stopped, progress saved")
    save()


if __name__ == "__main__":
    main()
