import json
import subprocess
import sys

import numpy as np
import torch

from conftest import ROOT

sys.path.insert(0, str(ROOT / "snake_fast"))
import engine as E  # noqa: E402
import evaluate as V  # noqa: E402
import net  # noqa: E402
import train  # noqa: E402


def positions(n=128, moves=60):
    g, rng = E.Games(n, seed=3), np.random.default_rng(3)
    for _ in range(moves):
        x, legal = g.observe()
        g.step(np.argmax(legal * rng.random(legal.shape), 1))
    x, legal = g.observe()
    return x.copy(), legal.copy()


def test_compiled_network_matches_pytorch(tmp_path):
    torch.manual_seed(1)
    agent = net.Agent()
    torch.nn.init.normal_(agent.policy[-1].weight)
    net.export(agent, tmp_path / "a.npz")
    w = net.load_weights(tmp_path / "a.npz")
    x, legal = positions()
    want = agent.policy(torch.from_numpy(x)).squeeze(-1).detach().numpy()
    got = np.empty(3, np.float32)
    for i in range(len(x)):
        net.score_moves(x[i], legal[i], w, got)
        assert np.allclose(got[legal[i]], want[i][legal[i]], atol=1e-4)
        assert (got[~legal[i]] < -1e8).all()


def test_policy_never_picks_an_illegal_move_and_survives_dead_ends():
    x, legal = (torch.from_numpy(z) for z in positions())
    legal[0] = False                                   # boxed in: no legal move at all
    logp, value = net.Agent()(x, legal)
    assert torch.isfinite(logp[0]).all() and torch.isfinite(value).all()
    assert (logp.exp()[1:][~legal[1:]] < 1e-6).all()


def test_advantages_match_the_definition():
    rng = np.random.default_rng(0)
    T, B = 9, 4
    rew, val = rng.normal(size=(T, B)), rng.normal(size=(T, B))
    done, last = (rng.random((T, B)) < 0.2).astype(float), rng.normal(size=B)
    got = train.advantages(rew, val, done, last)
    for b in range(B):
        for t in range(T):
            total, weight = 0.0, 1.0
            for k in range(t, T):
                nxt = last[b] if k == T - 1 else val[k + 1, b]
                total += weight * (rew[k, b] + train.GAMMA * nxt * (1 - done[k, b]) - val[k, b])
                if done[k, b]:
                    break
                weight *= train.GAMMA * train.LAMBDA
            assert abs(total - got[t, b]) < 1e-9


def test_games_are_scored_once_and_reproducible():
    w = V.random_weights()
    a, b = V.play_games(w, 8, seed=4), V.play_games(w, 8, seed=4)
    assert (a["end"] > 0).all()
    assert (a["score"] == b["score"]).all() and (a["steps"] == b["steps"]).all()


def test_training_runs_saves_and_resumes(tmp_path):
    def run(*extra):
        subprocess.run([sys.executable, str(ROOT / "snake_fast" / "train.py"), "--games", "16", "--steps", "16",
                        "--batch", "64", "--out", str(tmp_path), *extra], check=True, capture_output=True, timeout=100)
        assert (tmp_path / "agent.npz").exists()       # even a very short run leaves an agent
        return torch.load(tmp_path / "last.pt", weights_only=True)
    first = run("--hours", "0.001")
    second = run("--hours", str(first["spent"] / 3600 + 0.001), "--resume")
    assert second["frames"] > first["frames"] > 0


def test_saved_positions_are_copies_and_restart_exactly():
    g = E.Games(32, seed=8)
    pool = train.Positions(0)
    assert not pool.restart(g, 0)
    pool.save(g, min_len=3)
    x, _ = g.observe()
    x = x.copy()
    for _ in range(50):
        g.step(np.argmax(g.observe()[1], 1))
    assert pool.restart(g, 0)
    again, _ = g.observe()
    assert any((again[0] == row).all() for row in x)   # playing on did not touch the copy


def test_no_map_agent_really_cannot_see_the_map_sensors(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "snake_fast" / "train.py"), "--games", "16", "--steps", "16",
                    "--batch", "64", "--hours", "0.001", "--no-map", "--out", str(tmp_path)],
                   check=True, capture_output=True, timeout=100)
    weights = torch.load(tmp_path / "last.pt", weights_only=True)["agent"]["policy.0.weight"]
    assert (weights[:, train.MAP_SENSORS] == 0).all() and (weights[:, :7] != 0).any()


def test_final_test_is_not_counted_as_training_time(tmp_path, monkeypatch):
    """Otherwise a resumed run can find its time already used up and learn nothing.
    A fake clock makes this exact: each look takes 0.01 s, the final test 1000 s."""
    class Clock:
        now = 0.0

        @classmethod
        def time(cls):
            cls.now += 0.01
            return cls.now

    def slow_test(w, n, seed):
        Clock.now += 1000
        return dict(score=np.zeros(n), end=np.zeros(n))
    monkeypatch.setattr(train, "time", Clock)
    monkeypatch.setattr(train, "play_games", slow_test)
    monkeypatch.setattr(sys, "argv", ["train.py", "--games", "16", "--steps", "16", "--batch", "64",
                                      "--hours", "0.0001", "--out", str(tmp_path)])
    train.main()
    assert Clock.now > 1000
    assert torch.load(tmp_path / "last.pt", weights_only=True)["spent"] < 10
