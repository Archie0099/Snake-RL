"""Bugs found in the original code. Each of these fails on commit 663355b, except
test_search_cannot_foresee_the_next_food, which guards against a wrong fix."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, load

AZ_FOLDERS = ["snake_alphazero", "snake_hybrid"]
DQN_FOLDERS = ["dqn/v1", "dqn/v2"]


def full_cycle(n=20):
    """A closed loop through every cell of an n x n board (n even)."""
    cells = [(0, c) for c in range(n)]
    for r in range(1, n):
        cols = range(n - 1, 0, -1) if r % 2 else range(1, n)
        cells += [(r, c) for c in cols]
    return cells + [(r, 0) for r in range(n - 1, 0, -1)]


class StubNet:
    """Uniform priors and a fixed value, so search behaviour is exact."""
    def __init__(self, value=0.0):
        self.value = value

    def infer(self, states, device):
        n = len(states)
        return np.full((n, 3), 1 / 3), np.full(n, self.value)


@pytest.mark.parametrize("folder", AZ_FOLDERS)
def test_search_does_not_change_the_real_food_sequence(folder):
    core, mcts = load(folder, "snake_core", "mcts")
    plain, searched = core.SnakeSim(seed=7), core.SnakeSim(seed=7)
    mcts.MCTS(StubNet(), None, sims=16).run(searched, add_noise=False)
    foods = []
    for sim in (plain, searched):
        seq = []
        for _ in range(5):
            sim._place_food()
            seq.append(sim.food)
        foods.append(seq)
    assert foods[0] == foods[1]


@pytest.mark.parametrize("folder", AZ_FOLDERS)
def test_virtual_loss_does_not_leak_into_the_value_range(folder):
    core, mcts = load(folder, "snake_core", "mcts")
    seen = []

    class Spy(mcts.MinMaxStats):
        def update(self, v):
            seen.append(v)
            super().update(v)

    mcts.MinMaxStats = Spy
    mcts.MCTS(StubNet(), None, sims=64, batch=8).run(core.SnakeSim(seed=1), add_noise=False)
    # Early game, value 0 everywhere, no death within reach: nothing in the tree
    # can be worth less than a long run of -0.05 shaping steps.
    assert min(seen) > -1.0


@pytest.mark.parametrize("folder", DQN_FOLDERS)
def test_filling_the_board_ends_the_game_as_a_win(folder):
    sg = load(folder, "snake_game")
    game = sg.SnakeGame()
    loop = full_cycle()
    game.snake = loop[1:]                     # every cell but (0, 0)
    game.food = (0, 0)
    game.direction = sg.Direction.LEFT        # head is at (0, 1)
    _, reward, done = game.step(0)
    assert len(game.snake) == 400
    assert done and reward > 0


@pytest.mark.parametrize("script,folder", [("evaluate.py", "snake_alphazero")])
def test_scripts_find_their_weights_from_any_folder(script, folder, tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
    out = subprocess.run([sys.executable, str(ROOT / folder / script), "--games", "1", "--sims", "1"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert "UNTRAINED" not in out.stdout and "Loaded" in out.stdout


@pytest.mark.parametrize("folder", AZ_FOLDERS)
def test_search_cannot_foresee_the_next_food(folder):
    """The other way to get the RNG wrong: a clone that copies the real stream
    would know where the next food lands."""
    core = load(folder, "snake_core")
    same = 0
    for seed in range(40):
        sim = core.SnakeSim(seed=seed)
        clone = sim.clone()
        sim._place_food()
        clone._place_food()
        same += sim.food == clone.food
    assert same <= 3


def test_game_cut_off_by_the_step_cap_keeps_its_future_value():
    train = load("snake_alphazero", "train_az")
    train.MAX_GAME_STEPS = 5
    _, _, zs, _, steps, _ = train.selfplay_game(StubNet(value=8.0), None, 4, np.random.default_rng(0))
    assert steps == 5
    assert zs[-1] > 5.0                        # last reward + 0.99 * 8, not just the reward


def test_training_sidecar_round_trips_without_unpickling_code(tmp_path):
    train, aznet = load("snake_alphazero", "train_az", "aznet")
    net = aznet.PolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net(torch.zeros(1, 7, 20, 20))[0].sum().backward()
    opt.step()
    ckpt = str(tmp_path / "az.pth")
    train._save_train_state(ckpt, opt, [3, 4, 5], 50)
    fresh = torch.optim.Adam(net.parameters(), lr=1e-3)
    assert train._load_train_state(ckpt, fresh) == [3, 4, 5]
    assert fresh.state_dict()["state"]

    class Evil:
        def __reduce__(self):
            return (os.mkdir, (str(tmp_path / "pwned"),))
    torch.save({"optimizer": Evil(), "scores": []}, ckpt + ".train.pth")
    train._load_train_state(ckpt, fresh)
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("folder,module,names", [
    ("snake_alphazero", "train_az", ["CKPT_LATEST", "CKPT_BEST"]),
    ("snake_alphazero", "watch_az", ["CKPT_LATEST", "CKPT_BEST"]),
    ("snake_hybrid", "watch_hybrid", ["CKPT"]),
    ("dqn/v1", "main", ["BEST_MODEL_PATH"]),
    ("dqn/v1", "watch", ["BEST_MODEL_PATH"]),
    ("dqn/v2", "main", ["CKPT_LATEST", "CKPT_BEST", "OLD_MODEL"]),
    ("dqn/v2", "watch", ["CKPT_LATEST", "CKPT_BEST"]),
])
def test_weights_are_read_and_written_next_to_the_code(folder, module, names):
    """Training from another folder used to ignore the shipped model and start again."""
    mod = load(folder, module)
    for name in names:
        assert os.path.dirname(getattr(mod, name)) == str((ROOT / folder).resolve())
