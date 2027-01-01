import os
import shutil
import subprocess
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "snake_fast"))
import engine as E  # noqa: E402
import solver as S  # noqa: E402


def test_loop_visits_every_cell_once_and_closes():
    cells = np.argsort(S.ORDER)
    assert sorted(S.ORDER) == list(range(400))
    for i in range(400):
        assert cells[(i + 1) % 400] in E.NBR[cells[i]]


def test_every_first_food_is_reached_and_the_board_filled():
    """Length 3 is the only length where the starvation limit (300) is below the
    longest walk (399), so try all 397 places the first food can be."""
    foods = np.array([c for c in range(400) if c not in (210, 209, 208)])
    out = S.play(397, 1, S.ORDER, foods)
    assert (out[:, 2] == E.WON).all() and (out[:, 0] == 397).all()


def test_a_thousand_random_games_all_win():
    r = S.play_games(1000, seed=99)
    assert (r["end"] == E.WON).all() and r["score"].min() == 397


def test_editing_the_engine_recompiles_the_solver(tmp_path):
    """numba alone would keep the solver's old compiled copy of the rules."""
    for f in ("engine.py", "solver.py"):
        shutil.copy(ROOT / "snake_fast" / f, tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_CACHE_DIR"}

    def score():
        code = "import solver; print(solver.play_games(1, 1)['score'][0])"
        return int(subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True,
                                  capture_output=True, text=True, timeout=100).stdout)
    assert score() == 397
    engine = tmp_path / "engine.py"
    engine.write_text(engine.read_text(encoding="utf-8").replace("st[SCORE] += 1", "st[SCORE] += 2"), encoding="utf-8")
    assert score() == 794
