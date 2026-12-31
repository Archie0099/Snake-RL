"""Shared helpers. Each project folder has modules with the same names (mcts,
snake_game, watch ...), so tests load them by path under a private name."""
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
# SNAKE_ROOT lets the same tests run against another checkout, which is how the
# regression tests are shown to fail on the old code.
ROOT = Path(os.environ.get("SNAKE_ROOT", Path(__file__).resolve().parents[1]))
_LOCAL = ("snake_core", "aznet", "mcts", "train_az", "evaluate", "watch_az",
          "watch_hybrid", "snake_game", "agent", "model", "trainer", "watch", "main")


def load(folder, *names):
    """Import modules from one project folder, isolated from the other folders."""
    for n in _LOCAL:
        sys.modules.pop(n, None)
    path = str(ROOT / folder)
    sys.path.insert(0, path)
    try:
        mods = [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(path)
        for n in _LOCAL:
            sys.modules.pop(n, None)
    return mods[0] if len(mods) == 1 else mods
