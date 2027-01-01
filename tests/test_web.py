"""The browser port (web/engine.js) must see, score and play like snake_fast."""
import json
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT
from test_fast_engine import place
from test_regressions import full_cycle

sys.path.insert(0, str(ROOT / "snake_fast"))
sys.path.insert(0, str(ROOT / "web"))
import engine as E  # noqa: E402
import net  # noqa: E402
import solver  # noqa: E402
from export_web import KEYS, payload  # noqa: E402

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

SCRIPT = r"""
const E = require(process.argv[2]);
const job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const w = E.loadWeights(job.weights);
const positions = job.positions.map(p => {
  const g = E.fromCells(p.cells, p.dir, p.food, p.since);
  const f = E.features(g, w.win);
  const scores = E.scoreMoves(f.x, f.legal, w);
  return {x: Array.from(f.x), legal: f.legal, scores, solver: E.solverMove(g),
          untouched: E.snake(g).join() === p.cells.join()};
});
const games = job.games.map(game => {
  const g = E.newGame(undefined, game.foods[0]);
  let meals = 0;
  return game.moves.map((a, i) => {
    meals += E.step(g, a, meals + 1 < game.foods.length ? game.foods[meals + 1] : -1);
    const f = g.done ? null : E.features(g, w.win);
    return {cells: E.snake(g), score: g.score, done: g.done, food: g.food, since: g.since,
            x: f && i % 37 === 0 ? Array.from(f.x) : null};
  });
});
process.stdout.write(JSON.stringify({positions, games}));
"""


def make_weights():
    """Random weights in the agent's shapes: the test must not depend on a trained file."""
    rng = np.random.default_rng(0)
    shapes = ((64, E.N_FEAT), (64,), (64, 64), (64,), (1, 64), (1,))
    return tuple((rng.standard_normal(s) * 0.2).astype(np.float32) for s in shapes)


def cells_of(game):
    return [r * 20 + c for r, c in game.snake()]


def snapshot(game, weights):
    """What Python sees and decides in the current position of game 0."""
    x, legal = game.observe()
    scores = np.empty(3, np.float32)
    net.score_moves(x[0], legal[0], weights, scores)
    return dict(x=x[0].ravel().copy(), legal=legal[0].tolist(), scores=scores.copy(),
                solver=int(solver.solver_move(game.body[0], game.st[0], solver.ORDER)))


def state_of(game):
    return dict(cells=cells_of(game), dir=int(game.st[0, E.DIR]), food=int(game.st[0, E.FOOD]),
                since=int(game.st[0, E.SINCE]))


def long_positions(rng, n):
    """Long snakes laid along the loop through every cell."""
    loop, game = full_cycle(), E.Games(1, seed=3)
    for i in range(n):
        k, length = rng.randrange(400), rng.choice([rng.randrange(20, 399), 399, 398])
        cells = [loop[(k - j) % 400] for j in range(length)]
        step = (cells[0][0] - cells[1][0], cells[0][1] - cells[1][1])
        direction = [(0, 1), (1, 0), (0, -1), (-1, 0)].index(step)
        food = rng.choice(loop) if length == 400 else rng.choice([c for c in loop if c not in set(cells)])
        place(game, cells, direction, food)
        game.st[0, E.SINCE] = rng.randrange(0, 100 * length)
        yield game


def played_positions(rng, n):
    """Positions reached by real play: mostly the solver, some random turns for odd shapes."""
    game, seen = E.Games(1, seed=4), 0
    wander = 0.3
    while seen < n:
        _, legal = game.observe()
        ok = [a for a in range(3) if legal[0, a]]
        if not ok:
            E.reset(game.stamp[0], game.body[0], game.st[0])
            wander = rng.choice([0.02, 0.1, 0.4])
            continue
        best = solver.solver_move(game.body[0], game.st[0], solver.ORDER)
        a = rng.choice(ok) if rng.random() < wander or best not in ok else best
        if rng.random() < 0.08:
            seen += 1
            yield game
        E.step(game.stamp[0], game.body[0], game.st[0], int(a), -1)
        if game.st[0, E.DONE]:
            E.reset(game.stamp[0], game.body[0], game.st[0])


def recorded_game(rng, kind):
    """A Python game with its food sequence, to be replayed in JavaScript."""
    game = E.Games(1, seed=rng.randrange(1000))
    E.reset(game.stamp[0], game.body[0], game.st[0])
    foods, moves, states = [int(game.st[0, E.FOOD])], [], []
    while not game.st[0, E.DONE] and len(moves) < 700:
        if kind == "solver":
            a = int(solver.solver_move(game.body[0], game.st[0], solver.ORDER))
        elif kind == "circle":
            a = 1                                  # turns right for ever and starves
        else:
            _, legal = game.observe()
            ok = [i for i in range(3) if legal[0, i]]
            a = rng.choice(ok) if ok and rng.random() < 0.97 else rng.randrange(3)
        ate = E.step(game.stamp[0], game.body[0], game.st[0], a, -1)
        if ate:
            foods.append(int(game.st[0, E.FOOD]))
        moves.append(a)
        step = dict(cells=cells_of(game), score=int(game.st[0, E.SCORE]), done=int(game.st[0, E.DONE]),
                    food=int(game.st[0, E.FOOD]), since=int(game.st[0, E.SINCE]), x=None)
        if not step["done"] and (len(moves) - 1) % 37 == 0:
            step["x"] = game.observe()[0][0].ravel().copy()
        states.append(step)
    if kind == "circle":
        foods = foods[:1]
    return dict(foods=foods, moves=moves), states


@needs_node
def test_javascript_matches_python(tmp_path):
    rng, weights = random.Random(11), make_weights()
    inputs, expected = [], []
    # both generators reuse one game, so record each position as it is produced
    for game in long_positions(rng, 150):
        inputs.append(state_of(game))
        expected.append(snapshot(game, weights))
    for game in played_positions(rng, 150):
        inputs.append(state_of(game))
        expected.append(snapshot(game, weights))
    games = [recorded_game(rng, k) for k in ["solver"] * 3 + ["random"] * 6 + ["circle"]]

    script = tmp_path / "check.js"
    script.write_text(SCRIPT, encoding="utf-8")
    job = dict(weights=payload(dict(zip(KEYS, weights))), positions=inputs, games=[g for g, _ in games])
    run = subprocess.run([NODE, str(script), str(ROOT / "web" / "engine.js")], input=json.dumps(job),
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)

    assert len(got["positions"]) == len(expected) == 300
    for i, (js, py) in enumerate(zip(got["positions"], expected)):
        assert js["untouched"], i
        assert js["legal"] == py["legal"], i
        assert js["solver"] == py["solver"], i
        np.testing.assert_allclose(js["x"], py["x"], rtol=0, atol=1e-4, err_msg=f"sensors, position {i}")
        np.testing.assert_allclose(js["scores"], py["scores"], rtol=1e-6, atol=1e-4, err_msg=f"scores, {i}")

    ends = set()
    for (_, states), js_states in zip(games, got["games"]):
        assert len(states) == len(js_states)
        for n, (py, js) in enumerate(zip(states, js_states)):
            for key in ("cells", "score", "done", "since"):
                assert js[key] == py[key], (key, n)
            if not py["done"]:
                assert js["food"] == py["food"], n
            if py["x"] is not None:
                np.testing.assert_allclose(js["x"], py["x"], rtol=0, atol=1e-4)
        ends.add(states[-1]["done"])
    assert {E.DIED, E.STARVED} <= ends


@needs_node
def test_javascript_solver_fills_the_board(tmp_path):
    script = tmp_path / "fill.js"
    script.write_text(
        "const E = require(process.argv[2]); const g = E.newGame(() => 0.5);"
        "while (!g.done) E.step(g, E.solverMove(g), -1, () => 0.5);"
        "console.log(g.done, g.score);", encoding="utf-8")
    run = subprocess.run([NODE, str(script), str(ROOT / "web" / "engine.js")],
                         capture_output=True, text=True, timeout=30)
    assert run.stdout.split() == [str(E.WON), "397"], run.stderr


def test_shipped_weights_fit_the_sensors():
    text = (ROOT / "web" / "weights.js").read_text(encoding="ascii")
    data = json.loads(re.search(r"window\.SNAKE_WEIGHTS = (\{.*\});", text).group(1))
    assert (data["nFeat"], data["win"]) == (E.N_FEAT, E.WIN)


def test_page_needs_no_network():
    for path in (ROOT / "web").glob("*"):
        if path.suffix in (".html", ".css", ".js"):
            text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            assert not re.search(r"https?://|\bfetch\(|XMLHttpRequest|type=\"module\"", text), path.name


@needs_node
def test_moves_are_played_as_often_as_the_policy_says():
    """pick() must follow the probabilities and never choose a move with none."""
    js = """
      const fs = require('fs'); global.window = global;
      (0, eval)(fs.readFileSync(process.argv[1], 'utf8'));
      const E = window.SnakeEngine, n = 10000, out = [];
      for (const p of [[.7,.2,.1],[0,1,0],[.5,0,.5],[0,0,1],[.25,.75,0],[0,0,0]]) {
        const c = [0,0,0];
        for (let i = 0; i < n; i++) c[E.pick(p, i / n)]++;
        out.push(c.map(v => v / n));
      }
      console.log(JSON.stringify(out));
    """
    run = subprocess.run([NODE, "-e", js, str(ROOT / "web" / "engine.js")], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    want = [[.7, .2, .1], [0, 1, 0], [.5, 0, .5], [0, 0, 1], [.25, .75, 0]]
    for g, w in zip(got, want):
        assert g == pytest.approx(w, abs=2e-4)


@needs_node
def test_shipped_recordings_play_through_to_their_score():
    js = """
      const fs = require('fs'), dir = process.argv[1] + '/'; global.window = global;
      for (const f of ['replays.js', 'engine.js']) (0, eval)(fs.readFileSync(dir + f, 'utf8'));
      const E = window.SnakeEngine;
      console.log(JSON.stringify(window.SNAKE_REPLAYS.map(r => {
        const g = E.newGame(undefined, r.foods[0]); let meals = 0, early = 0;
        for (const m of r.moves) {
          if (g.done) early++;
          meals += E.step(g, +m, meals + 1 < r.foods.length ? r.foods[meals + 1] : -1);
        }
        return { id: r.id, note: r.note, meals, early, done: g.done };
      })));
    """
    run = subprocess.run([NODE, "-e", js, str(ROOT / "web")], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    games = json.loads(run.stdout)
    assert games
    for g in games:
        assert g["early"] == 0 and g["done"], g           # ends exactly on the last move
        assert g["note"].endswith(f": {g['meals']}."), g


def test_every_script_and_style_the_page_loads_is_shipped():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    files = re.findall(r'(?:src|href)="([^"#:]+)"', page)
    assert {"draw.js", "sound.js", "app.js", "engine.js", "style.css"} <= set(files)
    assert all((ROOT / "web" / f).exists() for f in files)


@needs_node
@pytest.mark.parametrize("modern", [True, False])
def test_board_draws_with_and_without_round_rect(modern):
    """Older phones have no canvas roundRect, which used to leave the board blank."""
    js = """
      const fs = require('fs'), [dir, modern] = process.argv.slice(1), calls = {}; global.window = global;
      for (const f of ['engine.js', 'draw.js']) (0, eval)(fs.readFileSync(dir + '/' + f, 'utf8'));
      const ctx = new Proxy({}, {
        get: (t, k) => k in t ? t[k] : k === 'roundRect' && modern !== 'true' ? undefined : () => { calls[k] = (calls[k] || 0) + 1; },
        set: (t, k, v) => { t[k] = v; return true; }
      });
      const canvas = { clientWidth: 600, width: 0, height: 0, getContext: () => ctx };
      window.SnakeDraw({ canvas, game: window.SnakeEngine.newGame(), over: '' }, { heat: false, calm: true, glide: 1 });
      console.log(JSON.stringify(calls));
    """
    run = subprocess.run([NODE, "-e", js, str(ROOT / "web"), str(modern).lower()], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    calls = json.loads(run.stdout)
    blocks = calls.get("roundRect", 0) if modern else calls.get("arcTo", 0) / 4
    assert blocks == 4                                     # three snake blocks and the food
