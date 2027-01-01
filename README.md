# Snake-RL

Reinforcement-learning agents that play Snake on a 20 by 20 grid, built around a question most Snake projects skip: how much of the score did the network learn, and how much is hand-written search? Every agent here is measured both ways.

The newest agent fills the entire board in about 80 percent of its games with no search at all. It learned that from scratch in 75 minutes on a two-core laptop with no graphics card.

**Live demo:** https://archie0099.github.io/Snake-RL/

<p align="center"><img src="docs/agent.gif" alt="The new agent growing from an empty board until the snake fills all 400 cells" width="440"></p>
<p align="center">One full game by the new agent, no search, sped up. It fills the board like this in about 80 percent of its games.</p>

## Results

The best possible score is 397, which means every cell is filled. The DQN rows and the AlphaZero network alone were measured just before the latest bug fixes, which do not change how those agents choose moves.

| Player | What was learned | Hand-written help | Mean score (95% interval) | Full boards | Games |
|---|---|---|---|---|---|
| DQN network alone | every move | none | 5.5 (4.7 to 6.2) | 0% | 100 |
| DQN with its search | tie-breaks only | flood fill and path search | 88.8 (83.3 to 94.3) | 0% | 30 |
| AlphaZero network alone | every move | none | 21.0 (18.0 to 24.0) | 0% | 100 |
| AlphaZero, 64 search steps | move priors and position value | none, but it searches | 42.4 (36.7 to 48.2) | 0% | 18 |
| New agent, before training | nothing | map sensors | 0.8 (0.6 to 1.0) | 0% | 200 |
| New agent, map sensors hidden | every move | a few simple facts | 90.6 (87.4 to 93.9) | 0% | 200 |
| **New agent** | every move | map sensors | **391.5 (388.4 to 394.6)** | 80% | 500 |
| **New agent with look-ahead** | every move | map sensors, and it searches | **396.8 (396.7 to 396.9)** | 92% | 260 |
| Perfect solver | nothing | everything | 397.0 | 100% | 1000 |

Three things to read from this table:

- **The new agent does get help, and the table shows what it is worth.** It sees the board through hand-written sensors: how many cells it could reach after each move, how far the food and its own tail are, and a small window around its head. Most of them only describe the board. One marks moves that get closer to the food and one marks pockets smaller than the snake, but how much any of it matters is learned: with random weights and the same sensors it scores 0.8. With the map sensors hidden, 40 minutes of training reached 90.6 and had stopped improving, so the sensors matter a lot too.
- **It is not directly comparable with AlphaZero.** The AlphaZero agent sees only the raw board and had to discover everything else, which is a harder problem. It is still the purest result here.
- **The solver always wins, but slowly.** It needs about 94 moves per food. The learned agent needs about 29, but it traps itself in one game out of five.

## Watch it in a browser

Use the live demo above, or open `web/index.html` from a copy of this repository. Nothing to install and no server needed. You can watch the trained agent, play against it, race it against the older agents, or play alone. The heat map colours every cell by its distance from the head, and the Details button shows how sure the agent is of each move. It works on a phone too.

## Projects

### snake_fast: the new agent

A network with about 8,800 weights scores each possible move. It was trained with PPO from random weights, without examples or a teacher. The game itself is compiled, so training plays about 38,000 moves per second with the learning included. The folder also holds the look-ahead player and the perfect solver.

```bash
cd snake_fast
pip install -r requirements.txt
python evaluate.py --games 200      # the agent alone
python lookahead.py --games 24      # the agent checking its own plans
python solver.py --games 200        # the perfect player
python train.py --hours 1.25        # train a new one from scratch
```

### snake_alphazero: learning from the raw board

A policy-and-value network with about 143,000 weights guides Monte-Carlo Tree Search, trained purely by self-play. The only knowledge it gets is move legality and a small distance-based reward.

```bash
cd snake_alphazero
pip install -r requirements.txt
python watch_az.py            # watch it play (a window opens)
python evaluate.py --sims 1   # the network alone, no search
```

<p align="center"><b>AlphaZero: self-play and tree search, no hand-written strategy</b></p>
<p align="center"><img src="docs/alphazero.gif" alt="AlphaZero agent playing" width="440"></p>

### dqn: the measurement that started it

Two generations of a Deep Q-Network wrapped in flood fill and path search. It scores about 89, and `eval_compare.py` shows that the network alone scores about 5.5.

```bash
cd dqn/v2
pip install -r requirements.txt
python main.py --watch
python eval_compare.py
```

<p align="center"><b>DQN with its hand-written search, reaching 124</b></p>
<p align="center"><img src="docs/dqn.gif" alt="DQN hybrid playing" width="440"></p>

### snake_hybrid: a fun combination

The AlphaZero network and search choose each move, and the DQN's flood fill vetoes moves into a pocket smaller than the snake.

## Repository layout

```
Snake-RL/
├── snake_fast/        new agent, look-ahead, solver, compiled game
├── web/               browser demo (open index.html)
├── snake_alphazero/   self-play AlphaZero agent, with REPORT.md
├── dqn/               the two Deep Q-Network generations, with REPORT.md
├── snake_hybrid/      AlphaZero plus the flood-fill safety net
└── tests/             run with pytest
```

## Tests

```bash
pip install pytest
python -m pytest tests
```

They check that the compiled game plays exactly like the original simulator, that the browser version makes the same decisions as the Python one, that the solver wins from every possible first food, and that the bugs fixed so far stay fixed. The browser tests need Node and are skipped without it.

## Requirements

Python 3.10 or newer, with PyTorch, NumPy and pygame. `snake_fast` uses numba instead of pygame. Everything runs on a CPU. Tested with Python 3.10. If a newer release of a library ever breaks something, this installs the exact versions that passed every test:

```bash
pip install -r requirements-tested.txt
```
