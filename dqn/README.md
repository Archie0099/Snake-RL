# DQN Snake

Two generations of a Deep Q-Network agent for Snake on a 20 by 20 grid (the theoretical maximum score is 397). This is the project that started the repository: it scores well, but measuring it carefully showed that almost all of the score comes from a hand-coded search layer rather than the network. That finding is what led to the AlphaZero agent in `../snake_alphazero`.

<p align="center"><b>The watch-mode hybrid (network plus flood-fill and breadth-first search) reaching 124</b></p>
<p align="center"><img src="../docs/dqn.gif" alt="DQN hybrid playing" width="440"></p>

```
dqn/
├── README.md     overview, how to run, and the one-paragraph finding
├── REPORT.md     full technical record (v1 and v2, architecture, hyperparameters, evaluation)
├── v2/           current model: 7 channels, true Double DQN, dueling head, prioritized replay
│   └── checkpoint_best.pth   (2808 games, best mean-100 of 82.95, best game 130)
└── v1/           previous model: 3 channels, single head, kept as source for the comparison
```

## How to run

The v2 model ships with its trained checkpoint. Run from inside the folder:

```bash
cd v2
pip install -r requirements.txt
python main.py --watch     # watch it play (a pygame window opens)
python main.py             # train or resume (resumes from checkpoint_best.pth)
python eval_compare.py     # the three-way benchmark that separates net from search
```

## The finding in one paragraph

These agents are hybrids: a convolutional Q-network wrapped in a hand-coded search layer (a flood-fill safety filter during training, and a three-tier breadth-first search in watch mode). Measured directly, the network contributes only 2 to 4 points; the search produces the roughly 95 you see in watch mode. v1 and v2 play about the same in watch mode, within noise, so there was no real regression between them. A mean of 150 is not reachable with this architecture: the greedy search walks the snake into late-game traps, and the best single games are 149 for v1 and 130 for v2. Reaching 150 and beyond needs a different algorithm, such as a Hamiltonian-cycle solver, rather than more training. The full numbers and reasoning are in REPORT.md. A later benchmark with more games gave 5.5 for the v2 network alone (100 games) and 88.8 in watch mode (30 games), which leads to the same conclusion.

## A note on v1

v1 is included as source so the changes in v2 are visible (the comparison table is in REPORT.md). Its trained weights are not shipped, because v1 and v2 play the same once the shared search layer is accounted for, and the benchmark reproduces on v2. To run v1 you would train it first with `python main.py` from inside the `v1` folder.
