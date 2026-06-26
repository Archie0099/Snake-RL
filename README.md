# Snake-RL

Two reinforcement-learning agents that play Snake on a 20 by 20 grid. I built them to answer a question most Snake projects skip: how much of the score is the neural network actually responsible for, and how much is hand-coded search wearing a neural-network costume. Measuring that honestly is the point of this repository.

The AlphaZero agent learned to play purely by self-play, with no search crutch. The DQN reaches a higher number, but a hand-coded search is doing most of the work, which is the contrast this repository sets out to measure.

<p align="center"><b>AlphaZero, pure self-play with no search, reaching 50</b></p>
<p align="center"><img src="docs/alphazero.gif" alt="AlphaZero agent playing" width="440"></p>

<p align="center"><b>DQN hybrid, a network plus flood-fill and breadth-first search, reaching 124</b></p>
<p align="center"><img src="docs/dqn.gif" alt="DQN hybrid playing" width="440"></p>

## The short version

- The Deep Q-Network looks impressive at about 95 points in watch mode, but when I strip its hand-coded search away the network alone scores only 2 to 4 points. The flood-fill safety filter and the breadth-first search to food do almost all of the work.
- That result is what motivated the real project: an AlphaZero-style agent. A tiny policy-and-value network (about 143,000 parameters) guides Monte-Carlo Tree Search, trained purely by self-play with no flood-fill crutch. It genuinely learns to play: about 15 points with no search at all, and about 55 at full search. On its own that is roughly 3.6 times stronger than the Deep Q-Network, which is about 92 times larger.
- A small hybrid combines the AlphaZero brain with the Deep Q-Network safety net, just for fun.

## Projects

### snake_alphazero: the main result

A 143,000-parameter policy-and-value network guiding PUCT Monte-Carlo Tree Search, trained entirely by self-play. The only knowledge given to it is move legality (immediately fatal moves are masked, the way illegal moves are in chess) and a small distance-based shaping reward. No flood fill, no hand-written strategy. It learned to play at about 55 points and was trained to its ceiling.

```bash
cd snake_alphazero
pip install -r requirements.txt
python watch_az.py            # watch it play (a window opens)
python evaluate.py            # headless benchmark
python evaluate.py --sims 1   # the bare network, no search
```

### dqn: the measurement that started it

Two generations of a convolutional Deep Q-Network (Double DQN, a dueling head, prioritized experience replay), each wrapped in a flood-fill and breadth-first-search layer. The headline number is about 95, but eval_compare.py proves the network contributes only 2 to 4 of those points. v2 is a from-scratch rewrite of v1 that fixes real algorithmic bugs; v1 is kept as source so the changes are visible.

```bash
cd dqn/v2
pip install -r requirements.txt
python main.py --watch     # watch it play
python eval_compare.py     # the three-way benchmark that separates net from search
```

### snake_hybrid: a fun combination

The AlphaZero network and search choose each move, while the Deep Q-Network's flood-fill safety net vetoes any move that would trap the snake. It removes the late-game self-traps that pure AlphaZero dies from. Self-contained, with its own copy of the trained network.

```bash
cd snake_hybrid
pip install -r requirements.txt
python watch_hybrid.py
```

## Why I think this is worth a look

The interesting part is not a high score, it is the measurement and the restraint:

- **Separating learned skill from search:** the same benchmark run with and without the search layer turns an impressive 95 into an honest 4, and that honesty pointed me at the project actually worth building.
- **A genuine self-play result:** the AlphaZero agent reaches about 55 with no hand-coded strategy at all, far better on its own than the much larger Deep Q-Network.
- **Knowing when to stop:** the 143,000-parameter network peaked at game 2539. I trained it 1,761 games further, saw no improvement, and concluded the small network had hit its ceiling rather than overclaiming. Going higher needs a larger network trained from scratch, which is a different project.

## Repository layout

```
Snake-RL/
├── snake_alphazero/   self-play AlphaZero agent (the main result)
│   ├── REPORT.md      design and training write-up
│   └── README.md
├── dqn/               the two Deep Q-Network generations
│   ├── REPORT.md      full technical record and the measured findings
│   ├── v2/            current model (7 channels, Double DQN, dueling, PER)
│   └── v1/            previous model, kept as source for the comparison
└── snake_hybrid/      AlphaZero brain plus the flood-fill safety net
```

Each folder has its own README, a requirements.txt, and where useful a trained checkpoint, so it runs on its own.

## Requirements

Python 3.9 or newer, with PyTorch, NumPy, and pygame. The Deep Q-Network training also uses matplotlib for an optional live plot. Everything runs on CPU; a GPU only speeds up training. Install per project with `pip install -r requirements.txt`.
