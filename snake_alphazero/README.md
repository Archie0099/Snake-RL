# Snake AlphaZero

An AlphaZero-style agent for Snake on a 20 by 20 grid. A small policy-and-value network (about 143,000 parameters) guides Monte-Carlo Tree Search, and the whole system improves purely by self-play. There is no flood-fill crutch and no hand-written strategy. The only knowledge given to the agent is move legality (immediately fatal moves are masked, the way illegal moves are in chess) and a small distance-based shaping reward, so the search has a gradient toward food before the value head has learned anything.

The trained network included here (az_best.pth) averages 21 points with no search at all (100 games) and about 42 with 64 search steps per move (18 games). Earlier and smaller measurements gave about 15 and about 55.

<p align="center"><img src="../docs/alphazero.gif" alt="AlphaZero agent playing" width="440"></p>

## How the self-play loop works

Play a game where every move is chosen by tree search. Store each position together with the search's move distribution and the discounted future score. Train the network to imitate the search and to predict the return. The improved network makes the next search stronger, and the cycle repeats.

Points worth noting in the implementation:

- **Discounted backups:** value is the expected discounted future return (gamma 0.99), not a win or loss, since Snake is single-player.
- **Min-max Q normalization:** Q-values are normalized inside each tree (the MuZero technique), so the exploration constant does not need retuning as the agent improves.
- **Batched leaf evaluation:** several leaves are evaluated per network call, using virtual loss to keep the in-flight visits diverse.
- **Determinized food sampling:** food placement is the only randomness and only happens after eating, so the search plans deterministically between foods.
- **Zero-initialized heads:** an untrained network gives neutral priors and a value of zero, so early search is driven by real rewards rather than noise.

## Files

```
snake_alphazero/
├── snake_core.py   fast simulator with no pygame dependency (clone, step, masks)
├── aznet.py        the policy-and-value network (about 143,000 parameters)
├── mcts.py         the PUCT search engine
├── train_az.py     the self-play training loop (checkpointing and resume)
├── evaluate.py     headless benchmark (greedy, no exploration noise)
├── watch_az.py     pygame viewer with live search
├── az_best.pth     the trained network (game 2539, best mean-50 of 51.1)
└── requirements.txt
```

## Watch it play

```bash
pip install -r requirements.txt
python watch_az.py            # 96 simulations per move (default)
python watch_az.py --sims 200 # stronger and slower
```

The heads-up display shows V, the agent's own estimate of its future score. Watching this is the clearest way to see what the network learned.

## Measure it

```bash
python evaluate.py --games 20 --sims 160   # full strength
python evaluate.py --games 20 --sims 1     # the bare network, no search
```

The gap between those two numbers is what search adds, and the sims=1 number is the network playing on its own. Lower steps-per-food means more efficient hunting.

## Train it

```bash
python train_az.py --sims 64
```

Self-play training writes az_latest.pth every 10 games and on Ctrl+C, and saves az_best.pth whenever the rolling mean-50 improves. Re-running resumes from az_latest.pth. Training benefits from a GPU but runs on CPU; the search is the bottleneck, so more simulations per move means stronger play and slower games. A GPU is not needed to watch or evaluate the included network.

## Result

This network was trained to its ceiling. It peaked around game 2539 (best mean-50 of 51.1, best single game of 78), and a further 1,761 games of self-play produced no improvement, which is the evidence that a network this small had reached its limit. The scores above are a genuine self-play result: the agent learned to play with only legality masking and a small shaping reward, no hand-coded strategy. It is not directly comparable to the Deep Q-Network hybrid in `../dqn`, whose roughly 90 comes almost entirely from hand-coded search. Getting much further from the raw board would probably need a larger network trained from scratch. The newer agent in `../snake_fast` takes another route, a smaller network with hand-written sensors, and averages 391.5. The design and training details are in REPORT.md.

## Tuning knobs

Top of train_az.py: SIMS_DEFAULT (search depth), TEMP_MOVES (exploration moves per game), MAX_GAME_STEPS (episode cap), LR, BATCH_SIZE, TRAIN_DIV (training intensity), and BUFFER_CAP (replay size). In mcts.py: C_PUCT (explore versus exploit) and the Dirichlet noise settings.
