# DQN Snake: technical report (v1 and v2)

Note: this report is kept as written at the time. The numbers were measured again later with more games, and a newer agent and a solver were added in `../snake_fast`. The current results are in the main README.

A complete record of two Deep Q-Network attempts at Snake on a 20 by 20 grid (the theoretical maximum score is 397), and the measured finding that separates the network from the search.

## 1. Summary

Two convolutional Q-network agents. Both are hybrids: a convolutional Q-network paired with a hand-coded, search-based safety and decision layer. The honest framing, established by direct measurement, is that the search layer does almost all of the scoring; the networks on their own are weak players. v1 came first; v2 is a from-scratch rewrite that fixes v1's algorithmic bugs and enriches the state, but plays about the same once the shared search layer is accounted for.

The genuine reinforcement-learning result lives in a separate project, `../snake_alphazero`, a 143,000-parameter AlphaZero-style agent that learns to play with no flood-fill crutch.

## 2. v1: the previous model

State: 3 channels of 20 by 20 binary planes for head, body, and food.

Network (v1/model.py): three convolutional layers (3 to 32, 32 to 64, 64 to 64, each 3 by 3 with padding 1) with ReLU, flattened to 25,600, then a linear layer to 512 and a linear layer to 3. A single Q head. 13,165,571 parameters.

Trainer (v1/trainer.py): labelled "Double DQN" but actually computing vanilla DQN targets, where the target network both selects and evaluates the next action. Huber loss, gradient clipping at 1.0.

Agent (v1/agent.py): epsilon-greedy with a flood-fill safety filter. Epsilon is max(0.05, 0.995 to the power of n_games), a per-game decay. Uniform replay in a deque of 200,000, batch 128. Training cadence: a batch-of-one update every step plus one batch of 128 per episode. Hard target sync every 500 training steps.

Checkpointing (v1/main.py): saves on the best single-game score, and on resume it sets n_games to 10,000 to force epsilon near 0.05. Single-game bests are mostly luck, which is one of the things v2 fixed.

Rewards: food plus 10, death minus 10, distance shaping of plus or minus 1.

## 3. v2: the current model

A from-scratch rewrite. The headline changes from v1:

| Area | v1 | v2 |
|---|---|---|
| Target computation | vanilla DQN (mislabelled) | true Double DQN (online selects, target evaluates) |
| Bootstrap targets | could use the Q-value of fatal moves | invalid actions masked out before the argmax |
| Network head | single Q head | dueling (Q is V plus A minus the mean of A) |
| State | 3 binary channels | 7 channels: head, a body gradient (neck high, tail near zero), food, and 4 direction planes |
| Reward shaping | plus or minus 1 | plus or minus 0.1 |
| Replay | uniform deque, float32 | prioritized (a sum-tree), float16, alpha 0.6, beta 0.4 rising to 1.0 |
| Cadence | batch-of-one per step plus one batch per episode | one batch of 128 every 4 environment steps |
| Target sync | hard copy every 500 steps | soft (Polyak), tau 0.005, every gradient step |
| Epsilon schedule | 0.995 to the power of n_games (per game) | 0.99998 to the power of grad_steps (per gradient step) |
| Checkpoint | best single game, reset on resume | best mean-100, persisted across resumes, plus a rolling latest and a Ctrl+C save |
| Flood fill | assumes the tail vacates | eat-aware (the tail stays on the eating move) |

Network (v2/model.py): the same convolutional trunk on 7 input channels, a linear layer to 512, then a dueling value head (512 to 1) and advantage head (512 to 3). 13,167,236 parameters.

Why the 7-channel state: actions are relative (straight, right, left), so a binary body mask hides the direction of travel whenever the body coils next to the head. The body gradient encodes segment order (the neck is the largest value adjacent to the head, so direction and the next cell to vacate are recoverable), and the constant direction planes make the heading explicit. This is the same trick AlphaZero uses for side-to-move.

Checkpoint state (v2/checkpoint_best.pth): 2808 games, 5,898,005 environment steps, 1,464,502 gradient steps (epsilon at the 0.05 floor), best mean-100 of 82.95, best single game of 130.

Hyperparameters: Adam 1e-4, gamma 0.95, batch 128, replay cap 200,000, warm-up 5,000, Huber loss weighted by the importance-sampling weights, gradient clipping at 10. Rewards food plus 10, death minus 10 (collision or starvation), shaping of plus or minus 0.1. Starvation triggers after 100 times the snake length steps without food.

## 4. The shared search layer (this is what scores)

Training safety filter (both versions, in agent.get_action): for each candidate action, a flood-fill breadth-first search counts reachable cells, and actions that leave fewer cells than the snake's length are excluded from both exploration and exploitation. v2's fill is eat-aware (the tail stays on the eating move).

Watch mode (both versions, watch.py): a three-tier system. First, the breadth-first shortest path to food, taken if the tail stays reachable after eating (overridden when 55 percent of the starvation budget has been spent). Second, maximize the flood-fill reachable space, with the network's Q-values breaking ties. Third, the least-bad move. A 40-step position-history loop detector forces break-out turns. The v1 and v2 watch files are essentially identical, and the network is only a tie-breaker.

## 5. Measured evaluation (eval_compare.py, CPU, headless)

The same three-way benchmark on both checkpoints. "Pure CNN" is the greedy argmax of the Q-values, with no safety and no search. "CNN plus safety" is the training configuration, greedy. "Watch hybrid" is the three-tier search with the network breaking ties.

| Configuration | v1 | v2 |
|---|---|---|
| Pure CNN (network alone) | mean 2.6 (max 6) | mean 4.2 (max 18) |
| CNN plus flood-fill safety (training metric) | mean 78.4 (max 118) | mean 89.2 (max 124) |
| Watch hybrid (three-tier search, network tie-break) | mean 97.8 (max 122) | mean 93.9 (max 113) |

The watch samples are 12 games each. The roughly 4-point watch gap between v1 and v2 is within sampling noise, so it is effectively a tie.

## 6. Conclusions

1. The network contributes 2 to 4 points. Everything above that, from 4 up to about 90 and then about 95, is the hand-coded flood-fill safety and search. Strip the search and the agent collapses to a 2-to-4-point player.
2. v1 and v2 play the same in watch mode (about 95, within noise). There was no real regression. The often-cited "v1 in the 90s, v2 in the 80s" was a metric mismatch: v1's 90s was a watch-mode number, while v2's 80s was the noisier epsilon-greedy training-log mean-100. Measured the same way, v2 (89) beats v1 (78) in the training configuration.
3. A mean of 150 is unreachable with this architecture. The greedy search walks the snake into late-game traps, the best single games are 149 (v1) and 130 (v2), and a mean cannot approach the all-time maximum. Reaching 150 and beyond needs a different algorithm, such as a Hamiltonian-cycle solver that can fill the board for 300 and more, not more training. For the record, v1's own README once projected 150 to 220 with flood fill, which was never delivered and was an overpromise from the start.
4. More training is the wrong lever. Because the network is only a tie-breaker in watch mode and is worth about 4 points on its own, additional games barely move the watch number. The score is bounded by the search algorithm.
5. The honest learner is elsewhere. `../snake_alphazero` is a 143,000-parameter AlphaZero agent that plays at about 15 with no search at all and about 55 at full strength: genuinely learned skill, roughly 3.6 times better on its own than this 13.2-million-parameter network despite being about 92 times smaller.

## 7. Operation and notes

Run each version from inside its folder. In v2: `python main.py --watch` to play, `python main.py` to train or resume, `python eval_compare.py` to benchmark. Training resumes from checkpoint_best.pth if no rolling checkpoint is present, and saves checkpoint_best.pth on the best mean-100 (persisted across resumes, so a resumed run cannot overwrite a stronger checkpoint with a weaker one). Replay buffers and optimizer state are not saved, so resumes do a short warm-up. v1 is included as source for the comparison; its trained weights are not shipped, so train it first if you want to run it.
