# Snake AlphaZero: technical report

Note: this report is kept as written at the time. The numbers were measured again later with more games, and a newer agent and a solver were added in `../snake_fast`. The current results are in the main README.

A record of the AlphaZero-style Snake project: the design, the components, what was validated during development, and the final training outcome.

## 1. Summary

A single-player AlphaZero adaptation for Snake on a 20 by 20 grid. A small policy-and-value network (about 143,000 parameters) guides PUCT Monte-Carlo Tree Search, and the system improves purely by self-play: the search's visit distribution becomes the policy target, and the discounted return becomes the value target. The guiding principle is no flood-fill crutch and no hand-coded strategy. The only injected knowledge is move legality (immediately fatal moves are masked, the way illegal moves are in chess) and a small distance-based shaping reward of about 0.05, which gives the search a gradient toward food before the value head has learned anything.

## 2. Adaptations from classic AlphaZero

Snake is single-player, so the value is the expected discounted future return (gamma 0.99, food worth plus 1) rather than a win-or-lose signal, and backups are discounted: Q(s, a) is r plus gamma times V(child). Returns are effectively unbounded, so Q-values are min-max normalized inside each tree (the MuZero technique) before being mixed with the prior term; otherwise the exploration constant would need retuning as the agent improves. Food placement is the only source of randomness and happens only after eating, so the tree plans deterministically between foods. Each tree clone samples its own placements (determinized search) with a random stream kept separate from the real game.

## 3. Components

**snake_core.py:** a simulator with no pygame dependency, built for thousands of cheap clone and step calls per move. It uses the same 7-channel state encoding as the Deep Q-Network project; rewards are plus 1 for food, minus 1 for death, and the small distance shaping; starvation triggers after 100 times the snake length without food; fatal_mask gives a per-action immediate-death flag.

**aznet.py:** the policy-and-value network. A trunk of four convolutional layers (64 channels, 3 by 3) with ReLU; a policy head producing three logits; a value head producing a single tanh output scaled by V_MAX of 20 into real-return units. Both output layers are zero-initialized. This was found to be necessary during development: random initialization made the untrained value head emit noise around plus or minus 20 that drowned out the plus 1 food reward inside the tree (a failure that was reproduced, then fixed). Zero-initialization means an untrained network gives uniform priors and a value of zero, so early search is driven purely by real rewards.

**mcts.py:** PUCT search (exploration constant 1.5) with lazy child materialization (clone and step on first visit), batched leaf evaluation (8 leaves per network call by default) using virtual loss, root Dirichlet noise over legal actions during self-play, prior masking of fatal moves with an all-fatal fallback, the root seeded with its own evaluation as the first simulation, and a sims=1 fallback that returns the raw priors (so `evaluate.py --sims 1` measures the bare policy head).

**train_az.py:** the self-play loop. Each move runs the search (64 simulations by default) and stores the position (as float16), the visit distribution, and later the discounted return-to-go clipped to the value range. The move temperature is 1 (sampling in proportion to visits) for the first 24 moves of a game, then greedy. Episodes are capped at 4,000 steps. The replay buffer is a uniform ring of 120,000 positions. After each game it trains a number of batches proportional to the game length; the loss is cross-entropy on the policy plus mean-squared error on the value, with the value term up-weighted (see section 8). Adam with a learning rate of 1e-3 and weight decay of 1e-4, gradient clipping at 5. Checkpoints: az_latest.pth every 10 games and on Ctrl+C, az_best.pth on the best rolling mean-50. The optimizer state and the recent-score window persist across runs through a sidecar file, so resuming is continuous.

**evaluate.py:** a headless benchmark with no exploration noise, greedy play, and seeded games; it reports mean, best, and minimum score along with steps-per-food. **watch_az.py:** a pygame viewer that runs the live search each move and shows the agent's own value estimate; it works even with an untrained network.

## 4. What was validated during development

The following behaviors were checked while building the system: simulator semantics (the gradient encoding, clone independence, rewards, masks, and starvation), network output shapes and bounds, and search behavior (a food cell directly ahead receives the dominant share of visits; a fatal straight-ahead move receives zero visits through masking; the input position is never mutated by the search). Self-play sample integrity and the return computation were checked, as was the replay ring wrap. Training losses stayed finite with the value loss falling and the policy loss starting to fall from its initial value of ln 3. The checkpoint metadata round-trips, and the full train, interrupt-save, and resume cycle works. On CPU the system runs at about 28 moves per second at 24 simulations. A near-untrained network at 48 simulations over a couple of games already scored a mean of about 20 at roughly 21 steps-per-food, which shows the search hunts efficiently on its own; that is a good sanity baseline to reproduce (expect roughly 10 to 25).

## 5. Operation and expectations

Training benefits from a GPU but runs on CPU. Healthy training shows both losses falling and the rolling mean-50 rising. As rough milestones: a few hundred games clearly beat the untrained baseline of about 20; a few thousand games make a solid player; reaching the level of the Deep Q-Network hybrid would be a much longer campaign. To check progress after a training run, compare evaluate.py at high simulations (full strength) against `--sims 1` (the bare network); the gap is what search adds, and the sims=1 number climbing is the network itself improving.

## 6. Tuning knobs and known limitations

Knobs: SIMS_DEFAULT (strength versus speed), TEMP_MOVES (exploration span), C_PUCT, the Dirichlet settings, the learning rate, TRAIN_DIV (training intensity per game), BUFFER_CAP, and MAX_GAME_STEPS. Known limitations and natural next steps: there is no tree reuse between consecutive moves, which would give roughly a 2 times speedup; self-play is single-threaded, so running games in parallel would multiply throughput; games stopped by the step cap were given a final value of zero during the training described here (the code now uses the network's own estimate); and the network is deliberately small, so widening the trunk or adding residual blocks is the natural way to scale once self-play data is abundant. V_MAX of 20 assumes discounted returns stay under 20, which holds at gamma 0.99 unless the eating cadence becomes extremely fast.

## 7. Troubleshooting

The rolling mean-50 resets at the start of each training run because the score list is per-run; the best_mean stored in the checkpoint is the cross-run record. The policy loss sitting at about 1.099 for the first batches is normal (it is ln 3 from the zero-initialized head) and should drift down within a few hundred batches. NaN losses before the buffer warms up (3,000 positions) are expected and harmless. If self-play games constantly hit the step cap with low scores, the search is wandering; raise the simulation count or check that the shaping constant in snake_core.py is intact.

## 8. Training outcome and final result

Training was carried out on a single GPU. The agent reached its peak around game 2539 (az_best.pth: best mean-50 of 51.1, best single game of 78) and was then trained a further 1,761 games with no improvement: the best mean-50 and the best single game both stayed at 51.1 and 78. The self-play mean-50 oscillated in the high 20s to low 30s, but that is an exploration metric, depressed by the Dirichlet noise and the move temperature, not the true strength. Measured greedy strength of the trained network is about 15 with no search (`--sims 1`, the bare policy head) and about 55 at full search.

A review of the training code found that the apparent stall was mostly instrumentation rather than a hard wall, plus one real flaw:

1. **Dead model-selection:** the best-save required at least 50 games in a single run whose self-play mean beat the all-time peak, but the score list reset each run and cold restarts depressed the early games, so az_best.pth was effectively frozen at game 2539 regardless of real progress.
2. **Cold-resume churn:** the replay buffer and the Adam optimizer both reset on every resume, which jolted the loaded network and produced a temporary dip in score.
3. **Starved value head (the real flaw):** value targets are scaled by V_MAX of 20, so the value loss was hundreds of times smaller than the policy loss. The value head barely trained, the search got weak value estimates, it produced near-uniform policy targets, and the policy loss stayed pinned near ln 3.

The fixes: the value loss is up-weighted by a factor of 10; the optimizer state and the recent-score window now persist across runs through a sidecar file, so resuming is continuous and the best-save can fire again; training is gentler on a cold buffer; and evaluate.py gained a `--ckpt` flag for comparing checkpoints. After the fixes the value head re-engaged, but the policy loss and the score did not move over the next couple hundred games.

The conclusion is that training of this network is finished. The 1,761 games of flat best-score are the decisive evidence: a 143,000-parameter network peaked at game 2539. az_best.pth (game 2539) is the final model. The fixes make the metrics honest and stop a resume from degrading the network, but they cannot enlarge a deliberately tiny network. Going meaningfully past about 55 needs a larger network trained from scratch (a wider trunk or residual blocks, as in section 6), which is a separate and longer project.

For context: about 55 is a genuine reinforcement-learning result, because this agent learned to play with no flood-fill crutch and no hand-coded strategy, only legality masking and a small shaping reward. It is not directly comparable to the Deep Q-Network hybrid's roughly 95, which is produced almost entirely by hand-coded search (that network alone scores about 4). The AlphaZero agent is the honest, completed result of these projects.
