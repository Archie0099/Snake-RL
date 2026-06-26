# Snake CNN DQN (v2)

A Snake agent on a 20 by 20 grid that combines a convolutional network trained with Double DQN and prioritized experience replay with a search-based safety layer (flood fill and breadth-first search). This is a from-scratch rewrite of v1 that fixes its algorithmic bugs and enriches the state input.

Honesty note: the scores come from the hybrid system. The flood-fill safety filter and the three-tier watch mode are rule-based search, so the results are not directly comparable to pure reinforcement-learning numbers (which usually top out around 60 on this grid). To measure the network alone, run it greedily with the safety filter disabled and report that number separately. The included eval_compare.py does exactly that, and the finding is that the network alone scores about 4 points while the search produces the rest. The full breakdown is in `../REPORT.md`.

## What changed from v1

| Area | v1 | v2 |
|---|---|---|
| Target computation | vanilla DQN (mislabelled "Double") | true Double DQN: the online net selects, the target net evaluates |
| Bootstrap targets | could use ungrounded Q-values of fatal moves | invalid actions masked out before the argmax |
| Network head | single Q head | dueling (V plus A minus the mean of A) |
| Training cadence | a batch-of-one update every step plus one batch per episode | one batch of 128 every 4 steps, far less gradient noise |
| Target sync | hard copy every 500 steps | soft (Polyak) updates, tau 0.005 |
| State input | 3 binary channels (direction and tail invisible) | 7 channels: head, a body gradient (neck high, tail near zero), food, and 4 direction planes |
| Reward shaping | plus or minus 1 per step (drowned out the food reward at long lengths) | plus or minus 0.1 per step |
| Checkpointing | best single game, reset on resume (could overwrite a stronger model) | best mean-100, persisted across resumes, plus a rolling latest and a Ctrl+C save |
| Replay memory | about 1.9 GB float32 | float16 storage |
| Flood fill | assumed the tail always vacates | eat-aware: the tail stays when the move eats food |

### Why the state change matters

Actions are relative (straight, right, or left), but a binary body mask hides the direction of travel whenever the body coils next to the head, so two different situations that need different actions look identical to the network. The body gradient encodes segment order, so the neck and therefore the direction are recoverable, and the network knows which cell vacates next. The constant direction planes make the heading explicit. This is the same trick AlphaZero uses for side-to-move.

## Architecture

```
Input: (7, 20, 20)
  Ch0   head            Ch2   food
  Ch1   body gradient   Ch3-6 direction one-hot planes

Conv2d(7 to 32, k3, p1)  then ReLU
Conv2d(32 to 64, k3, p1) then ReLU
Conv2d(64 to 64, k3, p1) then ReLU
Flatten, then Linear(25600 to 512), then ReLU
  Value head:     Linear(512 to 1)
  Advantage head: Linear(512 to 3)
Q = V + A - mean(A)        about 13.2 million parameters
```

Algorithm: Double DQN, a dueling head, prioritized experience replay (alpha 0.6, beta 0.4 rising to 1.0), invalid-action-masked targets, Huber loss, gradient-norm clipping at 10, Adam 1e-4, gamma 0.95, soft target updates at tau 0.005, epsilon decaying from 1.0 to 0.05.

Safety layer (training): a flood-fill breadth-first search filters out moves that would trap the snake in a pocket smaller than its body.

Watch mode (play): a three-tier system. First, breadth-first search to food with a post-eat tail-reachability check (overridden when 55 percent of the starvation budget is spent). Second, maximize the reachable space with the network breaking ties. Third, the least-bad move. A 40-step loop detector forces break-out turns.

## Quick start

```bash
pip install -r requirements.txt

python main.py            # train or resume (resumes from checkpoint_best.pth)
python main.py --watch    # watch (uses checkpoint_best.pth)
python eval_compare.py    # the three-way benchmark
```

| Key | Action |
|---|---|
| Up arrow or `=` | Speed up |
| Down arrow or `-` | Slow down |
| `Q` or `Esc` | Quit |

Training runs headless and benefits from a GPU; on a GPU it learns a useful policy within a few thousand games. The previous v1 weights (a 3-channel network) are incompatible with this 7-channel model and are not loaded.

## Files

```
v2/
├── main.py          training loop, checkpointing, and the --watch entry point
├── snake_game.py    the engine (step, 7-channel state, flood fill, action mask, render)
├── model.py         the dueling CNN Q-network (save and load with metadata)
├── trainer.py       the Double DQN training step with masked targets and PER
├── agent.py         the epsilon-greedy agent, flood-fill safety, PER buffer, soft updates
├── watch.py         the three-tier watch mode with speed control
└── requirements.txt
```
