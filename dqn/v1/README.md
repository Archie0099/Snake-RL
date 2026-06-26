# Snake CNN DQN (v1)

The first Deep Q-Network attempt at Snake on a 20 by 20 grid, kept here as source so the changes in v2 are visible. v2 in the sibling folder is the from-scratch rewrite that fixes the bugs below.

What v1 is: a 3-channel state (head, body, food) feeding a single-head convolutional Q-network of about 13.2 million parameters, paired with the same flood-fill safety filter and three-tier watch mode that v2 uses. Its trainer is labelled "Double DQN" but actually computes vanilla DQN targets, where the target network both selects and evaluates the next action. It uses a per-game epsilon decay, a uniform replay deque, a hard target sync every 500 steps, and saves on the best single-game score. Each of these is changed in v2, and the full comparison table is in `../REPORT.md`.

The trained v1 weights are not included, because v1 and v2 play about the same once the shared search layer is accounted for, and the benchmark reproduces on v2. To run v1, train it first:

```bash
pip install -r requirements.txt
python main.py             # train into best_model.pth
python main.py --watch     # watch (after a model exists)
python eval_compare.py     # the three-way benchmark (after a model exists)
```
