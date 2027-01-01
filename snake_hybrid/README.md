# Snake Hybrid: AlphaZero brain plus a flood-fill safety net

A combination of the two projects. The AlphaZero policy-and-value network and its search choose each move (the learned brain), and the Deep Q-Network's flood-fill safety net vetoes any move that would trap the snake in a pocket smaller than its body. Pure AlphaZero (about 40 to 55, depending on the search depth) dies mainly from late-game self-traps that the value head does not see far enough ahead to avoid. The safety net removes those, so the learned agent stretches much further. The brain drives, the net catches.

This folder is self-contained on purpose. It has its own copies of `aznet.py`, `mcts.py`, `snake_core.py`, and `az_best.pth`, and it does not import from or modify `../dqn` or `../snake_alphazero`.

## Watch it

```bash
pip install -r requirements.txt
python watch_hybrid.py                 # 48 simulations per move
python watch_hybrid.py --sims 24       # smoother to watch, a bit weaker
python watch_hybrid.py --sims 96       # stronger, slower
```

Controls: up or `=` faster, down or `-` slower, `Q` or `Esc` to quit.

The heads-up display shows the score, V (the network's own estimate of its future score), and a SAFE marker on any move where the safety net overrode the brain's pick, which is the fusion working in real time. Each game's console line also reports how many times the net stepped in.

## Notes

- This is a hybrid that re-adds a hand-coded crutch, so it is not a pure reinforcement-learning result. It is a fun, strong demo, not a benchmark of the network on its own.
- The `az_best.pth` here is a snapshot of the trained network. To upgrade the brain, copy a newer `../snake_alphazero/az_best.pth` over this one.
- On Windows, if you redirect the output to a file, run with `PYTHONIOENCODING=utf-8` to avoid an encoding error on the help text.
