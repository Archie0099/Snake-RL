# snake_fast

A small agent that learned to fill the whole board, the same agent checking its own plans, and a perfect hand-written player to compare them with.

## How the agent works

For each of the three possible moves, `engine.py` works out what the board would look like afterwards and describes it with 71 numbers:

- **Map sensors (14 numbers):** how many cells can be reached, with and without waiting for the tail to move on, the path length to the food and to the tail, and how broken up the empty space is. These need a search over the whole board and are hand-written, not learned.
- **Simple facts (8 numbers):** length, hunger, whether the move is straight, whether it eats, whether it gets closer to the food, and how many exits are left.
- **Local window (49 numbers):** the 7 by 7 cells around the head, turned so that the snake always faces up, showing how long each cell stays blocked.

The same small network scores all three moves and the agent plays each move as often as those scores say. Two inputs hint at a good move: one marks getting closer to the food, one marks a pocket at least as big as the snake. How to weigh everything is learned.

## Training

`train.py` uses PPO with 512 games at once, starting from random weights. The reward is 1 per food, minus 1 for dying, 5 for a full board, and a cost of 0.002 per move. Two details are worth knowing:

- **A small cost per move:** without it the agent learned to circle safely on a nearly full board until it starved. In one run that ended 84 of 400 training games. The cost helps but is not a complete cure, see the second run below.
- **Practice on long snakes:** half of the new games start from longer positions the agent reached itself earlier. I expected this to matter, but a 30-minute run without it reached the same level (mean 389 over its last 400 training games), so it may not be needed.

The shipped `agent.npz` comes from one run: `python train.py --hours 1.25 --seed 2`, about 170 million moves. The best of its regular 64-game tests was kept, and the scores below come from different games.

The same recipe with `--seed 3` also worked: mean 396.7 over 100 games, 86 of them full boards. That agent never died early, but it starved in the other 14 games. Two runs are not many, so expect some variation.

## Look-ahead

`lookahead.py` lets the agent imagine playing on, with random food after the next one, before it commits to a plan. If its favourite move dies in any imagined future, it tries the other moves and takes the one that dies least often. It changes its move only about 12 times per game. The scores use 16 imagined futures of 1.5 snake lengths, which are the defaults. Look-ahead does not do the playing by itself: with an untrained network it averaged 33 over 5 games.

## The solver

`solver.py` follows one loop through all 400 cells and takes shortcuts that cannot cut off its own tail. It never loses. The reasoning is at the top of the file, and the tests try every possible first food.

## Scores

| Player | Mean (95% interval) | Full boards | Moves per food | Games |
|---|---|---|---|---|
| Untrained network | 0.8 (0.6 to 1.0) | 0% | 582 | 200 |
| Trained with map sensors hidden | 90.6 (87.4 to 93.9) | 0% | 21.5 | 200 |
| Trained agent | 391.5 (388.4 to 394.6) | 80% | 29 | 500 |
| Trained agent with look-ahead | 396.8 (396.7 to 396.9) | 92% | 31.3 | 260 |
| Solver | 397.0 | 100% | 94 | 1000 |

The agent with hidden map sensors trained for 40 minutes against 75 for the main one. Its training score was 83 after 20 minutes and 86 at the end, while the main agent had passed 380 after 10.

Speed on a two-core laptop: the compiled game plays about 19 million moves per second on one thread, against 220,000 for the Python simulator in `snake_alphazero`. The agent plays about 34,000 moves per second in a single game.

## Known limits

- On its own the agent still traps itself in about 20 percent of games, sometimes early. The worst of the 500 games ended at 74.
- It only knows the 20 by 20 board.
- It was not trained on the raw board. The map sensors do part of the work.

## Files

```
engine.py      compiled rules and sensors
net.py         the network, and a compiled version for playing
train.py       PPO training with resume (--no-map hides the map sensors)
evaluate.py    benchmark of the agent alone
lookahead.py   the agent checking its own plans
solver.py      the perfect player
agent.npz      the trained weights, 37 KB
```
