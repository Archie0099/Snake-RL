# snake_fast

A small agent that learned to fill the whole board, the same agent checking its own plans, and a perfect hand-written player to compare them with.

## How the agent works

For each of the three possible moves, `engine.py` works out what the board would look like afterwards and describes it with 71 numbers:

- **Map sensors (14 numbers):** how many cells can be reached, with and without waiting for the tail to move on, the path length to the food and to the tail, and how broken up the empty space is. These need a search over the whole board and I wrote them by hand.
- **Simple facts (8 numbers):** length, hunger, whether the move is straight, whether it eats, whether it gets closer to the food, and how many exits are left.
- **Local window (49 numbers):** the 7 by 7 cells around the head, turned so that the snake always faces up, showing how long each cell stays blocked.

The same small network scores all three moves and the agent plays each move as often as those scores say. Nothing in the sensors ranks the moves. That part is learned.

## Training

`train.py` uses PPO with 512 games at once, starting from random weights. The reward is 1 per food, minus 1 for dying, 5 for a full board, and a cost of 0.002 per move. Two details made a real difference:

- **Practice on long snakes:** a new agent dies long before the board gets crowded, so half of the new games start from longer positions it reached itself earlier in training.
- **A small cost per move:** without it the agent learned to circle safely on a nearly full board until it starved. In one run that ended @@stall@@ of 400 games. With the cost it was 0 or 1.

The shipped `agent.npz` comes from one run: `python train.py --hours 1.25 --seed 2`, about 170 million moves. The best of its regular 64-game tests was kept, and the scores below come from different games. I have not repeated the final recipe with many seeds, so expect some variation.

## Look-ahead

`lookahead.py` lets the agent imagine playing on, with random food after the next one, before it commits to a plan. If its favourite move dies in any imagined future, it tries the other moves and takes the one that dies least often. It steps in only about @@look_changed@@ times per game.

## The solver

`solver.py` follows one loop through all 400 cells and takes shortcuts that cannot cut off its own tail. It never loses. The reasoning is at the top of the file, and the tests try every possible first food.

## Scores

| Player | Mean (95% interval) | Full boards | Moves per food | Games |
|---|---|---|---|---|
| Untrained network | @@untrained@@ | @@untrained_w@@ | @@untrained_spf@@ | @@untrained_n@@ |
| Trained with map sensors hidden | @@nomap@@ | @@nomap_w@@ | @@nomap_spf@@ | @@nomap_n@@ |
| Trained agent | @@learned@@ | @@learned_w@@ | @@learned_spf@@ | @@learned_n@@ |
| Trained agent with look-ahead | @@look@@ | @@look_w@@ | @@look_spf@@ | @@look_n@@ |
| Solver | @@solver@@ | @@solver_w@@ | @@solver_spf@@ | @@solver_n@@ |

The map-sensors-hidden agent had @@nomap_min@@ minutes of training against 75 for the main one, and its curve is in the same range from @@nomap_flat@@ onwards.

## Known limits

- On its own the agent still traps itself in about @@lose@@ percent of games, sometimes early. The worst of the @@learned_n@@ games ended at @@learned_worst@@.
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
