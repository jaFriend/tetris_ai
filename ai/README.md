# Tetris AI (move search, board evaluation, genetic algorithm)

This folder is the AI half of the project. It runs headless (no Pygame), so it
trains fast, and the game only needs to call one method to let the AI play.

## Files

| File | What it does |
| --- | --- |
| `ai/pieces.py` | Reads piece shapes from `TetrisGame.ShapesForm` and builds every unique rotation |
| `ai/board.py` | Hard drops, line clears, and the 7 board features the AI scores |
| `ai/agent.py` | `TetrisAgent` (move search + evaluation function), `RandomAgent` baseline |
| `ai/simulator.py` | Headless game with a seeded 7 bag randomizer, used for training and testing |
| `ai/genetic.py` | Genetic algorithm that evolves the feature weights |
| `ai/weights/` | Trained weights, training history, and benchmark results |
| `train.py` | Command line training |
| `evaluate.py` | Benchmark random vs hand picked vs trained on the same seeded games |
| `watch_ai.py` | Watch the AI play in the terminal |
| `tests/test_ai.py` | Unit tests (`python -m unittest discover tests`) |

## How the AI picks a move

1. **Move search.** For the current piece, try every rotation in every column and hard drop it.
2. **Evaluation function.** Score each resulting board as a weighted sum of 7 features:
   lines cleared, aggregate height, max height, holes, bumpiness, wells, and row transitions.
3. Pick the highest scoring placement. With `lookahead=True` it also tries every placement of
   the next piece and judges each move by the best two piece result (about 20x slower).

## How training works

Each individual in the population is a list of 7 weights. Every generation, all
individuals play the same seeded games (fitness = average lines cleared, games
capped at 1000 pieces). The top 2 are kept, and the rest of the next generation is
bred with tournament selection, fitness weighted crossover, and random mutation.
New seeds are used each generation so it learns Tetris in general. At the end the
top 5 are retested on 10 unseen validation games and the best is saved.

```
python train.py                         # 15 generations, population 40 (about 10 min on 2 cores)
python train.py --generations 30 --population 60
python train.py --fitness score         # chase 4 line clears instead of survival
python train.py --resume                # continue a stopped run
```

## Results (100 unseen games, 1000 piece cap)

| Agent | Avg lines | Topped out | ms per move |
| --- | --- | --- | --- |
| Random moves | 0.1 | 100% | 0.08 |
| Hand picked weights (Yiyuan Lee) | 387.1 | 6% | 0.41 |
| **Genetic algorithm (ours)** | **397.0** | **0%** | 0.40 |

The GA starts from random weights (generation 0 average was 21.5 lines) and passes
the hand picked baseline within about 5 generations. `ai/weights/training_history.csv`
has best, average, and worst fitness per generation for the learning curve graph.

Learned weights (`ai/weights/best_weights.json`): holes, aggregate height, row
transitions, and wells are all penalized. Lines cleared ended up slightly negative,
meaning it prefers keeping the board clean and low over grabbing a single line clear
right away.

Training on score instead of lines gives slightly more 4 line clears but topped out
in about 11% of long games, because it learns to stack high.

## Train AI screen

`python main.py` then **Train AI** opens a split view. The left side has the current best AI
playing live, and the right side has a live graph of best and average fitness per generation.

| Button | What it does |
| --- | --- |
| Start Training | Runs the genetic algorithm in the background. After each generation the board switches to that generation's best AI. |
| Stop | Stops training within a second |
| Speed | How many pieces per second the demo board plays (2 to 150) |
| Mode | Full (15 generations, about the same as `train.py`) or Quick (10 smaller generations for a short live demo) |
| Saved Results | Shows the graph from the saved run in `ai/weights/` and has the trained champion play |

Runs started from the screen save to `ai/weights/ui_run/`, so they never overwrite the main trained weights.

## Using the AI in the Pygame game

```python
from ai.agent import TetrisAgent

agent = TetrisAgent.from_file()          # loads ai/weights/best_weights.json

# when a new piece spawns:
move = agent.best_move(tetris_game.board, current_piece_id, next_piece_id)
if move is None:
    ...  # no legal placement, game over
else:
    # move.shape  -> rotated piece grid (same cell values as ShapesForm)
    # move.column -> left column to slide the piece to
    # move.row    -> row the top of the piece lands on
    # Animate: set the falling piece to move.shape, move it to move.column, hard drop.
```

The board format is the same as `TetrisGame.board` (20 rows of 10 ints, row 0 at the
top, 0 = empty). Piece ids are `TetrisGame.Shapes` values (1 to 7).

The AI only considers straight hard drops, no sliding under overhangs or holding a piece.
