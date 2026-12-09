"""The main Tetris AI. Tries every possible move, scores each board it would
end up with, and picks the best one.

How the game uses it

    from ai.agent import TetrisAgent
    agent = TetrisAgent.from_file("ai/weights/best_weights.json")
    move = agent.best_move(board, current_piece, next_piece)
    # move.shape is the rotated piece and move.column is its left column.
    # Set the falling piece to move.shape, slide it to move.column, then hard drop.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from ai.board import (
    BOARD_WIDTH,
    FEATURE_NAMES,
    NUM_FEATURES,
    ROTATION_INFO,
    Board,
    board_features,
    column_tops,
    landing_row,
    place,
)
from ai.pieces import Shape

# Weights from Yiyuan Lee's well known Tetris AI write up (he used 4 features),
# lined up with our feature list. We use these as the hand picked baseline to compare against.
HAND_PICKED_WEIGHTS: list[float] = [
    0.760666,   # lines_cleared
    -0.510066,  # aggregate_height
    0.0,        # max_height
    -0.35663,   # holes
    -0.184483,  # bumpiness
    0.0,        # wells
    0.0,        # row_transitions
]

DEFAULT_WEIGHTS_PATH = Path(__file__).parent / "weights" / "best_weights.json"


@dataclass
class Move:
    piece: int
    rotation: int      # which rotation in ROTATIONS[piece]
    column: int        # left column of the rotated shape
    row: int           # row the top of the shape lands on
    shape: Shape       # the rotated shape itself so the game can draw it
    lines_cleared: int
    score: float
    board_after: Board


def evaluate(weights: list[float], features: list[float]) -> float:
    return sum(w * f for w, f in zip(weights, features))


def legal_placements(board: Board, piece: int):
    """Goes through every legal hard drop and gives (rotation, column, row, new board, lines cleared)."""
    tops = column_tops(board)
    for rotation, info in enumerate(ROTATION_INFO[piece]):
        for column in range(BOARD_WIDTH - info.width + 1):
            row = landing_row(tops, info, column)
            if row < 0:
                continue
            new_board, lines = place(board, info, column, row)
            yield rotation, column, row, new_board, lines


class TetrisAgent:
    """Picks moves using a weighted sum of the board features."""

    def __init__(self, weights: list[float] | None = None, lookahead: bool = False):
        weights = list(weights) if weights is not None else list(HAND_PICKED_WEIGHTS)
        if len(weights) != NUM_FEATURES:
            raise ValueError(f"expected {NUM_FEATURES} weights, got {len(weights)}")
        self.weights = weights
        self.lookahead = lookahead

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_WEIGHTS_PATH, lookahead: bool = False) -> "TetrisAgent":
        with open(path) as f:
            data = json.load(f)
        weights = data["weights"]
        if isinstance(weights, dict):
            weights = [weights[name] for name in FEATURE_NAMES]
        return cls(weights, lookahead=lookahead)

    def score_board(self, board: Board, lines: int) -> float:
        return evaluate(self.weights, board_features(board, lines))

    def best_move(self, board: Board, piece: int, next_piece: int | None = None) -> Move | None:
        """Gives back the best move for this piece, or None if every spot tops out.

        If lookahead is on and we know the next piece, each move gets judged by the
        best board we could get after placing the next piece too.
        """
        best: Move | None = None
        use_lookahead = self.lookahead and next_piece is not None

        for rotation, column, row, new_board, lines in legal_placements(board, piece):
            if use_lookahead:
                score = self._best_followup_score(new_board, next_piece, lines)
            else:
                score = self.score_board(new_board, lines)

            if best is None or score > best.score:
                best = Move(
                    piece=piece,
                    rotation=rotation,
                    column=column,
                    row=row,
                    shape=ROTATION_INFO[piece][rotation].shape,
                    lines_cleared=lines,
                    score=score,
                    board_after=new_board,
                )
        return best

    def _best_followup_score(self, board: Board, next_piece: int, lines_so_far: int) -> float:
        best = None
        for _, _, _, new_board, lines in legal_placements(board, next_piece):
            score = self.score_board(new_board, lines_so_far + lines)
            if best is None or score > best:
                best = score
        if best is None:
            # the next piece can't go anywhere, so this move would lose the game
            return float("-inf")
        return best


class RandomAgent:
    """Baseline that just picks a random legal move."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def best_move(self, board: Board, piece: int, next_piece: int | None = None) -> Move | None:
        options = list(legal_placements(board, piece))
        if not options:
            return None
        rotation, column, row, new_board, lines = self.rng.choice(options)
        return Move(piece, rotation, column, row, ROTATION_INFO[piece][rotation].shape,
                    lines, 0.0, new_board)
