"""Headless Tetris used for training and benchmarking.

No graphics, no gravity, no timing. Each turn the agent picks a final placement
and the piece is hard dropped there. This is thousands of times faster than the
Pygame game, which is what makes genetic algorithm training practical.
"""

import random
import time
from dataclasses import dataclass

from ai.board import Board, empty_board
from ai.pieces import PIECE_IDS

# Classic Nintendo scoring at level 0 for 1, 2, 3, and 4 lines.
LINE_SCORES = {0: 0, 1: 40, 2: 100, 3: 300, 4: 1200}


class PieceGenerator:
    """7 bag randomizer: every piece shows up once per shuffled bag of 7.

    The same seed always produces the same piece sequence, so different AIs
    can be compared on exactly the same games.
    """

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.bag: list[int] = []

    def next(self) -> int:
        if not self.bag:
            self.bag = list(PIECE_IDS)
            self.rng.shuffle(self.bag)
        return self.bag.pop()


@dataclass
class GameResult:
    seed: int | None
    lines: int
    pieces: int
    score: int
    tetrises: int
    topped_out: bool
    seconds: float

    @property
    def ms_per_move(self) -> float:
        return 1000 * self.seconds / max(self.pieces, 1)


def play_game(agent, seed: int | None = None, max_pieces: int = 500,
              board: Board | None = None) -> GameResult:
    """Let an agent play one game until it tops out or places max_pieces pieces.

    `agent` is anything with best_move(board, piece, next_piece).
    """
    gen = PieceGenerator(seed)
    board = board if board is not None else empty_board()
    current, upcoming = gen.next(), gen.next()

    lines = pieces = score = tetrises = 0
    topped_out = False
    start = time.perf_counter()

    while pieces < max_pieces:
        move = agent.best_move(board, current, upcoming)
        if move is None:
            topped_out = True
            break
        board = move.board_after
        lines += move.lines_cleared
        score += LINE_SCORES[move.lines_cleared]
        tetrises += move.lines_cleared == 4
        pieces += 1
        current, upcoming = upcoming, gen.next()

    return GameResult(seed, lines, pieces, score, tetrises, topped_out,
                      time.perf_counter() - start)
