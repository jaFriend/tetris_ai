"""Watch the AI play right in the terminal (no Pygame needed).

    python watch_ai.py                 # uses trained weights if we have them, otherwise hand picked
    python watch_ai.py --delay 0.02 --pieces 300 --lookahead
"""

import argparse
import os
import time

from ai.agent import DEFAULT_WEIGHTS_PATH, TetrisAgent
from ai.board import empty_board
from ai.simulator import LINE_SCORES, PieceGenerator

PIECE_CHARS = {0: " .", 1: "[]", 2: "[]", 3: "[]", 4: "[]", 5: "[]", 6: "[]", 7: "[]"}
PIECE_NAMES = {1: "I", 2: "O", 3: "L", 4: "J", 5: "S", 6: "Z", 7: "T"}


def render(board, info: str) -> str:
    lines = ["<!" + "".join(PIECE_CHARS[v] for v in row) + "!>" for row in board]
    lines.append("<!" + "==" * len(board[0]) + "!>")
    lines.append(info)
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pieces", type=int, default=500)
    p.add_argument("--delay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--lookahead", action="store_true")
    args = p.parse_args()

    if DEFAULT_WEIGHTS_PATH.exists():
        agent, label = TetrisAgent.from_file(lookahead=args.lookahead), "trained"
    else:
        agent, label = TetrisAgent(lookahead=args.lookahead), "hand picked"

    gen = PieceGenerator(args.seed)
    board, current, upcoming = empty_board(), gen.next(), gen.next()
    lines = score = 0

    for n in range(1, args.pieces + 1):
        move = agent.best_move(board, current, upcoming)
        if move is None:
            print("\nTopped out!")
            break
        board = move.board_after
        lines += move.lines_cleared
        score += LINE_SCORES[move.lines_cleared]
        os.system("cls" if os.name == "nt" else "clear")
        print(render(board, f"{label} AI | piece {n} | next {PIECE_NAMES[upcoming]} | lines {lines} | score {score}"))
        current, upcoming = upcoming, gen.next()
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
