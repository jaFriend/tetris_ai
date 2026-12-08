"""Board logic the AI needs: dropping a piece, clearing lines, and measuring a board.

A board is the same format TetrisGame uses: a list of 20 rows, each a list of
10 ints. Row 0 is the top. 0 means empty, any other number is a filled cell.

Everything here is pure Python with no Pygame, so it runs fast and headless.
"""

from dataclasses import dataclass

from ai.pieces import ROTATIONS, Shape

BOARD_HEIGHT = 20
BOARD_WIDTH = 10

Board = list[list[int]]


def empty_board() -> Board:
    return [[0] * BOARD_WIDTH for _ in range(BOARD_HEIGHT)]


# ---------------------------------------------------------------------------
# Precomputed info about every rotation of every piece so the move search
# does not have to rescan the shape grids thousands of times per game.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RotationInfo:
    shape: Shape
    width: int
    height: int
    cells: tuple[tuple[int, int, int], ...]   # (row offset, col offset, value)
    bottoms: tuple[int, ...]                  # lowest filled row offset in each shape column


def _rotation_info(shape: Shape) -> RotationInfo:
    height = len(shape)
    width = len(shape[0])
    cells = tuple(
        (r, c, shape[r][c])
        for r in range(height)
        for c in range(width)
        if shape[r][c]
    )
    bottoms = tuple(
        max(r for r in range(height) if shape[r][c])
        for c in range(width)
    )
    return RotationInfo(shape, width, height, cells, bottoms)


ROTATION_INFO: dict[int, list[RotationInfo]] = {
    pid: [_rotation_info(s) for s in shapes] for pid, shapes in ROTATIONS.items()
}


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

def column_tops(board: Board) -> list[int]:
    """Row index of the highest filled cell in each column (BOARD_HEIGHT if empty)."""
    tops = []
    for c in range(BOARD_WIDTH):
        top = BOARD_HEIGHT
        for r in range(BOARD_HEIGHT):
            if board[r][c]:
                top = r
                break
        tops.append(top)
    return tops


def landing_row(tops: list[int], info: RotationInfo, column: int) -> int:
    """Row where the top of the shape ends up after a straight hard drop.

    Returns a negative number if the piece would stick out of the top of the
    board, which means that placement is not possible (game over).
    """
    return min(tops[column + j] - 1 - info.bottoms[j] for j in range(info.width))


def clear_lines(board: Board) -> tuple[Board, int]:
    """Remove full rows and add empty rows on top. Returns (new board, lines cleared)."""
    kept = [row for row in board if not all(row)]
    cleared = BOARD_HEIGHT - len(kept)
    if cleared:
        kept = [[0] * BOARD_WIDTH for _ in range(cleared)] + kept
    return kept, cleared


def place(board: Board, info: RotationInfo, column: int, row: int) -> tuple[Board, int]:
    """Copy the board, stamp the shape at (row, column), and clear any full lines."""
    new_board = [r[:] for r in board]
    for dr, dc, value in info.cells:
        new_board[row + dr][column + dc] = value
    return clear_lines(new_board)


def drop(board: Board, piece: int, rotation: int, column: int) -> tuple[Board, int] | None:
    """Hard drop a piece with a given rotation index and left column.

    Returns (new board, lines cleared), or None if the move is illegal or tops out.
    """
    rotations = ROTATION_INFO[piece]
    if not 0 <= rotation < len(rotations):
        return None
    info = rotations[rotation]
    if not 0 <= column <= BOARD_WIDTH - info.width:
        return None
    row = landing_row(column_tops(board), info, column)
    if row < 0:
        return None
    return place(board, info, column, row)


# ---------------------------------------------------------------------------
# Board features used by the evaluation function
# ---------------------------------------------------------------------------

FEATURE_NAMES: tuple[str, ...] = (
    "lines_cleared",     # lines cleared by this move (good)
    "aggregate_height",  # sum of all column heights
    "max_height",        # tallest column
    "holes",             # empty cells with a filled cell somewhere above them
    "bumpiness",         # sum of height differences between neighboring columns
    "wells",             # total depth of narrow gaps that only an I piece fits well
    "row_transitions",   # filled/empty switches along each row, counting walls as filled
)

NUM_FEATURES = len(FEATURE_NAMES)


def board_features(board: Board, lines_cleared: int) -> list[float]:
    """Measure a board after a move. Order matches FEATURE_NAMES."""
    heights = []
    holes = 0
    for c in range(BOARD_WIDTH):
        height = 0
        for r in range(BOARD_HEIGHT):
            if board[r][c]:
                if not height:
                    height = BOARD_HEIGHT - r
            elif height:
                holes += 1
        heights.append(height)

    aggregate_height = sum(heights)
    max_height = max(heights)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(BOARD_WIDTH - 1))

    wells = 0
    for c in range(BOARD_WIDTH):
        left = heights[c - 1] if c > 0 else BOARD_HEIGHT
        right = heights[c + 1] if c < BOARD_WIDTH - 1 else BOARD_HEIGHT
        depth = min(left, right) - heights[c]
        if depth > 0:
            wells += depth

    # Only rows at or below the tallest column can have transitions.
    row_transitions = 0
    for r in range(BOARD_HEIGHT - max_height, BOARD_HEIGHT):
        row = board[r]
        prev_filled = True  # left wall
        for c in range(BOARD_WIDTH):
            filled = row[c] != 0
            if filled != prev_filled:
                row_transitions += 1
            prev_filled = filled
        if not prev_filled:  # right wall
            row_transitions += 1

    return [
        float(lines_cleared),
        float(aggregate_height),
        float(max_height),
        float(holes),
        float(bumpiness),
        float(wells),
        float(row_transitions),
    ]
