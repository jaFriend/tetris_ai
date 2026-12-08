"""Piece shapes and their rotations for the AI.

The shapes come straight from TetrisGame.ShapesForm so the AI and the game
always agree on what each piece looks like. Each piece is expanded into its
list of unique rotations (an O piece has 1, I/S/Z have 2, L/J/T have 4).
"""

from game.core.game import TetrisGame

Shape = tuple[tuple[int, ...], ...]

PIECE_IDS: list[int] = [s.value for s in TetrisGame.Shapes]


def rotate_clockwise(shape: Shape) -> Shape:
    """Rotate a shape grid 90 degrees clockwise."""
    return tuple(tuple(row) for row in zip(*shape[::-1]))


def unique_rotations(shape) -> list[Shape]:
    """Return every distinct rotation of a shape, starting with the spawn orientation."""
    current: Shape = tuple(tuple(row) for row in shape)
    rotations: list[Shape] = []
    for _ in range(4):
        if current not in rotations:
            rotations.append(current)
        current = rotate_clockwise(current)
    return rotations


def _build_rotation_table() -> dict[int, list[Shape]]:
    forms = TetrisGame().ShapesForm
    return {pid: unique_rotations(forms[pid]) for pid in PIECE_IDS}


# piece id (1 to 7) -> list of rotated shapes
ROTATIONS: dict[int, list[Shape]] = _build_rotation_table()
