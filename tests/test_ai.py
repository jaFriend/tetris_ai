"""Run these with   python -m unittest discover tests"""

import tempfile
import unittest

from ai.agent import RandomAgent, TetrisAgent
from ai.board import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    FEATURE_NAMES,
    board_features,
    clear_lines,
    drop,
    empty_board,
)
from ai.genetic import GAConfig, GeneticTrainer, crossover, Individual, normalize
from ai.pieces import ROTATIONS
from ai.simulator import PieceGenerator, play_game

I, O, L, J, S, Z, T = 1, 2, 3, 4, 5, 6, 7


def feature(board, name, lines=0):
    return board_features(board, lines)[FEATURE_NAMES.index(name)]


class TestPieces(unittest.TestCase):
    def test_every_piece_has_four_cells(self):
        for pid, rotations in ROTATIONS.items():
            for shape in rotations:
                self.assertEqual(sum(1 for row in shape for v in row if v), 4, f"piece {pid}")

    def test_rotation_counts(self):
        counts = {pid: len(r) for pid, r in ROTATIONS.items()}
        self.assertEqual(counts, {I: 2, O: 1, L: 4, J: 4, S: 2, Z: 2, T: 4})


class TestBoard(unittest.TestCase):
    def test_drop_lands_on_floor(self):
        board, lines = drop(empty_board(), O, 0, 0)
        self.assertEqual(lines, 0)
        self.assertTrue(board[BOARD_HEIGHT - 1][0] and board[BOARD_HEIGHT - 2][1])
        self.assertFalse(board[BOARD_HEIGHT - 3][0])

    def test_drop_stacks_on_pieces(self):
        board, _ = drop(empty_board(), O, 0, 0)
        board, _ = drop(board, O, 0, 0)
        self.assertTrue(board[BOARD_HEIGHT - 4][0])
        self.assertEqual(feature(board, "aggregate_height"), 8)

    def test_out_of_bounds_is_illegal(self):
        self.assertIsNone(drop(empty_board(), I, 0, BOARD_WIDTH - 3))  # a flat I is 4 wide so it doesn't fit there
        self.assertIsNone(drop(empty_board(), O, 5, 0))                  # O only has one rotation

    def test_line_clear(self):
        board = empty_board()
        for col in range(0, 8, 2):
            board, _ = drop(board, O, 0, col)
        board, lines = drop(board, O, 0, 8)
        self.assertEqual(lines, 2)
        self.assertEqual(board, empty_board())

    def test_clear_lines_keeps_rows_above(self):
        board = empty_board()
        board[BOARD_HEIGHT - 1] = [1] * BOARD_WIDTH
        board[BOARD_HEIGHT - 2][3] = 7
        board, lines = clear_lines(board)
        self.assertEqual(lines, 1)
        self.assertEqual(board[BOARD_HEIGHT - 1][3], 7)

    def test_holes_and_bumpiness(self):
        board = empty_board()
        board[BOARD_HEIGHT - 3][0] = 1  # column 0 is 3 tall with 2 holes under it
        self.assertEqual(feature(board, "holes"), 2)
        self.assertEqual(feature(board, "max_height"), 3)
        self.assertEqual(feature(board, "bumpiness"), 3)

    def test_wells(self):
        board = empty_board()
        for c in range(1, BOARD_WIDTH):
            for r in range(BOARD_HEIGHT - 3, BOARD_HEIGHT):
                board[r][c] = 1
        # column 0 is a well 3 deep against the wall
        self.assertEqual(feature(board, "wells"), 3)

    def test_top_out(self):
        board = empty_board()
        for r in range(BOARD_HEIGHT):
            board[r][4] = 1
        self.assertIsNone(drop(board, O, 0, 4))


class TestAgent(unittest.TestCase):
    def test_takes_the_line_clear(self):
        board = empty_board()
        board[BOARD_HEIGHT - 1] = [1] * 6 + [0] * 4
        move = TetrisAgent().best_move(board, I)
        self.assertEqual((move.column, move.lines_cleared), (6, 1))

    def test_lookahead_returns_legal_move(self):
        move = TetrisAgent(lookahead=True).best_move(empty_board(), T, I)
        self.assertIsNotNone(move)

    def test_ai_beats_random(self):
        smart = play_game(TetrisAgent(), seed=5, max_pieces=300)
        dumb = play_game(RandomAgent(5), seed=5, max_pieces=300)
        self.assertGreater(smart.lines, dumb.lines + 50)


class TestSimulator(unittest.TestCase):
    def test_seeded_games_repeat(self):
        a, b = PieceGenerator(42), PieceGenerator(42)
        self.assertEqual([a.next() for _ in range(50)], [b.next() for _ in range(50)])

    def test_seven_bag(self):
        gen = PieceGenerator(1)
        self.assertEqual(sorted(gen.next() for _ in range(7)), [1, 2, 3, 4, 5, 6, 7])


class TestGenetic(unittest.TestCase):
    def test_normalize(self):
        self.assertAlmostEqual(sum(w * w for w in normalize([3, 4, 0, 0, 0, 0, 0])), 1.0)

    def test_crossover_leans_to_fitter_parent(self):
        a = Individual(normalize([1, 0, 0, 0, 0, 0, 0]), fitness=9)
        b = Individual(normalize([0, 1, 0, 0, 0, 0, 0]), fitness=1)
        child = crossover(a, b)
        self.assertGreater(child[0], child[1])

    def test_tiny_training_run(self):
        with tempfile.TemporaryDirectory() as out:
            cfg = GAConfig(population_size=6, generations=2, games_per_eval=1, max_pieces=40,
                           validation_games=2, finalists=2, workers=1)
            champ = GeneticTrainer(cfg, out).train(log=lambda *_: None)
            self.assertEqual(len(champ.weights), len(FEATURE_NAMES))
            agent = TetrisAgent.from_file(f"{out}/best_weights.json")
            self.assertIsNotNone(agent.best_move(empty_board(), T))


class TestDQN(unittest.TestCase):
    def test_backprop_matches_numeric_gradient(self):
        import numpy as np
        from ai.dqn import ValueNetwork
        net = ValueNetwork((3, 5, 4, 1), lr=0.0, seed=1)
        X, y = np.random.default_rng(0).random((6, 3)), np.random.default_rng(1).random(6)

        def loss():
            return float(np.mean((net.predict(X) - y) ** 2))

        eps = 1e-6
        net.W[0][1, 2] += eps; lp = loss()
        net.W[0][1, 2] -= 2 * eps; lm = loss()
        net.W[0][1, 2] += eps
        numeric = (lp - lm) / (2 * eps)

        before = net.W[0][1, 2]
        net.lr = 1.0
        net.t = 0
        net.train_step(X, y)
        # Adam's first step moves each weight by lr times the sign of the gradient
        self.assertAlmostEqual(before - net.W[0][1, 2], np.sign(numeric), places=4)

    def test_network_can_fit(self):
        import numpy as np
        from ai.dqn import ValueNetwork
        net = ValueNetwork((3, 32, 1), lr=1e-2)
        X = np.random.default_rng(0).random((256, 3))
        for _ in range(300):
            loss = net.train_step(X, X.sum(axis=1))
        self.assertLess(loss, 0.01)

    def test_tiny_dqn_training_run(self):
        from ai.dqn import DQNAgent, DQNConfig, DQNTrainer
        with tempfile.TemporaryDirectory() as out:
            cfg = DQNConfig(episodes=30, max_pieces=50, min_memory=100, batch_size=64, report_every=10)
            DQNTrainer(cfg, out).train(log=lambda *_: None)
            agent = DQNAgent.from_file(f"{out}/dqn_model.npz")
            self.assertIsNotNone(agent.best_move(empty_board(), T, I))


if __name__ == "__main__":
    unittest.main()
