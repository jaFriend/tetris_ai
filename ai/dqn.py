"""Deep Q Learning agent for Tetris.

Instead of a fixed weighted sum of features (the genetic algorithm's approach),
a small neural network learns how good a board is through reinforcement learning.

How it works:
  * The move search is the same as TetrisAgent: try every rotation and column.
  * For each resulting board ("afterstate") the network predicts a value V,
    meaning how much future reward to expect from that board.
  * The agent picks the placement with the highest V. During training it
    sometimes picks a random move instead (epsilon greedy exploration).
  * Rewards: +1 for every piece placed, +lines^2 for line clears
    (so 4 lines at once is worth far more than 4 singles), and -200 for topping out.
  * Learning target (the Bellman equation):  V(board) = reward + gamma * V(next board)
    Transitions are stored in a replay memory and the network is trained on
    random batches from it.

The network is a 3 layer perceptron written in NumPy (forward pass, backprop,
and the Adam optimizer), so it has no heavy dependencies.
"""

import csv
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai.agent import Move, legal_placements
from ai.board import NUM_FEATURES, ROTATION_INFO, Board, board_features, empty_board
from ai.simulator import PieceGenerator

DEFAULT_DQN_PATH = Path(__file__).parent / "weights" / "dqn_model.npz"

# Rough maximums for each feature so the network sees inputs around 0 to 1.
# Order matches FEATURE_NAMES in board.py.
FEATURE_SCALE = np.array([4, 200, 20, 100, 100, 100, 200], dtype=np.float64)


def features_array(board: Board, lines: int) -> np.ndarray:
    return np.array(board_features(board, lines), dtype=np.float64) / FEATURE_SCALE


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

class ValueNetwork:
    """Fully connected network: features -> 64 ReLU -> 64 ReLU -> 1 value."""

    def __init__(self, sizes=(NUM_FEATURES, 64, 64, 1), lr: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.lr = lr
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        # Adam optimizer state
        self.t = 0
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
        return h[:, 0]

    def train_step(self, X: np.ndarray, targets: np.ndarray) -> float:
        """One gradient step of mean squared error. Returns the loss."""
        # forward pass, keeping each layer's output for backprop
        activations = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
            activations.append(h)
        pred = h[:, 0]
        error = pred - targets
        loss = float(np.mean(error ** 2))

        # backward pass
        grad = (2 / len(X)) * error[:, None]
        grads_W, grads_b = [], []
        for i in reversed(range(len(self.W))):
            grads_W.append(activations[i].T @ grad)
            grads_b.append(grad.sum(axis=0))
            if i > 0:
                grad = (grad @ self.W[i].T) * (activations[i] > 0)
        grads_W.reverse()
        grads_b.reverse()

        # Adam update
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.W)):
            for param, g, m, v in ((self.W, grads_W, self.mW, self.vW), (self.b, grads_b, self.mb, self.vb)):
                m[i] = b1 * m[i] + (1 - b1) * g[i]
                v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
                m_hat = m[i] / (1 - b1 ** self.t)
                v_hat = v[i] / (1 - b2 ** self.t)
                param[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
        return loss

    def copy_params(self) -> dict:
        return {"W": [w.copy() for w in self.W], "b": [b.copy() for b in self.b]}

    def save(self, path: str | Path):
        arrays = {f"W{i}": w for i, w in enumerate(self.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "ValueNetwork":
        data = np.load(path)
        n = len([k for k in data.files if k.startswith("W")])
        W = [data[f"W{i}"] for i in range(n)]
        sizes = tuple([W[0].shape[0]] + [w.shape[1] for w in W])
        net = cls(sizes)
        net.W = W
        net.b = [data[f"b{i}"] for i in range(n)]
        return net


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """Plays Tetris by picking the placement whose resulting board the network values most.

    Has the same best_move interface as TetrisAgent, so the simulator, benchmark,
    and game can use either one.
    """

    def __init__(self, network: ValueNetwork | None = None, epsilon: float = 0.0, seed: int | None = None):
        self.network = network or ValueNetwork()
        self.epsilon = epsilon
        self.rng = random.Random(seed)

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_DQN_PATH) -> "DQNAgent":
        return cls(ValueNetwork.load(path))

    def best_move(self, board: Board, piece: int, next_piece: int | None = None) -> Move | None:
        options = list(legal_placements(board, piece))
        if not options:
            return None
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            index = self.rng.randrange(len(options))
            values = None
        else:
            X = np.stack([features_array(b, lines) for _, _, _, b, lines in options])
            values = self.network.predict(X)
            index = int(np.argmax(values))
        rotation, column, row, new_board, lines = options[index]
        score = float(values[index]) if values is not None else 0.0
        return Move(piece, rotation, column, row, ROTATION_INFO[piece][rotation].shape,
                    lines, score, new_board)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class DQNConfig:
    episodes: int = 2000
    max_pieces: int = 500          # cap per training game (not a loss, just the end of the episode)
    gamma: float = 0.99            # how much future reward matters (0.99 looks about 100 moves ahead)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.0
    epsilon_decay_fraction: float = 0.6  # explore less and less over the first 60% of episodes
    memory_size: int = 30_000
    batch_size: int = 512
    train_steps_per_episode: int = 8
    min_memory: int = 2_000        # start learning once this many moves are stored
    learning_rate: float = 5e-4
    report_every: int = 25         # episodes per progress report / graph point
    reward_per_piece: float = 1.0
    line_reward: float = 1.0       # times lines^2
    game_over_penalty: float = -200.0
    seed: int = 0


@dataclass
class DQNBlockStats:
    episode: int          # last episode in this block
    avg_lines: float
    best_lines: int
    avg_pieces: float
    epsilon: float
    loss: float
    seconds: float


class DQNTrainer:
    def __init__(self, config: DQNConfig, out_dir: str | Path):
        self.config = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.network = ValueNetwork(lr=config.learning_rate, seed=config.seed)
        self.memory: deque = deque(maxlen=config.memory_size)
        self.rng = random.Random(config.seed)
        self.np_rng = np.random.default_rng(config.seed)
        self.history: list[DQNBlockStats] = []

    def epsilon_for(self, episode: int) -> float:
        cfg = self.config
        decay_episodes = max(1, int(cfg.episodes * cfg.epsilon_decay_fraction))
        frac = min(episode / decay_episodes, 1.0)
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    def play_episode(self, epsilon: float, seed: int) -> tuple[int, int]:
        """Play one game, storing every transition in replay memory. Returns (lines, pieces)."""
        cfg = self.config
        agent = DQNAgent(self.network, epsilon=epsilon, seed=self.rng.randrange(1 << 30))
        gen = PieceGenerator(seed)
        board = empty_board()
        state = features_array(board, 0)
        current, upcoming = gen.next(), gen.next()
        lines = pieces = 0

        while pieces < cfg.max_pieces:
            move = agent.best_move(board, current, upcoming)
            if move is None:
                # Topped out: the current board has no legal placement left, so its
                # value is just the game over penalty (nothing to bootstrap from).
                self.memory.append((state, state, cfg.game_over_penalty, True))
                break
            reward = cfg.reward_per_piece + cfg.line_reward * move.lines_cleared ** 2
            next_state = features_array(move.board_after, move.lines_cleared)
            self.memory.append((state, next_state, reward, False))
            state, board = next_state, move.board_after
            lines += move.lines_cleared
            pieces += 1
            current, upcoming = upcoming, gen.next()
        return lines, pieces

    def learn(self) -> float:
        cfg = self.config
        if len(self.memory) < cfg.min_memory:
            return 0.0
        losses = []
        for _ in range(cfg.train_steps_per_episode):
            batch = self.rng.sample(self.memory, min(cfg.batch_size, len(self.memory)))
            states = np.stack([b[0] for b in batch])
            next_states = np.stack([b[1] for b in batch])
            rewards = np.array([b[2] for b in batch])
            done = np.array([b[3] for b in batch], dtype=np.float64)
            # V(state) should equal reward + gamma * V(next state), or just reward if the game ended
            targets = rewards + cfg.gamma * self.network.predict(next_states) * (1 - done)
            losses.append(self.network.train_step(states, targets))
        return float(np.mean(losses))

    def train(self, log=print, on_block=None, should_stop=None) -> ValueNetwork | None:
        """Run training. on_block(stats, network_params) is called every report_every episodes.
        Returns the trained network, or None if should_stop() ended it early."""
        cfg = self.config
        block_lines, block_pieces, block_losses = [], [], []
        best_block = -1.0
        t0 = time.perf_counter()

        for episode in range(cfg.episodes):
            if should_stop is not None and should_stop():
                log("Training stopped early")
                return None
            epsilon = self.epsilon_for(episode)
            lines, pieces = self.play_episode(epsilon, seed=episode)
            loss = self.learn()
            block_lines.append(lines)
            block_pieces.append(pieces)
            block_losses.append(loss)

            if (episode + 1) % cfg.report_every == 0 or episode == cfg.episodes - 1:
                stats = DQNBlockStats(
                    episode=episode,
                    avg_lines=float(np.mean(block_lines)),
                    best_lines=int(max(block_lines)),
                    avg_pieces=float(np.mean(block_pieces)),
                    epsilon=epsilon,
                    loss=float(np.mean(block_losses)),
                    seconds=time.perf_counter() - t0,
                )
                self.history.append(stats)
                self.write_history_csv()
                log(f"episode {episode + 1:5d} | avg lines {stats.avg_lines:6.1f} | best {stats.best_lines:4d} "
                    f"| epsilon {epsilon:.2f} | loss {stats.loss:8.3f} | {stats.seconds:6.1f}s")
                if on_block is not None:
                    on_block(stats, self.network.copy_params())
                # Training performance swings between blocks, so keep the best
                # snapshot seen once exploration is over (epsilon 0).
                if epsilon == 0 and stats.avg_lines > best_block:
                    best_block = stats.avg_lines
                    self.network.save(self.out_dir / "dqn_model.npz")
                block_lines, block_pieces, block_losses = [], [], []

        if best_block < 0:  # exploration never finished (very short run)
            self.network.save(self.out_dir / "dqn_model.npz")
        return ValueNetwork.load(self.out_dir / "dqn_model.npz")

    def write_history_csv(self):
        with open(self.out_dir / "dqn_history.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "avg_lines", "best_lines", "avg_pieces", "epsilon", "loss", "seconds"])
            for s in self.history:
                writer.writerow([s.episode + 1, round(s.avg_lines, 2), s.best_lines, round(s.avg_pieces, 1),
                                 round(s.epsilon, 3), round(s.loss, 4), round(s.seconds, 1)])


def network_from_params(params: dict) -> ValueNetwork:
    sizes = tuple([params["W"][0].shape[0]] + [w.shape[1] for w in params["W"]])
    net = ValueNetwork(sizes)
    net.W = [w.copy() for w in params["W"]]
    net.b = [b.copy() for b in params["b"]]
    return net
