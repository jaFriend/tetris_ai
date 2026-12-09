"""Trains the Deep Q Learning Tetris agent.

Examples
    python train_dqn.py
    python train_dqn.py --episodes 3000

Everything saves to ai/weights/ by default
    dqn_model.npz      the trained network (evaluate.py and the game load this)
    dqn_history.csv    average and best lines per block of games for graphs
"""

import argparse

from ai.dqn import DQNConfig, DQNTrainer


def main():
    d = DQNConfig()
    p = argparse.ArgumentParser(description="Train a Deep Q Learning Tetris agent.")
    p.add_argument("--episodes", type=int, default=d.episodes)
    p.add_argument("--max-pieces", type=int, default=d.max_pieces, help="piece cap per training game")
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lr", type=float, default=d.learning_rate)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--out", default="ai/weights")
    args = p.parse_args()

    config = DQNConfig(episodes=args.episodes, max_pieces=args.max_pieces, gamma=args.gamma,
                       learning_rate=args.lr, batch_size=args.batch_size, seed=args.seed)
    DQNTrainer(config, args.out).train()
    print(f"\nSaved to {args.out}/dqn_model.npz")


if __name__ == "__main__":
    main()
