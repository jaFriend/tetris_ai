"""Compares the AIs on the exact same seeded games.

    python evaluate.py                    # 100 games, 1000 piece cap
    python evaluate.py --games 50 --lookahead

What gets compared
    random        picks a random legal move
    hand_picked   fixed weights from a well known write up (our baseline)
    trained       our genetic algorithm weights from ai/weights/best_weights.json
    trained+next  same weights but also looking at the next piece (with --lookahead)
    dqn           our Deep Q Learning network from ai/weights/dqn_model.npz

Saves every game to ai/weights/evaluation_games.csv and the summary to
ai/weights/evaluation_summary.csv.
"""

import argparse
import csv
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai.agent import DEFAULT_WEIGHTS_PATH, HAND_PICKED_WEIGHTS, RandomAgent, TetrisAgent
from ai.dqn import DEFAULT_DQN_PATH, DQNAgent
from ai.simulator import play_game

TEST_SEED_START = 2_000_000  # these seeds never get used in training or validation


def make_agent(name: str, weights_path: str, seed: int, dqn_path: str = str(DEFAULT_DQN_PATH)):
    if name == "random":
        return RandomAgent(seed)
    if name == "hand_picked":
        return TetrisAgent(HAND_PICKED_WEIGHTS)
    if name == "trained":
        return TetrisAgent.from_file(weights_path)
    if name == "trained+next":
        return TetrisAgent.from_file(weights_path, lookahead=True)
    if name == "dqn":
        return DQNAgent.from_file(dqn_path)
    raise ValueError(name)


def run_one(args):
    name, weights_path, dqn_path, seed, max_pieces = args
    r = play_game(make_agent(name, weights_path, seed, dqn_path), seed=seed, max_pieces=max_pieces)
    return name, r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--max-pieces", type=int, default=1000)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    p.add_argument("--dqn", default=str(DEFAULT_DQN_PATH), help="Deep Q Learning model file")
    p.add_argument("--lookahead", action="store_true", help="also test trained weights with next piece lookahead (slower)")
    p.add_argument("--out", default="ai/weights")
    args = p.parse_args()

    agents = ["random", "hand_picked"]
    if Path(args.weights).exists():
        agents.append("trained")
        if args.lookahead:
            agents.append("trained+next")
    else:
        print(f"No trained weights at {args.weights}, run train.py first. Comparing baselines only.")
    if Path(args.dqn).exists():
        agents.append("dqn")

    seeds = [TEST_SEED_START + i for i in range(args.games)]
    jobs = [(a, args.weights, args.dqn, s, args.max_pieces) for a in agents for s in seeds]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_one, jobs))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "evaluation_games.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "seed", "lines", "pieces", "score", "tetrises", "topped_out", "ms_per_move"])
        for name, r in results:
            w.writerow([name, r.seed, r.lines, r.pieces, r.score, r.tetrises, r.topped_out, round(r.ms_per_move, 3)])

    header = f"{'agent':14s} {'avg lines':>10s} {'best':>6s} {'avg score':>10s} {'tetrises':>9s} {'topped out':>11s} {'ms/move':>8s}"
    print(f"\n{args.games} games each, capped at {args.max_pieces} pieces\n")
    print(header)
    print("-" * len(header))
    summary_rows = []
    for name in agents:
        rs = [r for n, r in results if n == name]
        row = {
            "agent": name,
            "avg_lines": statistics.mean(r.lines for r in rs),
            "stdev_lines": statistics.pstdev(r.lines for r in rs),
            "best_lines": max(r.lines for r in rs),
            "avg_score": statistics.mean(r.score for r in rs),
            "avg_tetrises": statistics.mean(r.tetrises for r in rs),
            "topped_out_pct": 100 * sum(r.topped_out for r in rs) / len(rs),
            "ms_per_move": statistics.mean(r.ms_per_move for r in rs),
        }
        summary_rows.append(row)
        print(f"{name:14s} {row['avg_lines']:10.1f} {row['best_lines']:6d} {row['avg_score']:10.0f} "
              f"{row['avg_tetrises']:9.1f} {row['topped_out_pct']:10.0f}% {row['ms_per_move']:8.2f}")

    with open(out / "evaluation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        for row in summary_rows:
            w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
