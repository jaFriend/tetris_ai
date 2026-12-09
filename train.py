"""Trains the Tetris AI with the genetic algorithm.

Examples
    python train.py                              # normal run
    python train.py --generations 40 --population 60
    python train.py --fitness score              # go for tetrises instead of surviving
    python train.py --resume                     # pick up a run that got stopped

Everything saves to ai/weights/ by default
    best_weights.json      the trained weights (the game loads this)
    training_history.csv   best, avg, and worst fitness per generation for graphs
    checkpoint.json        lets you resume with --resume
"""

import argparse

from ai.genetic import GAConfig, GeneticTrainer


def main():
    defaults = GAConfig()
    p = argparse.ArgumentParser(description="Evolve Tetris AI weights with a genetic algorithm.")
    p.add_argument("--generations", type=int, default=defaults.generations)
    p.add_argument("--population", type=int, default=defaults.population_size)
    p.add_argument("--games", type=int, default=defaults.games_per_eval, help="games per individual per generation")
    p.add_argument("--max-pieces", type=int, default=defaults.max_pieces, help="piece cap per training game")
    p.add_argument("--fitness", choices=["score", "lines"], default=defaults.fitness)
    p.add_argument("--elites", type=int, default=defaults.elite_count)
    p.add_argument("--mutation-rate", type=float, default=defaults.mutation_rate)
    p.add_argument("--mutation-strength", type=float, default=defaults.mutation_strength)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--workers", type=int, default=None, help="CPU processes (default: all cores)")
    p.add_argument("--out", default="ai/weights", help="output folder")
    p.add_argument("--resume", action="store_true", help="continue from out/checkpoint.json")
    args = p.parse_args()

    config = GAConfig(
        population_size=args.population,
        generations=args.generations,
        games_per_eval=args.games,
        max_pieces=args.max_pieces,
        fitness=args.fitness,
        elite_count=args.elites,
        mutation_rate=args.mutation_rate,
        mutation_strength=args.mutation_strength,
        seed=args.seed,
        workers=args.workers,
    )
    champion = GeneticTrainer(config, args.out).train(resume=args.resume)

    print("\nTrained weights:")
    from ai.board import FEATURE_NAMES
    for name, w in zip(FEATURE_NAMES, champion.weights):
        print(f"  {name:18s} {w:+.4f}")
    print(f"\nSaved to {args.out}/best_weights.json")


if __name__ == "__main__":
    main()
