"""Genetic algorithm that evolves the weights of the evaluation function.

Each individual is a list of weights, one per board feature. An individual's
fitness is how well a TetrisAgent with those weights plays a few games. Every
generation:

  1. Every individual plays the same set of seeded games (fair comparison).
  2. The best few (elites) are copied to the next generation unchanged.
  3. The rest of the next generation is bred: two parents are picked by
     tournament selection, combined with a fitness weighted average
     (crossover), then randomly nudged (mutation).

New seeds are used each generation so the AI learns to play Tetris in general
instead of memorizing one piece sequence.
"""

import csv
import json
import math
import random
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from ai.agent import TetrisAgent
from ai.board import FEATURE_NAMES, NUM_FEATURES
from ai.simulator import play_game

class TrainingStopped(Exception):
    """Raised inside train() when should_stop() returns True."""


# Seeds used to pick the final champion. Training seeds never overlap these.
VALIDATION_SEED_START = 1_000_000


@dataclass
class GAConfig:
    population_size: int = 40
    generations: int = 15
    games_per_eval: int = 5
    max_pieces: int = 1000
    fitness: str = "lines"          # "lines" (survive and clear) or "score" (chase tetrises)
    elite_count: int = 2
    tournament_size: int = 5
    mutation_rate: float = 0.2      # chance each weight gets nudged
    mutation_strength: float = 0.2  # size of the nudge
    seed: int = 0
    workers: int | None = None      # None = use every CPU core
    validation_games: int = 10
    finalists: int = 5


@dataclass
class Individual:
    weights: list[float]
    fitness: float = 0.0
    avg_lines: float = 0.0
    avg_score: float = 0.0
    avg_pieces: float = 0.0


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    avg_fitness: float
    worst_fitness: float
    best_avg_lines: float
    best_avg_score: float
    best_weights: list[float]
    seconds: float


# ---------------------------------------------------------------------------
# Weight helpers
# ---------------------------------------------------------------------------

def normalize(weights: list[float]) -> list[float]:
    """Scale to length 1. Only the direction of the weight vector matters for
    picking moves, so this keeps weights from drifting to huge values."""
    length = math.sqrt(sum(w * w for w in weights))
    if length == 0:
        return [1.0 / math.sqrt(len(weights))] * len(weights)
    return [w / length for w in weights]


def random_weights(rng: random.Random) -> list[float]:
    return normalize([rng.uniform(-1, 1) for _ in range(NUM_FEATURES)])


def crossover(a: Individual, b: Individual) -> list[float]:
    """Weighted average of two parents, leaning toward the fitter one."""
    fa, fb = max(a.fitness, 0.0), max(b.fitness, 0.0)
    if fa + fb == 0:
        fa = fb = 1.0
    return normalize([fa * wa + fb * wb for wa, wb in zip(a.weights, b.weights)])


def mutate(weights: list[float], rng: random.Random, rate: float, strength: float) -> list[float]:
    return normalize([
        w + rng.uniform(-strength, strength) if rng.random() < rate else w
        for w in weights
    ])


def tournament(population: list[Individual], rng: random.Random, size: int) -> Individual:
    contestants = rng.sample(population, min(size, len(population)))
    return max(contestants, key=lambda ind: ind.fitness)


# ---------------------------------------------------------------------------
# Fitness (top level function so worker processes can run it)
# ---------------------------------------------------------------------------

def evaluate_weights(args: tuple[list[float], list[int], int, str]) -> tuple[float, float, float, float]:
    """Play one game per seed. Returns (fitness, avg lines, avg score, avg pieces)."""
    weights, seeds, max_pieces, fitness_kind = args
    agent = TetrisAgent(weights)
    results = [play_game(agent, seed=s, max_pieces=max_pieces) for s in seeds]
    n = len(results)
    avg_lines = sum(r.lines for r in results) / n
    avg_score = sum(r.score for r in results) / n
    avg_pieces = sum(r.pieces for r in results) / n
    fitness = avg_score if fitness_kind == "score" else avg_lines
    return fitness, avg_lines, avg_score, avg_pieces


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@dataclass
class GeneticTrainer:
    config: GAConfig
    out_dir: Path
    history: list[GenerationStats] = field(default_factory=list)

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(self.config.seed)
        self.population: list[Individual] = []
        self.start_generation = 0

    # -- checkpointing so long runs can be stopped and resumed ---------------

    @property
    def checkpoint_path(self) -> Path:
        return self.out_dir / "checkpoint.json"

    def save_checkpoint(self, next_generation: int):
        data = {
            "next_generation": next_generation,
            "rng_state": self.rng.getstate(),
            "population": [ind.weights for ind in self.population],
            "history": [s.__dict__ for s in self.history],
        }
        self.checkpoint_path.write_text(json.dumps(data))

    def load_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        data = json.loads(self.checkpoint_path.read_text())
        self.start_generation = data["next_generation"]
        version, internal, gauss = data["rng_state"]
        self.rng.setstate((version, tuple(internal), gauss))
        self.population = [Individual(w) for w in data["population"]]
        self.history = [GenerationStats(**s) for s in data["history"]]
        return True

    # -- main loop -----------------------------------------------------------

    def evaluate_population(self, pool, seeds: list[int], should_stop=None):
        cfg = self.config
        futures = {
            pool.submit(evaluate_weights, (ind.weights, seeds, cfg.max_pieces, cfg.fitness)): ind
            for ind in self.population
        }
        pending = set(futures)
        while pending:
            if should_stop is not None and should_stop():
                for f in pending:
                    f.cancel()
                raise TrainingStopped
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for f in done:
                ind = futures[f]
                ind.fitness, ind.avg_lines, ind.avg_score, ind.avg_pieces = f.result()

    def next_generation(self) -> list[Individual]:
        cfg = self.config
        ranked = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)
        children = [Individual(list(ind.weights)) for ind in ranked[:cfg.elite_count]]
        while len(children) < cfg.population_size:
            a = tournament(self.population, self.rng, cfg.tournament_size)
            b = tournament(self.population, self.rng, cfg.tournament_size)
            child = mutate(crossover(a, b), self.rng, cfg.mutation_rate, cfg.mutation_strength)
            children.append(Individual(child))
        return children

    def train(self, resume: bool = False, log=print, on_generation=None,
              should_stop=None) -> Individual | None:
        """Run the whole training loop.

        on_generation(stats) is called after every generation (the Train AI screen
        uses it to update the graph). should_stop() is checked while training; if it
        returns True, training stops early and this returns None.
        """
        cfg = self.config
        if not (resume and self.load_checkpoint()):
            self.population = [Individual(random_weights(self.rng)) for _ in range(cfg.population_size)]
            self.history = []
            self.start_generation = 0
        else:
            log(f"Resuming at generation {self.start_generation}")

        pool = ProcessPoolExecutor(max_workers=cfg.workers)
        try:
            for gen in range(self.start_generation, cfg.generations):
                t0 = time.perf_counter()
                seeds = [gen * 1000 + i for i in range(cfg.games_per_eval)]
                self.evaluate_population(pool, seeds, should_stop)

                ranked = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)
                best = ranked[0]
                stats = GenerationStats(
                    generation=gen,
                    best_fitness=best.fitness,
                    avg_fitness=sum(i.fitness for i in ranked) / len(ranked),
                    worst_fitness=ranked[-1].fitness,
                    best_avg_lines=best.avg_lines,
                    best_avg_score=best.avg_score,
                    best_weights=best.weights,
                    seconds=time.perf_counter() - t0,
                )
                self.history.append(stats)
                self.write_history_csv()
                log(f"gen {gen:3d} | best {stats.best_fitness:9.1f} | avg {stats.avg_fitness:9.1f} "
                    f"| best lines {stats.best_avg_lines:6.1f} | {stats.seconds:5.1f}s")
                if on_generation is not None:
                    on_generation(stats)

                if gen < cfg.generations - 1:
                    self.population = self.next_generation()
                self.save_checkpoint(gen + 1)

            champion = self.pick_champion(pool, log)
        except TrainingStopped:
            log("Training stopped early")
            return None
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        self.save_weights(champion)
        return champion

    def pick_champion(self, pool, log) -> Individual:
        """Re-test the top few on unseen validation seeds and keep the best.
        This filters out individuals that just got lucky piece sequences."""
        cfg = self.config
        finalists = sorted(self.population, key=lambda i: i.fitness, reverse=True)[:cfg.finalists]
        seeds = [VALIDATION_SEED_START + i for i in range(cfg.validation_games)]
        jobs = [(f.weights, seeds, cfg.max_pieces, cfg.fitness) for f in finalists]
        results = list(pool.map(evaluate_weights, jobs))
        for f, (fit, lines, score, pieces) in zip(finalists, results):
            f.fitness, f.avg_lines, f.avg_score, f.avg_pieces = fit, lines, score, pieces
        champion = max(finalists, key=lambda i: i.fitness)
        log(f"Champion on {cfg.validation_games} validation games: fitness {champion.fitness:.1f}, "
            f"avg lines {champion.avg_lines:.1f}")
        return champion

    # -- output files ----------------------------------------------------------

    def write_history_csv(self):
        path = self.out_dir / "training_history.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["generation", "best_fitness", "avg_fitness", "worst_fitness",
                             "best_avg_lines", "best_avg_score", "seconds", *FEATURE_NAMES])
            for s in self.history:
                writer.writerow([s.generation, round(s.best_fitness, 2), round(s.avg_fitness, 2),
                                 round(s.worst_fitness, 2), round(s.best_avg_lines, 2),
                                 round(s.best_avg_score, 2), round(s.seconds, 2),
                                 *[round(w, 5) for w in s.best_weights]])

    def save_weights(self, champion: Individual):
        data = {
            "weights": {name: round(w, 6) for name, w in zip(FEATURE_NAMES, champion.weights)},
            "validation_fitness": round(champion.fitness, 2),
            "validation_avg_lines": round(champion.avg_lines, 2),
            "validation_avg_score": round(champion.avg_score, 2),
            "config": self.config.__dict__,
        }
        (self.out_dir / "best_weights.json").write_text(json.dumps(data, indent=2))
