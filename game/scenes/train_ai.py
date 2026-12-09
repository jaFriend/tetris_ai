"""Train AI screen.

Left side: the current AI plays Tetris live, so you can watch it improve.
Right side: a live graph of training progress.

Three modes (Mode button):
  GA Full   genetic algorithm, 15 generations (same as train.py)
  GA Quick  genetic algorithm, 10 smaller generations for a short demo
  DQN       Deep Q Learning, 2000 training games (same as train_dqn.py)

Genetic algorithm training runs on a background thread that uses worker
processes. Deep Q Learning runs in its own process. Either way the window
never freezes.
"""

import csv
import multiprocessing as mp
import queue
import random
import threading
import time
from pathlib import Path

import pygame
import pygame_gui

from ai.agent import DEFAULT_WEIGHTS_PATH, TetrisAgent
from ai.board import BOARD_HEIGHT, BOARD_WIDTH, empty_board
from ai.dqn import DEFAULT_DQN_PATH, DQNAgent, DQNConfig, DQNTrainer, ValueNetwork, network_from_params
from ai.genetic import GAConfig, GeneticTrainer, random_weights
from ai.pieces import ROTATIONS
from ai.simulator import LINE_SCORES, PieceGenerator

PIECE_COLORS = {
    1: (64, 214, 230),   # I
    2: (240, 214, 64),   # O
    3: (240, 150, 50),   # L
    4: (70, 110, 235),   # J
    5: (80, 210, 110),   # S
    6: (230, 75, 85),    # Z
    7: (170, 90, 230),   # T
}
BEST_COLOR = (112, 183, 247)
AVG_COLOR = (240, 160, 70)
GRID_COLOR = (44, 52, 70)
MUTED_TEXT = (150, 162, 180)

SPEEDS = [2, 6, 15, 40, 150]  # pieces per second on the demo board

MODES = {
    "GA Full": GAConfig(),  # 15 generations, population 40, 5 games of 1000 pieces
    "GA Quick": GAConfig(population_size=20, generations=10, games_per_eval=2, max_pieces=500),
    "DQN": DQNConfig(),     # 2000 training games
}
MODE_ORDER = list(MODES)

UI_RUN_DIR = Path("ai/weights/ui_run")
SAVED_GA_HISTORY = DEFAULT_WEIGHTS_PATH.parent / "training_history.csv"
SAVED_DQN_HISTORY = DEFAULT_DQN_PATH.parent / "dqn_history.csv"


def is_dqn(mode: str) -> bool:
    return isinstance(MODES[mode], DQNConfig)


def _dqn_process(config: DQNConfig, out_dir: str, messages, stop_event):
    """Runs in its own process so heavy training never slows the window down."""
    try:
        trainer = DQNTrainer(config, out_dir)
        network = trainer.train(
            log=lambda *_: None,
            on_block=lambda stats, params: messages.put(("dqn_block", (stats, params))),
            should_stop=stop_event.is_set,
        )
        messages.put(("stopped", None) if network is None else ("dqn_done", network.copy_params()))
    except Exception as e:
        messages.put(("error", repr(e)))


class DemoGame:
    """A headless game the screen steps through a few pieces at a time."""

    def __init__(self, agent, label: str, seed: int | None = None):
        self.agent = agent
        self.label = label
        self.restart(seed)

    def restart(self, seed: int | None = None):
        self.gen = PieceGenerator(seed if seed is not None else random.randrange(1 << 30))
        self.board = empty_board()
        self.current, self.upcoming = self.gen.next(), self.gen.next()
        self.lines = self.pieces = self.score = 0
        self.game_over_at: float | None = None

    def step(self):
        if self.game_over_at is not None:
            return
        move = self.agent.best_move(self.board, self.current, self.upcoming)
        if move is None:
            self.game_over_at = time.perf_counter()
            return
        self.board = move.board_after
        self.lines += move.lines_cleared
        self.score += LINE_SCORES[move.lines_cleared]
        self.pieces += 1
        self.current, self.upcoming = self.upcoming, self.gen.next()


class TrainAIScene:
    def __init__(self, app):
        self.app = app
        self.ui_manager = app.ui_manager
        self.font_title = pygame.font.Font(None, 40)
        self.font = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 22)

        # layout
        self.cell = 28
        self.board_rect = pygame.Rect(60, 90, BOARD_WIDTH * self.cell, BOARD_HEIGHT * self.cell)
        self.next_rect = pygame.Rect(self.board_rect.right + 25, 90, 120, 90)
        self.graph_rect = pygame.Rect(600, 90, 640, 360)

        # state
        self.messages: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.process: mp.Process | None = None
        self.history: list[dict] = []  # each: x, best, avg, extra
        self.history_mode = "GA Full"  # which mode the plotted history came from
        self.status = "Press Start Training. Before training the AI has random weights."
        self.mode = "GA Full"
        self.speed_index = 1
        self.step_accumulator = 0.0
        self.train_started_at: float | None = None
        self.train_finished_in: float | None = None
        self.demo = DemoGame(TetrisAgent(random_weights(random.Random(7))), "Untrained AI (random weights)")

    # ------------------------------------------------------------------ setup

    def on_enter(self):
        h, pad = 50, 15
        y = self.app.height - h - pad
        self.back_button = self._button(pad, y, 120, h, "Back")

        x0, w, gap = 600, 120, 10
        self.start_button = self._button(x0, y, w, h, "Start Training")
        self.stop_button = self._button(x0 + (w + gap), y, w, h, "Stop")
        self.speed_button = self._button(x0 + 2 * (w + gap), y, w, h, self._speed_text())
        self.mode_button = self._button(x0 + 3 * (w + gap), y, w, h, self.mode)
        self.saved_button = self._button(x0 + 4 * (w + gap), y, w, h, "Saved Results")
        self.stop_button.disable()

    def _button(self, x, y, w, h, text):
        return pygame_gui.elements.UIButton(
            relative_rect=pygame.Rect(x, y, w, h), text=text, manager=self.ui_manager)

    def on_exit(self):
        self.stop_event.set()
        if self.process is not None and self.process.is_alive():
            self._mp_stop.set()
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
        for b in (self.back_button, self.start_button, self.stop_button,
                  self.speed_button, self.mode_button, self.saved_button):
            b.kill()

    def _speed_text(self):
        return f"Speed: {SPEEDS[self.speed_index]}/s"

    # --------------------------------------------------------------- training

    def _training_running(self) -> bool:
        return ((self.thread is not None and self.thread.is_alive())
                or (self.process is not None and self.process.is_alive()))

    def start_training(self):
        if self._training_running():
            return
        config = MODES[self.mode]
        self.history = []
        self.history_mode = self.mode
        self.train_started_at = time.perf_counter()
        self.train_finished_in = None
        self.start_button.disable()
        self.mode_button.disable()
        self.saved_button.disable()
        self.stop_button.enable()

        if is_dqn(self.mode):
            self.status = (f"Deep Q Learning: playing {config.episodes} training games. "
                           f"Early games are mostly random moves (exploration).")
            ctx = mp.get_context("spawn")
            self._mp_messages = ctx.Queue()
            self._mp_stop = ctx.Event()
            self.process = ctx.Process(target=_dqn_process, daemon=True,
                                       args=(config, str(UI_RUN_DIR), self._mp_messages, self._mp_stop))
            self.process.start()
        else:
            self.stop_event.clear()
            self.status = (f"Training generation 0 ({config.generations} generations, "
                           f"{config.population_size} AIs, {config.games_per_eval} games each)...")
            self.thread = threading.Thread(target=self._ga_worker, args=(config,), daemon=True)
            self.thread.start()

    def stop_training(self):
        self.stop_event.set()
        if self.process is not None and self.process.is_alive():
            self._mp_stop.set()
        self.stop_button.disable()
        self.status = "Stopping..."

    def _ga_worker(self, config: GAConfig):
        try:
            trainer = GeneticTrainer(config, UI_RUN_DIR)
            champion = trainer.train(
                log=lambda *_: None,
                on_generation=lambda stats: self.messages.put(("generation", stats)),
                should_stop=self.stop_event.is_set,
            )
            self.messages.put(("stopped", None) if champion is None else ("done", champion))
        except Exception as e:  # show it on screen instead of failing silently
            self.messages.put(("error", repr(e)))

    def _next_message(self):
        try:
            return self.messages.get_nowait()
        except queue.Empty:
            pass
        if self.process is not None:
            try:
                return self._mp_messages.get_nowait()
            except (queue.Empty, OSError, ValueError):
                pass
        return None

    def _poll_training(self):
        config = MODES[self.history_mode]
        while (msg := self._next_message()) is not None:
            kind, payload = msg
            if kind == "generation":
                s = payload
                self.history.append({"x": s.generation, "best": s.best_fitness,
                                     "avg": s.avg_fitness, "extra": None})
                self.demo = DemoGame(TetrisAgent(s.best_weights), f"Generation {s.generation} best AI")
                nxt = s.generation + 1
                if nxt < config.generations:
                    self.status = f"Training generation {nxt} (last is {config.generations - 1})..."
                else:
                    self.status = "Testing the top 5 on unseen games to pick the champion..."
            elif kind == "done":
                self.train_finished_in = time.perf_counter() - self.train_started_at
                self.demo = DemoGame(TetrisAgent(payload.weights), "Champion AI")
                self.status = (f"Done! Champion averaged {payload.avg_lines:.1f} lines on unseen games. "
                               f"Saved to {UI_RUN_DIR}/")
                self._training_ended()
            elif kind == "dqn_block":
                stats, params = payload
                self.history.append({"x": stats.episode + 1, "best": stats.best_lines,
                                     "avg": stats.avg_lines, "extra": stats.epsilon})
                self.demo = DemoGame(DQNAgent(network_from_params(params)),
                                     f"Network after {stats.episode + 1} games")
                explore = round(stats.epsilon * 100)
                self.status = (f"Deep Q Learning: {stats.episode + 1} of {config.episodes} games, "
                               f"{explore}% random exploration moves.")
            elif kind == "dqn_done":
                self.train_finished_in = time.perf_counter() - self.train_started_at
                self.demo = DemoGame(DQNAgent(network_from_params(payload)), "Trained network (best snapshot)")
                self.status = f"Done! Best network snapshot saved to {UI_RUN_DIR}/dqn_model.npz"
                self._training_ended()
            elif kind == "stopped":
                self.status = "Training stopped."
                self._training_ended()
            elif kind == "error":
                self.status = f"Training error: {payload}"
                self._training_ended()

    def _training_ended(self):
        self.start_button.enable()
        self.mode_button.enable()
        self.saved_button.enable()
        self.stop_button.disable()

    def load_saved_results(self):
        self.train_started_at = None
        if is_dqn(self.mode):
            if not SAVED_DQN_HISTORY.exists() or not DEFAULT_DQN_PATH.exists():
                self.status = "No saved Deep Q Learning results. Run python train_dqn.py first."
                return
            with open(SAVED_DQN_HISTORY) as f:
                rows = list(csv.DictReader(f))
            self.history = [{"x": int(r["episode"]), "best": float(r["best_lines"]),
                             "avg": float(r["avg_lines"]), "extra": float(r["epsilon"])} for r in rows]
            self.train_finished_in = float(rows[-1]["seconds"]) if rows else 0
            self.demo = DemoGame(DQNAgent(ValueNetwork.load(DEFAULT_DQN_PATH)), "Trained DQN network (saved)")
            self.status = "Showing the saved Deep Q Learning run from ai/weights/."
        else:
            if not SAVED_GA_HISTORY.exists() or not DEFAULT_WEIGHTS_PATH.exists():
                self.status = "No saved results found. Run python train.py first."
                return
            with open(SAVED_GA_HISTORY) as f:
                rows = list(csv.DictReader(f))
            self.history = [{"x": int(r["generation"]), "best": float(r["best_fitness"]),
                             "avg": float(r["avg_fitness"]), "extra": None} for r in rows]
            self.train_finished_in = sum(float(r["seconds"]) for r in rows)
            self.demo = DemoGame(TetrisAgent.from_file(), "Trained GA champion (saved)")
            self.status = "Showing the saved genetic algorithm run from ai/weights/."
        self.history_mode = self.mode

    # ---------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event):
        self.ui_manager.process_events(event)
        if event.type != pygame_gui.UI_BUTTON_PRESSED:
            return
        if event.ui_element == self.back_button:
            from game.scenes.main_menu import MainMenuScene
            self.app.change_scene(MainMenuScene(self.app))
        elif event.ui_element == self.start_button:
            self.start_training()
        elif event.ui_element == self.stop_button:
            self.stop_training()
        elif event.ui_element == self.speed_button:
            self.speed_index = (self.speed_index + 1) % len(SPEEDS)
            self.speed_button.set_text(self._speed_text())
        elif event.ui_element == self.mode_button:
            self.mode = MODE_ORDER[(MODE_ORDER.index(self.mode) + 1) % len(MODE_ORDER)]
            self.mode_button.set_text(self.mode)
            if not self._training_running():
                self.history = []
                self.history_mode = self.mode
                self.train_finished_in = None
                if is_dqn(self.mode):
                    self.demo = DemoGame(DQNAgent(ValueNetwork(seed=7)), "Untrained network")
                    self.status = "Deep Q Learning mode. Press Start Training."
                else:
                    self.demo = DemoGame(TetrisAgent(random_weights(random.Random(7))),
                                         "Untrained AI (random weights)")
                    self.status = "Genetic algorithm mode. Press Start Training."
        elif event.ui_element == self.saved_button:
            self.load_saved_results()

    def update(self, delta_time: float):
        self.ui_manager.update(delta_time)
        self._poll_training()

        # restart the demo shortly after a game over
        if self.demo.game_over_at is not None:
            if time.perf_counter() - self.demo.game_over_at > 1.5:
                self.demo.restart()
            return

        self.step_accumulator += delta_time * SPEEDS[self.speed_index]
        steps = min(int(self.step_accumulator), 50)
        self.step_accumulator -= int(self.step_accumulator)
        for _ in range(steps):
            self.demo.step()

    # --------------------------------------------------------------- drawing

    def draw(self, screen: pygame.Surface):
        screen.fill(self.app.background_color)
        self._draw_board(screen)
        self._draw_next(screen)
        self._draw_demo_stats(screen)
        self._draw_graph(screen)
        self._draw_training_stats(screen)
        self.ui_manager.draw_ui(screen)

    def _text(self, screen, text, pos, font=None, color=None, anchor="topleft"):
        surf = (font or self.font).render(text, True, color or self.app.text_color)
        rect = surf.get_rect(**{anchor: pos})
        screen.blit(surf, rect)
        return rect

    def _draw_board(self, screen):
        r = self.board_rect
        self._text(screen, self.demo.label, (r.left, 35), self.font_title)
        pygame.draw.rect(screen, (16, 19, 28), r)
        for row in range(BOARD_HEIGHT):
            for col in range(BOARD_WIDTH):
                cell = pygame.Rect(r.left + col * self.cell, r.top + row * self.cell, self.cell, self.cell)
                value = self.demo.board[row][col]
                if value:
                    pygame.draw.rect(screen, PIECE_COLORS[value], cell.inflate(-2, -2), border_radius=4)
                else:
                    pygame.draw.rect(screen, GRID_COLOR, cell, 1)
        pygame.draw.rect(screen, (90, 105, 130), r, 2)

        if self.demo.game_over_at is not None:
            overlay = pygame.Surface(r.size, pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 160))
            screen.blit(overlay, r.topleft)
            self._text(screen, "TOPPED OUT", r.center, self.font_title, (240, 90, 90), "center")

    def _draw_next(self, screen):
        r = self.next_rect
        self._text(screen, "Next", (r.left, r.top - 2), self.font_small, MUTED_TEXT, "bottomleft")
        pygame.draw.rect(screen, (16, 19, 28), r, border_radius=6)
        shape = ROTATIONS[self.demo.upcoming][0]
        size = 22
        w, h = len(shape[0]) * size, len(shape) * size
        ox, oy = r.centerx - w // 2, r.centery - h // 2
        for i, row in enumerate(shape):
            for j, v in enumerate(row):
                if v:
                    pygame.draw.rect(screen, PIECE_COLORS[v],
                                     (ox + j * size + 1, oy + i * size + 1, size - 2, size - 2), border_radius=3)

    def _draw_demo_stats(self, screen):
        x, y = self.next_rect.left, self.next_rect.bottom + 30
        for label, value in (("Lines", self.demo.lines), ("Pieces", self.demo.pieces),
                             ("Score", self.demo.score)):
            self._text(screen, label, (x, y), self.font_small, MUTED_TEXT)
            self._text(screen, f"{value:,}", (x, y + 18), self.font_title)
            y += 70

    def _draw_graph(self, screen):
        r = self.graph_rect
        dqn = is_dqn(self.history_mode)
        config = MODES[self.history_mode]
        title = "Deep Q Learning progress" if dqn else "Genetic algorithm progress"
        subtitle = ("Lines cleared per training game (per block of games)" if dqn
                    else "Average lines cleared per game (fitness)")
        self._text(screen, title, (r.left, 35), self.font_title)
        self._text(screen, subtitle, (r.left, 68), self.font_small, MUTED_TEXT)

        plot = pygame.Rect(r.left + 55, r.top + 20, r.width - 75, r.height - 60)
        pygame.draw.rect(screen, (16, 19, 28), r, border_radius=8)

        if dqn:
            x_min, x_max, x_label = 0, config.episodes, "Training games"
        else:
            x_min, x_max, x_label = 0, max(config.generations - 1, 1), "Generation"
        if self.history:
            x_max = max(x_max, self.history[-1]["x"])

        top = max([h["best"] for h in self.history] + [10.0])
        y_step = _nice_step(top * 1.1 / 4)
        y_max = y_step * 4

        for i in range(5):
            y = plot.bottom - plot.height * i / 4
            pygame.draw.line(screen, GRID_COLOR, (plot.left, y), (plot.right, y))
            self._text(screen, f"{y_step * i:,.0f}", (plot.left - 8, y), self.font_small, MUTED_TEXT, "midright")

        def x_pos(x):
            return plot.left + plot.width * (x - x_min) / (x_max - x_min)

        if dqn:
            x_tick = _nice_step(x_max / 5)
            ticks = range(0, x_max + 1, x_tick)
        else:
            ticks = range(0, x_max + 1, 1 if x_max <= 15 else max(1, x_max // 10))
        for t in ticks:
            self._text(screen, f"{t:,}", (x_pos(t), plot.bottom + 8), self.font_small, MUTED_TEXT, "midtop")
        self._text(screen, x_label, (plot.centerx, plot.bottom + 26), self.font_small, MUTED_TEXT, "midtop")

        if not self.history:
            self._text(screen, "No training yet", plot.center, self.font, MUTED_TEXT, "center")
            return

        def point(h, key):
            return (x_pos(h["x"]), plot.bottom - plot.height * h[key] / y_max)

        for key, color in (("avg", AVG_COLOR), ("best", BEST_COLOR)):
            pts = [point(h, key) for h in self.history]
            if len(pts) > 1:
                pygame.draw.lines(screen, color, False, pts, 3)
            if len(pts) <= 40:
                for p in pts:
                    pygame.draw.circle(screen, color, p, 4)

        names = (("Best game in block", "Average game") if dqn else ("Best AI", "Population average"))
        lx, ly = plot.right - 190, plot.bottom - 60
        for i, (name, color) in enumerate(zip(names, (BEST_COLOR, AVG_COLOR))):
            pygame.draw.line(screen, color, (lx, ly + i * 24 + 8), (lx + 24, ly + i * 24 + 8), 3)
            self._text(screen, name, (lx + 32, ly + i * 24), self.font_small)

    def _draw_training_stats(self, screen):
        x, y = self.graph_rect.left, self.graph_rect.bottom + 20
        if self.history:
            last = self.history[-1]
            if self.train_finished_in is not None:
                elapsed = self.train_finished_in
            elif self.train_started_at is not None:
                elapsed = time.perf_counter() - self.train_started_at
            else:
                elapsed = 0
            clock = f"{int(elapsed // 60)}:{int(elapsed % 60):02d}"
            if is_dqn(self.history_mode):
                cols = (("Games played", f"{last['x']:,}"),
                        ("Best game", f"{last['best']:.0f}"),
                        ("Average", f"{last['avg']:.1f}"),
                        ("Exploration", f"{round(last['extra'] * 100)}%"),
                        ("Time", clock))
            else:
                cols = (("Generation", f"{last['x']}"),
                        ("Best", f"{last['best']:.1f}"),
                        ("Average", f"{last['avg']:.1f}"),
                        ("First gen avg", f"{self.history[0]['avg']:.1f}"),
                        ("Time", clock))
            for i, (label, value) in enumerate(cols):
                cx = x + i * 128
                self._text(screen, label, (cx, y), self.font_small, MUTED_TEXT)
                self._text(screen, value, (cx, y + 18), self.font_title)
        self._text(screen, self.status, (x, y + 75), self.font_small, MUTED_TEXT)


def _nice_step(value: float) -> int:
    """Round a gridline step up to a clean whole number like 5, 10, 25, 50, 60, 100."""
    magnitude = 10 ** (len(str(max(int(value), 1))) - 1)
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if value <= m * magnitude:
            return int(m * magnitude) if m * magnitude >= 1 else 1
    return 10 * magnitude
