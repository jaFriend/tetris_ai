"""Train AI screen.

Left side: the current best AI plays Tetris live, so you can watch it improve.
Right side: a live graph of best and average fitness per generation.

Training runs on a background thread (which uses worker processes) so the
window never freezes. After each generation the demo board switches to that
generation's best AI.
"""

import csv
import queue
import random
import threading
import time
from pathlib import Path

import pygame
import pygame_gui

from ai.agent import DEFAULT_WEIGHTS_PATH, TetrisAgent
from ai.board import BOARD_HEIGHT, BOARD_WIDTH, empty_board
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
    "Full": GAConfig(),  # 15 generations, population 40, 5 games of 1000 pieces
    "Quick": GAConfig(population_size=20, generations=10, games_per_eval=2, max_pieces=500),
}

UI_RUN_DIR = Path("ai/weights/ui_run")
SAVED_HISTORY = DEFAULT_WEIGHTS_PATH.parent / "training_history.csv"


class DemoGame:
    """A headless game the screen steps through a few pieces at a time."""

    def __init__(self, weights, label: str, seed: int | None = None):
        self.agent = TetrisAgent(weights)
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
        self.history: list[dict] = []
        self.status = "Press Start Training. Before training the AI has random weights."
        self.mode = "Full"
        self.speed_index = 1
        self.step_accumulator = 0.0
        self.train_started_at: float | None = None
        self.train_finished_in: float | None = None
        self.demo = DemoGame(random_weights(random.Random(7)), "Untrained AI (random weights)")

    # ------------------------------------------------------------------ setup

    def on_enter(self):
        h, pad = 50, 15
        y = self.app.height - h - pad
        self.back_button = self._button(pad, y, 120, h, "Back")

        x0, w, gap = 600, 120, 10
        self.start_button = self._button(x0, y, w, h, "Start Training")
        self.stop_button = self._button(x0 + (w + gap), y, w, h, "Stop")
        self.speed_button = self._button(x0 + 2 * (w + gap), y, w, h, self._speed_text())
        self.mode_button = self._button(x0 + 3 * (w + gap), y, w, h, f"Mode: {self.mode}")
        self.saved_button = self._button(x0 + 4 * (w + gap), y, w, h, "Saved Results")
        self.stop_button.disable()

    def _button(self, x, y, w, h, text):
        return pygame_gui.elements.UIButton(
            relative_rect=pygame.Rect(x, y, w, h), text=text, manager=self.ui_manager)

    def on_exit(self):
        self.stop_event.set()
        for b in (self.back_button, self.start_button, self.stop_button,
                  self.speed_button, self.mode_button, self.saved_button):
            b.kill()

    def _speed_text(self):
        return f"Speed: {SPEEDS[self.speed_index]}/s"

    # --------------------------------------------------------------- training

    def start_training(self):
        if self.thread is not None and self.thread.is_alive():
            return
        config = MODES[self.mode]
        self.history = []
        self.stop_event.clear()
        self.train_started_at = time.perf_counter()
        self.train_finished_in = None
        self.status = (f"Training generation 0 ({config.generations} generations, "
                       f"{config.population_size} AIs, {config.games_per_eval} games each)...")
        self.start_button.disable()
        self.mode_button.disable()
        self.saved_button.disable()
        self.stop_button.enable()
        self.thread = threading.Thread(target=self._train_worker, args=(config,), daemon=True)
        self.thread.start()

    def _train_worker(self, config: GAConfig):
        try:
            trainer = GeneticTrainer(config, UI_RUN_DIR)
            champion = trainer.train(
                log=lambda *_: None,
                on_generation=lambda stats: self.messages.put(("generation", stats)),
                should_stop=self.stop_event.is_set,
            )
            if champion is None:
                self.messages.put(("stopped", None))
            else:
                self.messages.put(("done", champion))
        except Exception as e:  # show it on screen instead of failing silently
            self.messages.put(("error", repr(e)))

    def _poll_training(self):
        config = MODES[self.mode]
        while True:
            try:
                kind, payload = self.messages.get_nowait()
            except queue.Empty:
                return
            if kind == "generation":
                s = payload
                self.history.append({"generation": s.generation, "best": s.best_fitness,
                                     "avg": s.avg_fitness, "seconds": s.seconds})
                self.demo = DemoGame(s.best_weights, f"Generation {s.generation} best AI")
                nxt = s.generation + 1
                if nxt < config.generations:
                    self.status = f"Training generation {nxt} (last is {config.generations - 1})..."
                else:
                    self.status = "Testing the top 5 on unseen games to pick the champion..."
            elif kind == "done":
                self.train_finished_in = time.perf_counter() - self.train_started_at
                self.demo = DemoGame(payload.weights, "Champion AI")
                self.status = (f"Done! Champion averaged {payload.avg_lines:.1f} lines on unseen games. "
                               f"Saved to {UI_RUN_DIR}/")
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
        if not SAVED_HISTORY.exists() or not DEFAULT_WEIGHTS_PATH.exists():
            self.status = "No saved results found. Run python train.py first."
            return
        with open(SAVED_HISTORY) as f:
            self.history = [{"generation": int(r["generation"]), "best": float(r["best_fitness"]),
                             "avg": float(r["avg_fitness"]), "seconds": float(r["seconds"])}
                            for r in csv.DictReader(f)]
        self.train_started_at = None
        self.train_finished_in = sum(h["seconds"] for h in self.history)
        self.demo = DemoGame(TetrisAgent.from_file().weights, "Trained champion (saved)")
        self.status = "Showing the saved training run from ai/weights/."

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
            self.stop_event.set()
            self.stop_button.disable()
            self.status = "Stopping..."
        elif event.ui_element == self.speed_button:
            self.speed_index = (self.speed_index + 1) % len(SPEEDS)
            self.speed_button.set_text(self._speed_text())
        elif event.ui_element == self.mode_button:
            self.mode = "Quick" if self.mode == "Full" else "Full"
            self.mode_button.set_text(f"Mode: {self.mode}")
        elif event.ui_element == self.saved_button:
            self.load_saved_results()

    def update(self, delta_time: float):
        self.ui_manager.update(delta_time)
        self._poll_training()

        # restart the demo a second after a game over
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
        self._text(screen, "Training progress", (r.left, 35), self.font_title)
        self._text(screen, "Average lines cleared per game (fitness)", (r.left, 68), self.font_small, MUTED_TEXT)

        # plot area inside the axes
        plot = pygame.Rect(r.left + 55, r.top + 20, r.width - 75, r.height - 60)
        pygame.draw.rect(screen, (16, 19, 28), r, border_radius=8)

        generations = MODES[self.mode].generations
        if self.history:
            generations = max(generations, self.history[-1]["generation"] + 1)
        top = max([h["best"] for h in self.history] + [10.0])
        y_step = _nice_step(top * 1.1 / 4)
        y_max = y_step * 4

        # gridlines and y labels
        for i in range(5):
            y = plot.bottom - plot.height * i / 4
            pygame.draw.line(screen, GRID_COLOR, (plot.left, y), (plot.right, y))
            self._text(screen, f"{y_step * i:,.0f}", (plot.left - 8, y), self.font_small, MUTED_TEXT, "midright")

        # x labels
        x_span = max(generations - 1, 1)
        step = 1 if generations <= 16 else max(1, generations // 10)
        for g in range(0, generations, step):
            x = plot.left + plot.width * g / x_span
            self._text(screen, str(g), (x, plot.bottom + 8), self.font_small, MUTED_TEXT, "midtop")
        self._text(screen, "Generation", (plot.centerx, plot.bottom + 26), self.font_small, MUTED_TEXT, "midtop")

        if not self.history:
            self._text(screen, "No generations yet", plot.center, self.font, MUTED_TEXT, "center")
            return

        def point(g, value):
            return (plot.left + plot.width * g / x_span, plot.bottom - plot.height * value / y_max)

        for key, color in (("avg", AVG_COLOR), ("best", BEST_COLOR)):
            pts = [point(h["generation"], h[key]) for h in self.history]
            if len(pts) > 1:
                pygame.draw.lines(screen, color, False, pts, 3)
            for p in pts:
                pygame.draw.circle(screen, color, p, 4)

        # legend
        lx, ly = plot.right - 190, plot.bottom - 60
        for i, (name, color) in enumerate((("Best AI", BEST_COLOR), ("Population average", AVG_COLOR))):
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
            cols = (("Generation", f"{last['generation']}"),
                    ("Best", f"{last['best']:.1f}"),
                    ("Average", f"{last['avg']:.1f}"),
                    ("First gen avg", f"{self.history[0]['avg']:.1f}"),
                    ("Time", f"{int(elapsed // 60)}:{int(elapsed % 60):02d}"))
            for i, (label, value) in enumerate(cols):
                cx = x + i * 128
                self._text(screen, label, (cx, y), self.font_small, MUTED_TEXT)
                self._text(screen, value, (cx, y + 18), self.font_title)
        self._text(screen, self.status, (x, y + 75), self.font_small, MUTED_TEXT)


def _nice_step(value: float) -> int:
    """Round a gridline step up to a clean whole number like 5, 10, 20, 50, 100."""
    magnitude = 10 ** (len(str(max(int(value), 1))) - 1)
    for m in (1, 2, 5, 10):
        if value <= m * magnitude:
            return m * magnitude
    return 10 * magnitude
