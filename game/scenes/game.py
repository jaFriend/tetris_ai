"""Game Screen

This screen contains the game that a user can play


Few binds are

A - Turning AI on or off (Can have ai play for you)
R - Restart Game
P/ETC - Pausing game
"""

import pygame
import pygame_gui

from ai.agent import TetrisAgent
from ai.board import BOARD_HEIGHT, BOARD_WIDTH, clear_lines
from ai.pieces import ROTATIONS, rotate_clockwise
from ai.simulator import LINE_SCORES, PieceGenerator
from game.core.game import TetrisGame
from game.scenes.train_ai import PIECE_COLORS

CELL_SIZE = 30
AI_FALL_RATE = 0.08
LOCK_DELAY = 0.5
MAX_LOCK_RESETS = 15
REPEAT_DELAY = 0.17
REPEAT_RATE = 0.05
MOVE_KEYS = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_DOWN: (0, 1)}

class GameScene:
    def __init__(self, app):
        self.app = app
        self.ui_manager = app.ui_manager
        self.message_font = pygame.font.Font(None, 48)
        self.small_font = pygame.font.Font(None, 28)
        self.board_rect = pygame.Rect(0, 60, BOARD_WIDTH * CELL_SIZE, BOARD_HEIGHT * CELL_SIZE)
        self.board_rect.centerx = app.width // 2
        self.ai_agent = TetrisAgent.from_file()
        self.is_ai_playing = False

    def on_enter(self):
        self.back_button = pygame_gui.elements.UIButton(
            relative_rect=pygame.Rect(15, self.app.height - 65, 120, 50),
            text="Back",
            manager=self.ui_manager,
        )
        self._restart_game()

    def on_exit(self):
        self.back_button.kill()

    def _restart_game(self):
        self.tetris_game = TetrisGame()
        self.piece_generator = PieceGenerator()
        self.next_piece = self.piece_generator.next()
        self.lines_cleared = self.score = 0
        self.held_piece = None
        self.repeat_timers = {}
        self.is_paused = self.is_game_over = False
        self._spawn_piece()

    def _spawn_piece(self):
        new_piece, self.next_piece = self.next_piece, self.piece_generator.next()
        self.can_hold = True
        self._setup_piece(new_piece)

    def _setup_piece(self, new_piece):
        self.current_piece = new_piece
        self.current_shape = ROTATIONS[new_piece][0]
        self.piece_x, self.piece_y = (BOARD_WIDTH - len(self.current_shape[0])) // 2, 0
        self.fall_timer = self.lock_timer = 0.0
        self.lock_reset_count = self.lowest_piece_y = 0
        if not self._can_place_piece(self.current_shape, self.piece_x, self.piece_y):
            self.is_game_over = True
        elif self.is_ai_playing:
            self._set_ai_move()

    def _hold_piece(self):
        if not self.can_hold:
            return
        if self.held_piece is None:
            self.held_piece = self.current_piece
            self._spawn_piece()
        else:
            swapped_piece, self.held_piece = self.held_piece, self.current_piece
            self.can_hold = False
            self._setup_piece(swapped_piece)

    def _set_ai_move(self):
        best_move = self.ai_agent.best_move(self.tetris_game.board, self.current_piece, self.next_piece)
        if best_move is not None:
            self.current_shape, self.piece_x, self.piece_y = best_move.shape, best_move.column, 0

    def _get_piece_cells(self, shape, x, y):
        for row, shape_row in enumerate(shape):
            for col, cell_value in enumerate(shape_row):
                if cell_value:
                    yield y + row, x + col, cell_value

    def _can_place_piece(self, shape, x, y):
        board = self.tetris_game.board
        return all(
            0 <= row < BOARD_HEIGHT and 0 <= col < BOARD_WIDTH and not board[row][col]
            for row, col, _ in self._get_piece_cells(shape, x, y)
        )

    def _move_piece(self, offset_x, offset_y):
        if not self._can_place_piece(self.current_shape, self.piece_x + offset_x, self.piece_y + offset_y):
            return False
        self.piece_x += offset_x
        self.piece_y += offset_y
        if self.piece_y > self.lowest_piece_y:
            self.lowest_piece_y = self.piece_y
            self.lock_timer = 0.0
            self.lock_reset_count = 0
        elif offset_x:
            self._reset_lock_timer()
        return True

    def _reset_lock_timer(self):
        if self.lock_timer > 0 and self.lock_reset_count < MAX_LOCK_RESETS:
            self.lock_timer = 0.0
            self.lock_reset_count += 1

    def _rotate_piece(self):
        rotated_shape = rotate_clockwise(self.current_shape)
        for offset in (0, -1, 1, -2, 2):
            if self._can_place_piece(rotated_shape, self.piece_x + offset, self.piece_y):
                self.current_shape, self.piece_x = rotated_shape, self.piece_x + offset
                self._reset_lock_timer()
                return

    def _get_ghost_y(self):
        y = self.piece_y
        while self._can_place_piece(self.current_shape, self.piece_x, y + 1):
            y += 1
        return y

    def _lock_piece(self):
        board = self.tetris_game.board
        for row, col, cell_value in self._get_piece_cells(self.current_shape, self.piece_x, self.piece_y):
            board[row][col] = cell_value
        self.tetris_game.board, cleared_count = clear_lines(board)
        self.lines_cleared += cleared_count
        self.score += LINE_SCORES[cleared_count]
        self._spawn_piece()

    def _hard_drop_piece(self):
        while self._move_piece(0, 1):
            pass
        self._lock_piece()

    def _repeat_held_keys(self, delta):
        side_keys = [key for key in self.repeat_timers if key != pygame.K_DOWN]
        for key in list(self.repeat_timers):
            if key != pygame.K_DOWN and key != side_keys[-1]:
                continue
            self.repeat_timers[key] -= delta
            while self.repeat_timers[key] <= 0:
                self.repeat_timers[key] += REPEAT_RATE
                self._move_piece(*MOVE_KEYS[key])

    def _get_fall_time(self):
        if self.is_ai_playing:
            return AI_FALL_RATE
        return max(0.08, 0.6 - 0.05 * (self.lines_cleared // 10)) # Used 10 as original tetris games speed up after 10 lines cleared

    def handle_event(self, event: pygame.event.Event):
        self.ui_manager.process_events(event)

        if event.type == pygame_gui.UI_BUTTON_PRESSED and event.ui_element == self.back_button:
            from game.scenes.main_menu import MainMenuScene
            self.app.change_scene(MainMenuScene(self.app))

        if event.type == pygame.KEYUP:
            self.repeat_timers.pop(event.key, None)

        if event.type != pygame.KEYDOWN:
            return
        if event.key in MOVE_KEYS:
            self.repeat_timers.pop(event.key, None)
            self.repeat_timers[event.key] = REPEAT_DELAY
        if event.key == pygame.K_r:
            self._restart_game()
        elif event.key in (pygame.K_ESCAPE, pygame.K_p):
            self.is_paused = not self.is_paused
        elif self.is_paused or self.is_game_over:
            return
        elif event.key == pygame.K_a:
            self.is_ai_playing = not self.is_ai_playing
            if self.is_ai_playing:
                self._set_ai_move()
        elif self.is_ai_playing:
            return
        elif event.key == pygame.K_LEFT:
            self._move_piece(-1, 0)
        elif event.key == pygame.K_RIGHT:
            self._move_piece(1, 0)
        elif event.key == pygame.K_DOWN:
            self._move_piece(0, 1)
        elif event.key == pygame.K_UP:
            self._rotate_piece()
        elif event.key == pygame.K_SPACE:
            self._hard_drop_piece()
        elif event.key in (pygame.K_LSHIFT, pygame.K_RSHIFT):
            self._hold_piece()

    def update(self, delta: float):
        self.ui_manager.update(delta)
        if self.is_paused or self.is_game_over:
            return
        if not self.is_ai_playing:
            self._repeat_held_keys(delta)
        if self._can_place_piece(self.current_shape, self.piece_x, self.piece_y + 1):
            self.fall_timer += delta
            if self.fall_timer >= self._get_fall_time():
                self.fall_timer = 0.0
                self._move_piece(0, 1)
        else:
            self.lock_timer += delta
            if self.lock_timer >= (AI_FALL_RATE if self.is_ai_playing else LOCK_DELAY):
                self._lock_piece()

    def _draw_cell(self, screen, x, y, cell_value, is_ghost=False):
        cell_rect = pygame.Rect(x, y, CELL_SIZE, CELL_SIZE).inflate(-2, -2)
        color = PIECE_COLORS[cell_value]
        fill = [color_part // 3 for color_part in color] if is_ghost else color
        pygame.draw.rect(screen, fill, cell_rect, border_radius=4)
        if is_ghost:
            pygame.draw.rect(screen, color, cell_rect, 2, border_radius=4)

    def _draw_text(self, screen, text, font, **position):
        text_surface = font.render(text, True, self.app.text_color)
        screen.blit(text_surface, text_surface.get_rect(**position))

    def draw(self, screen: pygame.Surface):
        screen.fill(self.app.background_color)
        board_rect = self.board_rect
        pygame.draw.rect(screen, (16, 19, 28), board_rect)

        for row, board_row in enumerate(self.tetris_game.board):
            for col, cell_value in enumerate(board_row):
                if cell_value:
                    self._draw_cell(screen, board_rect.left + col * CELL_SIZE, board_rect.top + row * CELL_SIZE, cell_value)
        if not self.is_game_over:
            for row, col, cell_value in self._get_piece_cells(self.current_shape, self.piece_x, self._get_ghost_y()):
                self._draw_cell(screen, board_rect.left + col * CELL_SIZE, board_rect.top + row * CELL_SIZE, cell_value, is_ghost=True)
            for row, col, cell_value in self._get_piece_cells(self.current_shape, self.piece_x, self.piece_y):
                self._draw_cell(screen, board_rect.left + col * CELL_SIZE, board_rect.top + row * CELL_SIZE, cell_value)
        pygame.draw.rect(screen, (90, 105, 130), board_rect.inflate(4, 4), 2)

        hold_x_pos = board_rect.left - 160
        self._draw_text(screen, "Hold", self.small_font, topleft=(hold_x_pos, 60))
        if self.held_piece is not None:
            for row, col, cell_value in self._get_piece_cells(ROTATIONS[self.held_piece][0], 0, 0):
                self._draw_cell(screen, hold_x_pos + col * CELL_SIZE, 90 + row * CELL_SIZE, cell_value)

        next_x_pos = board_rect.right + 40
        self._draw_text(screen, "Next", self.small_font, topleft=(next_x_pos, 60))
        for row, col, cell_value in self._get_piece_cells(ROTATIONS[self.next_piece][0], 0, 0):
            self._draw_cell(screen, next_x_pos + col * CELL_SIZE, 90 + row * CELL_SIZE, cell_value)
        self._draw_text(screen, f"Score: {self.score}", self.small_font, topleft=(next_x_pos, 180))
        self._draw_text(screen, f"Lines: {self.lines_cleared}", self.small_font, topleft=(next_x_pos, 215))
        self._draw_text(screen, "AI active" if self.is_ai_playing else "AI not active", self.small_font, topleft=(next_x_pos, 250))

        keybinds = ("Space: hard drop", "Shift: hold", "A: AI on / off", "P or Esc: pause", "R: restart")
        for i, keybind_text in enumerate(keybinds):
            self._draw_text(screen, keybind_text, self.small_font, topleft=(60, 90 + i * 35))

        if self.is_game_over:
            self._draw_text(screen, "GAME OVER - R to reset", self.message_font, center=board_rect.center)
        elif self.is_paused:
            self._draw_text(screen, "PAUSED", self.message_font, center=board_rect.center)

        self.ui_manager.draw_ui(screen)
