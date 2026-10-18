import pygame
import pygame_gui
from game.core.game import TetrisGame

class GameScene:
    def __init__(self, app):
        self.app = app
        self.font = pygame.font.Font(None, 48)

        self.ui_manager = app.ui_manager

        self.title = self.font.render(
            "Tetris Game",
            True,
            self.app.text_color,
        )

        self.title_rect = self.title.get_rect(
            center=(self.app.width // 2, self.app.height // 2)
        )


    def on_enter(self):
        self.tetris_game : TetrisGame = TetrisGame()

        button_width = 120
        button_height = 50
        padding = 15

        self.back_button = pygame_gui.elements.UIButton(
            relative_rect=pygame.Rect(
                padding,
                self.app.height - button_height - padding,
                button_width,
                button_height,
            ),
            text="Back",
            manager=self.ui_manager,
        )

    def on_exit(self):
        self.back_button.kill()

    def handle_event(self, event: pygame.event.Event):
        self.ui_manager.process_events(event)

        if event.type == pygame_gui.UI_BUTTON_PRESSED:
            if event.ui_element == self.back_button:
                from game.scenes.main_menu import MainMenuScene
                self.app.change_scene(MainMenuScene(self.app))

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                ...
                # Maybe use to pause game

    def update(self, delta_time: float):
        self.ui_manager.update(delta_time)

    def draw(self, screen: pygame.Surface):
        screen.fill(self.app.background_color)
        screen.blit(self.title, self.title_rect)
        self.ui_manager.draw_ui(screen)
