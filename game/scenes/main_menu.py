import pygame
import pygame_gui

class MainMenuScene:
    def __init__(self, app):
        self.app = app

        self.font = pygame.font.Font(None, 42)
        self.title_font = pygame.font.Font(None, 84)

        self.ui_manager = app.ui_manager

        self.title_text = self.title_font.render(
            "TETRIS",
            True,
            self.app.text_color,
        )

        self.title_rect = self.title_text.get_rect(
            center=(self.app.width // 2, 145)
        )


    def on_enter(self):
        button_width = 240
        button_height = 65
        button_spacing = 15

        start_y = self.app.height // 2 - 130
        center_x = self.app.width // 2

        button_rects = {
            "play": pygame.Rect(
                center_x - button_width // 2,
                start_y,
                button_width,
                button_height,
            ),
            "train": pygame.Rect(
                center_x - button_width // 2,
                start_y + button_height + button_spacing,
                button_width,
                button_height,
            ),
            "quit": pygame.Rect(
                center_x - button_width // 2,
                start_y + 2 * (button_height + button_spacing),
                button_width,
                button_height,
            ),
        }

        self.play_button = pygame_gui.elements.UIButton(
            relative_rect=button_rects["play"],
            text="Play Game",
            manager=self.ui_manager,
        )

        self.train_button = pygame_gui.elements.UIButton(
            relative_rect=button_rects["train"],
            text="Train AI",
            manager=self.ui_manager,
        )

        self.quit_button = pygame_gui.elements.UIButton(
            relative_rect=button_rects["quit"],
            text="Quit",
            manager=self.ui_manager,
        )

    def on_exit(self):
        self.play_button.kill()
        self.train_button.kill()
        self.quit_button.kill()

    def handle_event(self, event: pygame.event.Event):
        self.ui_manager.process_events(event)

        if event.type == pygame_gui.UI_BUTTON_PRESSED:
            if event.ui_element == self.play_button:
                from game.scenes.game import GameScene
                self.app.change_scene(GameScene(self.app))

            elif event.ui_element == self.train_button:
                from game.scenes.train_ai import TrainAIScene
                self.app.change_scene(TrainAIScene(self.app))

            elif event.ui_element == self.quit_button:
                self.app.running = False

    def update(self, delta_time: float):
        self.ui_manager.update(delta_time)

    def draw(self, screen: pygame.Surface):
        screen.fill(self.app.background_color)
        screen.blit(self.title_text, self.title_rect)

        self.ui_manager.draw_ui(screen)
