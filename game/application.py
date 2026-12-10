import pygame
import pygame_gui

class Application:
    def __init__(self, width: int = 1280, height: int = 720):
        pygame.init()

        self.width = width
        self.height = height

        self.ui_manager = pygame_gui.UIManager(
            (width, height),
            theme_path="assets/theme.json",
        )

        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Tetris")

        self.clock = pygame.time.Clock()
        self.running = True
        self.current_scene = None

        self.background_color: tuple[int, int, int] = (24, 28, 40)
        self.button_color: tuple[int, int, int] = (52, 73, 94)
        self.button_hover_color: tuple[int, int, int] = (70, 130, 180)
        self.text_color: tuple[int, int, int] = (245, 247, 250)

    def change_scene(self, scene):
        if self.current_scene is not None:
            self.current_scene.on_exit()

        self.current_scene = scene
        self.current_scene.on_enter()

    def run(self):
        while self.running:
            delta_time = self.clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    break

                if self.current_scene is not None:
                    self.current_scene.handle_event(event)

            if not self.running:
                break

            if self.current_scene is not None:
                self.current_scene.update(delta_time)
                self.current_scene.draw(self.screen)

            pygame.display.flip()

        # Let the current scene clean up (for example, stop AI training) before closing.
        if self.current_scene is not None:
            self.current_scene.on_exit()
        pygame.quit()
