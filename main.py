from game.application import Application
from game.scenes.main_menu import MainMenuScene

def main():
    app = Application()
    app.change_scene(MainMenuScene(app))
    app.run()

if __name__ == "__main__":
    main()

