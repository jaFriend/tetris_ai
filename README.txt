TETRIS AI
CPSC 481 Artificial Intelligence, Fall 2026
Team: Joseph Friend and David Cruz

An AI that learns to play Tetris two ways, with a genetic algorithm and with
Deep Q Learning. The app has a Play Game screen and a Train AI screen that
shows the AI learning live next to a training graph.


SYSTEM REQUIREMENTS
-------------------
OS          Windows 10/11, macOS 12 or newer, or Linux
Python      3.10 or newer (tested with Python 3.13)
Libraries   pygame-ce 2.5.8, pygame_gui 0.6.14, numpy 1.26 or newer
            (all listed in requirements.txt)

No internet connection, accounts, or environment variables are needed.
Credentials: none.


INSTALLATION
------------
1. Unzip the project and open a terminal in the project folder
   (the folder that has main.py in it).

2. (Recommended) Make a virtual environment.

   Windows
       python -m venv venv
       venv\Scripts\activate

   macOS / Linux
       python3 -m venv venv
       source venv/bin/activate

3. Install the libraries.

       pip install -r requirements.txt

   If you already have the original "pygame" package installed, uninstall
   it first since it conflicts with pygame-ce:

       pip uninstall pygame


RUNNING THE APPLICATION
-----------------------
From the project folder run

    python main.py

(on macOS / Linux you may need "python3" instead of "python")

The main menu has three buttons.

PLAY GAME
    Play Tetris yourself or watch the trained AI play.
    Controls: [Joseph to fill in]

TRAIN AI
    Left side shows the AI playing live, right side shows the training graph.
    Start Training   starts training in the background
    Stop             stops training
    Speed            how many pieces per second the board plays
    Mode             GA Full (15 generations, about 10 min on 2 cores)
                     GA Quick (shorter demo run)
                     DQN (Deep Q Learning, 2000 games, about 3.5 min)
    Saved Results    shows our finished training run and the trained AI
    Runs started here save to ai/weights/ui_run/ and do not overwrite the
    trained models that come with the project.


OTHER COMMANDS (optional)
-------------------------
These all run from the project folder and do not open a window.

    python evaluate.py      benchmark every AI on the same 100 games
                            (about 2 to 5 minutes, prints a results table)
    python train.py         retrain the genetic algorithm (about 10 min)
    python train_dqn.py     retrain Deep Q Learning (about 3.5 min)
    python watch_ai.py      watch the AI play in the terminal
    python -m unittest discover tests      run the 21 unit tests

The trained models are already included in ai/weights/, so you do not need
to train anything before running the app.


PROJECT LAYOUT
--------------
main.py                  starts the app
game/                    Pygame screens (main menu, Play Game, Train AI)
ai/                      the AI (move search, genetic algorithm, Deep Q Learning)
ai/weights/              trained models, training history, benchmark results
ai/README.md             more detail on how the AI works and our results
tests/                   unit tests
requirements.txt         Python libraries
