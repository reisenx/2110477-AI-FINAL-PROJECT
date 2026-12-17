# Othello vs Alpha-Beta

A pygame Othello game where you play against an Alpha-Beta bot. It does not import anything from `src/`: the rules and the bot live in `engine.py` and the window in `main.py`.

On Windows you can skip the setup and download `Othello.exe` from the [Releases](https://github.com/reisenx/2110477-AI-FINAL-PROJECT/releases/latest) page.

## Run from source

From the repository root:

```
uv sync
uv run game/main.py
```

## Controls

Click a dotted square to place a disc. If you have no legal move, the game passes for you.

The side panel lets you pick your colour, set how long the bot thinks per move (0.5, 1, 2 or 3 seconds), start a new game or undo. Keyboard shortcuts: `N` starts a new game, `U` undoes your last move together with the bot's reply (and cancels a search in progress), and `Esc` quits.

## How the bot plays

The bot runs minimax with alpha-beta pruning under iterative deepening. It searches depth 1, then 2, then 3 and so on until the think time runs out, and plays the best move from the last depth it finished. Depth 1 always finishes.

Moves are tried in order of a fixed square value (corner 100, edge 5, C-square -20, X-square -40), and at the root the best move from the previous depth goes first.

A position is scored as a weighted sum of disc ratio (weight 1), mobility ratio (6), corners (30), X/C squares next to an empty corner (10) and edge discs (4). A finished game scores ±1e6 plus the disc difference, and once the search can see the end of the game it stops early.

## Tests, screenshots and the exe

```
uv run pytest game                                         # engine tests
uv run game/main.py --selftest                             # plays a short game and saves screenshots to slide/figures/game/
powershell -ExecutionPolicy Bypass -File game/build_exe.ps1   # builds game/dist/Othello.exe
```
