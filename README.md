# Game Playing: Othello

Final project for 2110477 Artificial Intelligence (2026/1), Department of Computer Engineering, Chulalongkorn University, by Worralop Srichainont.

The project builds five Othello agents and compares them. Random picks any legal move. Greedy scores each move one step ahead with a weighted sum of five board features: discs, mobility, corners, X/C squares and edges. Minimax looks a few moves ahead and assumes the opponent always picks its best reply. Alpha-Beta returns the same move as Minimax while skipping branches that cannot change the result, and it gets faster when good moves are searched first. MCTS skips the scoring formula and plays many random games to the end to see which first move wins most often.

Two experiments test them. The first counts how many positions Minimax and Alpha-Beta search at the same depth, and how long they take. The second is a round robin where every bot plays every other bot. A pygame game then lets you play against the Alpha-Beta bot.

## Repository map

```
├── slide/
│   ├── slide.pdf              presentation slides
│   └── figures/               every image used in the slides
│       ├── rules/             board diagrams for the Othello rules
│       ├── algorithms/        how each algorithm picks a move
│       ├── formulas/          evaluation and UCB1 formulas
│       ├── experiments/       experiment charts
│       └── game/              screenshots of the game
├── src/
│   ├── algorithm.ipynb        walks through each algorithm on the same examples as the slides
│   ├── experiment.ipynb       runs the two experiments and draws the charts
│   ├── othello_core.py        board rules, evaluation function and the five agents
│   ├── results/               cached experiment results, so the notebook runs in seconds
│   ├── make_formulas.py       renders the formula images (needs LaTeX)
│   └── test_othello_core.py
└── game/                      the pygame demo, see game/README.md
```

The notebooks run on the project's own environment. Install [uv](https://docs.astral.sh/uv/), run `uv sync` in the repository root, then open a notebook and pick the `.venv` kernel.

## Presentation video

[![Presentation video](https://img.youtube.com/vi/x50E3g-_kqo/maxresdefault.jpg)](https://youtu.be/x50E3g-_kqo)

## Game

![Playing against the Alpha-Beta bot](slide/figures/game/3_thinking.png)

You can play Black or White against the Alpha-Beta bot, give it 0.5 to 3 seconds per move, and watch what it is thinking while it searches. On Windows, download `Othello.exe` from the [Releases](https://github.com/reisenx/2110477-AI-FINAL-PROJECT/releases/latest) page and run it. To run it from source, see [game/README.md](game/README.md).
