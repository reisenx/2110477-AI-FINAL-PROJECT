"""
othello_core.py - Othello engine, search agents, plotting and a
clickable widget.  Pure Python + numpy + matplotlib (+ ipywidgets for the widget).

Quick tour
    Board            game rules (any even size >= 4)
    features/evaluate  weighted-sum heuristic
    Random / Greedy / Minimax / AlphaBeta / MCTS agents
    play_game, round_robin
    draw_board, play_widget
"""

import math
import random
import time

import numpy as np

EMPTY, BLACK, WHITE = 0, 1, -1  # BLACK moves first
INF = float("inf")
WIN = 1e6  # magnitude of a terminal evaluation
_NAME = {BLACK: "Black", WHITE: "White", EMPTY: "Draw"}


# ---------------------------------------------------------------------------
# Per-size lookup tables (built once, reused by every Board of that size)
# ---------------------------------------------------------------------------
_DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_TABLES = {}


def _tables(n):
    """rays[i]: list of index-tuples going away from cell i (length >= 2 only);
    corners, xc groups, edge cells and a static square value for move ordering."""
    if n in _TABLES:
        return _TABLES[n]
    rays = []
    for r in range(n):
        for c in range(n):
            cell_rays = []
            for dr, dc in _DIRS:
                ray, rr, cc = [], r + dr, c + dc
                while 0 <= rr < n and 0 <= cc < n:
                    ray.append(rr * n + cc)
                    rr, cc = rr + dr, cc + dc
                if len(ray) >= 2:  # need >=1 flipped + 1 anchor
                    cell_rays.append(tuple(ray))
            rays.append(cell_rays)
    corners = [0, n - 1, n * (n - 1), n * n - 1]
    xc = []  # (corner, [3 adjacent cells])
    for cr, cc in [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]:
        dr, dc = (1 if cr == 0 else -1), (1 if cc == 0 else -1)
        xc.append(
            (
                cr * n + cc,
                [(cr + dr) * n + cc, cr * n + cc + dc, (cr + dr) * n + cc + dc],
            )
        )
    edges = [
        r * n + c
        for r in range(n)
        for c in range(n)
        if (r in (0, n - 1) or c in (0, n - 1)) and r * n + c not in corners
    ]
    value = []  # static value for move ordering
    for r in range(n):
        for c in range(n):
            dr, dc = min(r, n - 1 - r), min(c, n - 1 - c)
            if dr == 0 and dc == 0:
                v = 100  # corner
            elif dr == 1 and dc == 1:
                v = -40  # X-square
            elif (dr, dc) in ((0, 1), (1, 0)):
                v = -20  # C-square
            elif dr == 0 or dc == 0:
                v = 5  # edge
            else:
                v = 0
            value.append(v)
    _TABLES[n] = (rays, corners, xc, edges, value)
    return _TABLES[n]


# ---------------------------------------------------------------------------
# Board
# ---------------------------------------------------------------------------
class Board:
    """Othello position. Cells are stored flat (index = r*size + c); `grid[r][c]`
    gives the 2-D view. Boards are treated as immutable: apply() returns a new one."""

    def __init__(self, size, cells, to_move=BLACK):
        self.size, self.cells, self.to_move = size, cells, to_move
        self._moves = {}  # player -> {(r, c): [flipped indices]}
        self._terminal = None

    @staticmethod
    def initial(size=8):
        assert size >= 4 and size % 2 == 0, "size must be even and >= 4"
        cells, c = [EMPTY] * (size * size), size // 2
        cells[(c - 1) * size + c - 1] = cells[c * size + c] = WHITE
        cells[(c - 1) * size + c] = cells[c * size + c - 1] = BLACK
        return Board(size, cells, BLACK)

    @property
    def grid(self):
        n = self.size
        return [self.cells[r * n : (r + 1) * n] for r in range(n)]

    def copy(self):
        b = Board(self.size, self.cells[:], self.to_move)
        b._moves = dict(self._moves)  # cached move tables stay valid (same cells)
        b._terminal = self._terminal
        return b

    def _move_table(self, player):
        """{move: flips} for `player` (cached)."""
        if player in self._moves:
            return self._moves[player]
        n, cells, opp = self.size, self.cells, -player
        rays = _tables(n)[0]
        table = {}
        for i in range(n * n):
            if cells[i] != EMPTY:
                continue
            flips = []
            for ray in rays[i]:
                run = []
                for j in ray:
                    v = cells[j]
                    if v == opp:
                        run.append(j)
                    else:
                        if v == player:
                            flips += run
                        break
            if flips:
                table[(i // n, i % n)] = flips
        self._moves[player] = table
        return table

    def legal_moves(self, player=None):
        return list(self._move_table(self.to_move if player is None else player))

    def apply(self, move):
        """Return a NEW board after `move` ((row, col) or None for a pass)."""
        player = self.to_move
        if move is None:
            return Board(self.size, self.cells, -player)  # cells never mutated
        flips = self._move_table(player).get(tuple(move))
        if flips is None:
            raise ValueError(f"illegal move {move} for {_NAME[player]}\n{self}")
        cells = self.cells[:]
        cells[move[0] * self.size + move[1]] = player
        for j in flips:
            cells[j] = player
        return Board(self.size, cells, -player)

    def is_terminal(self):
        if self._terminal is None:
            self._terminal = not self._move_table(BLACK) and not self._move_table(WHITE)
        return self._terminal

    def score(self):
        return self.cells.count(BLACK), self.cells.count(WHITE)

    def winner(self):
        b, w = self.score()
        return BLACK if b > w else WHITE if w > b else EMPTY

    def __str__(self):
        sym = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        n = self.size
        rows = ["  " + " ".join(chr(97 + c) for c in range(n))]
        for r in range(n):
            rows.append(
                f"{r + 1:<2}"
                + " ".join(sym[v] for v in self.cells[r * n : (r + 1) * n])
            )
        b, w = self.score()
        return (
            "\n".join(rows)
            + f"\n(X=Black {b}, O=White {w}, {_NAME[self.to_move]} to move)"
        )

    __repr__ = __str__


def _move_name(move):
    return "pass" if move is None else f"{chr(97 + move[1])}{move[0] + 1}"


# ---------------------------------------------------------------------------
# Heuristic evaluation
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS = {
    "pieces": 1.0,
    "mobility": 6.0,
    "corners": 30.0,
    "xc_squares": 10.0,
    "edges": 4.0,
}


def _ratio(a, b):
    return (a - b) / (a + b) if a + b else 0.0


def features(board, player):
    """Feature dict from `player`'s perspective, each roughly in [-1, 1]."""
    n, cells = board.size, board.cells
    _, corners, xc, edges, _ = _tables(n)
    opp = -player
    mine, theirs = cells.count(player), cells.count(opp)
    corner_diff = sum(cells[i] for i in corners) * player
    # X/C squares next to an EMPTY corner: owning them is bad (negative for owner)
    bad = 0
    for corner, adj in xc:
        if cells[corner] == EMPTY:
            bad += sum(cells[i] for i in adj)
    xc_val = -bad * player / 12.0
    edge_diff = sum(cells[i] for i in edges) * player / max(1, len(edges))
    return {
        "pieces": _ratio(mine, theirs),
        "mobility": _ratio(len(board._move_table(player)), len(board._move_table(opp))),
        "corners": corner_diff / 4.0,
        "xc_squares": xc_val,
        "edges": edge_diff,
    }


def evaluate(board, player, weights=DEFAULT_WEIGHTS):
    """Static value of `board` for `player` (higher is better).
    Terminal positions: +/-1e6 (plus the disc difference), 0 for a draw."""
    if board.is_terminal():
        b, w = board.score()
        diff = (b - w) * player
        return 0.0 if diff == 0 else math.copysign(WIN, diff) + diff
    f = features(board, player)
    return sum(weights[k] * f[k] for k in weights)


# ---------------------------------------------------------------------------
# Search helpers
# ---------------------------------------------------------------------------
def successors(board, order=False):
    """[(move, child_board)]. If the side to move must pass, a single pass child.
    order=True sorts by a static square value (corners first, X/C squares last)."""
    moves = board.legal_moves()
    if not moves:
        return [(None, board.apply(None))]
    if order:
        value, n = _tables(board.size)[4], board.size
        moves.sort(key=lambda m: -value[m[0] * n + m[1]])
    return [(m, board.apply(m)) for m in moves]


class Agent:
    """Base class: subclasses implement choose(board)."""

    name = "Agent"

    def __init__(self):
        self.nodes = 0

    def choose(self, board):
        raise NotImplementedError

    def __repr__(self):
        return self.name


class RandomAgent(Agent):
    def __init__(self, seed=None):
        super().__init__()
        self.rng, self.name = random.Random(seed), "Random"

    def choose(self, board):
        moves = board.legal_moves()
        self.nodes = len(moves)
        return self.rng.choice(moves) if moves else None


class GreedyAgent(Agent):
    """1-ply: pick the move whose resulting position evaluates best."""

    def __init__(self, weights=DEFAULT_WEIGHTS):
        super().__init__()
        self.weights, self.name = weights, "Greedy"

    def choose(self, board):
        me, best, best_v = board.to_move, None, -INF
        moves = board.legal_moves()
        self.nodes = len(moves)
        for m in moves:
            v = evaluate(board.apply(m), me, self.weights)
            if v > best_v:
                best, best_v = m, v
        return best


class MinimaxAgent(Agent):
    """Plain depth-limited minimax with the heuristic evaluation at the cutoff."""

    def __init__(self, depth=3, weights=DEFAULT_WEIGHTS):
        super().__init__()
        self.depth, self.weights, self.name = depth, weights, f"Minimax(d{depth})"

    def choose(self, board):
        self.me, self.nodes = board.to_move, 1
        best, best_v = None, -INF
        for move, child in successors(board):
            v = self._value(child, self.depth - 1)
            if v > best_v:
                best, best_v = move, v
        self.value = best_v
        return best

    def _value(self, board, depth):
        self.nodes += 1
        if depth == 0 or board.is_terminal():
            return evaluate(board, self.me, self.weights)
        values = (self._value(c, depth - 1) for _, c in successors(board))
        return max(values) if board.to_move == self.me else min(values)


class _Timeout(Exception):
    pass


class AlphaBetaAgent(Agent):
    """Minimax with alpha-beta pruning and optional move ordering.
    time_limit (seconds) switches on iterative deepening: depths 1, 2, 3, ...
    until time is up; the move of the last COMPLETED depth is played
    (`depth` is then ignored; `self.depth_reached` reports how deep it got)."""

    def __init__(
        self, depth=3, time_limit=None, weights=DEFAULT_WEIGHTS, move_ordering=True
    ):
        super().__init__()
        self.depth, self.time_limit = depth, time_limit
        self.weights, self.order = weights, move_ordering
        self.name = (
            f"AlphaBeta({time_limit}s)" if time_limit else f"AlphaBeta(d{depth})"
        )
        self.depth_reached = 0

    def choose(self, board):
        self.me, self.nodes, self._deadline = board.to_move, 1, None
        if not board.legal_moves():
            return None
        if not self.time_limit:
            self.depth_reached = self.depth
            return self._root(board, self.depth, None)[0]
        start = time.perf_counter()
        empties = board.cells.count(EMPTY)
        best = None
        for d in range(1, empties + 1):
            self._deadline = None if d == 1 else start + self.time_limit
            try:
                move, value = self._root(board, d, best)
            except _Timeout:
                break
            best, self.depth_reached = move, d
            if abs(value) >= WIN or time.perf_counter() - start > self.time_limit:
                break  # solved or out of time
        return best

    def _root(self, board, depth, first):
        """Search all root moves; `first` (previous best) is tried first."""
        kids = successors(board, self.order)
        if first is not None:
            kids.sort(key=lambda mc: mc[0] != first)  # stable: best-so-far first
        best, alpha = None, -INF
        for move, child in kids:
            v = self._ab(child, depth - 1, alpha, INF)
            if v > alpha:
                best, alpha = move, v
        return best, alpha

    def _ab(self, board, depth, alpha, beta):
        self.nodes += 1
        if (
            self._deadline
            and self.nodes % 256 == 0
            and time.perf_counter() > self._deadline
        ):
            raise _Timeout
        if depth == 0 or board.is_terminal():
            return evaluate(board, self.me, self.weights)
        if board.to_move == self.me:  # MAX node
            for _, child in successors(board, self.order):
                alpha = max(alpha, self._ab(child, depth - 1, alpha, beta))
                if alpha >= beta:
                    break  # beta cut-off
            return alpha
        for _, child in successors(board, self.order):  # MIN node
            beta = min(beta, self._ab(child, depth - 1, alpha, beta))
            if alpha >= beta:
                break  # alpha cut-off
        return beta


# ---------------------------------------------------------------------------
# Monte-Carlo Tree Search (UCT)
# ---------------------------------------------------------------------------
class _Node:
    __slots__ = ("board", "children", "move", "mover", "n", "parent", "untried", "w")

    def __init__(self, board, parent=None, move=None):
        self.board, self.parent, self.move = board, parent, move
        self.mover = -board.to_move if parent else None  # who played into this node
        self.children, self.n, self.w = [], 0, 0.0  # w: wins for `mover`
        moves = board.legal_moves()
        self.untried = moves if moves or board.is_terminal() else [None]


def _playout(board, rng):
    """Random game to the end; returns the winner (BLACK/WHITE/EMPTY)."""
    while True:
        moves = board.legal_moves()
        if moves:
            board = board.apply(rng.choice(moves))
        elif board.legal_moves(-board.to_move):
            board = board.apply(None)
        else:
            return board.winner()


class MCTSAgent(Agent):
    """UCT with random playouts. Runs for `time_limit` seconds, or exactly
    `iterations` iterations if given. nodes == iterations == playouts."""

    def __init__(self, time_limit=1.0, iterations=None, c=1.414, seed=None):
        super().__init__()
        self.time_limit, self.max_iterations, self.c = time_limit, iterations, c
        self.rng, self.iterations = random.Random(seed), 0  # iterations: last call
        self.name = f"MCTS({iterations}it)" if iterations else f"MCTS({time_limit}s)"

    def choose(self, board):
        moves = board.legal_moves()
        self.nodes = 0
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0]
        root = _Node(board)
        end = time.perf_counter() + (self.time_limit or 0)
        while (
            (self.nodes < self.max_iterations)
            if self.max_iterations
            else time.perf_counter() < end
        ):
            node = self._select(root)
            if node.untried:  # expand one child
                move = node.untried.pop(self.rng.randrange(len(node.untried)))
                child = _Node(node.board.apply(move), node, move)
                node.children.append(child)
                node = child
            winner = _playout(node.board, self.rng)
            while node:  # back-propagate
                node.n += 1
                node.w += (
                    1.0 if winner == node.mover else 0.5 if winner == EMPTY else 0.0
                )
                node = node.parent
            self.nodes += 1
        self.iterations = self.nodes
        return max(root.children, key=lambda ch: ch.n).move

    def _select(self, node):
        """Descend by UCT while the node is fully expanded and not terminal."""
        while not node.untried and node.children:
            log_n = math.log(node.n)
            node = max(
                node.children,
                key=lambda ch: ch.w / ch.n + self.c * math.sqrt(log_n / ch.n),
            )
        return node


# ---------------------------------------------------------------------------
# Playing games
# ---------------------------------------------------------------------------
def play_game(black, white, size=8, verbose=False, opening_plies=0, seed=None):
    """Play one game. `opening_plies` random moves are played first (seeded) to
    vary otherwise deterministic agents. Returns a dict with keys winner, score,
    n_moves, passes, history (list of boards), moves, stats{BLACK/WHITE:{nodes,time,moves}}.
    """
    board, moves = Board.initial(size), []
    history = [board]
    players = {BLACK: black, WHITE: white}
    stats = {
        BLACK: {"nodes": 0, "time": 0.0, "moves": 0},
        WHITE: {"nodes": 0, "time": 0.0, "moves": 0},
    }
    rng, passes, plies = random.Random(seed), 0, 0
    while not board.is_terminal():
        legal = board.legal_moves()
        if not legal:
            move, passes = None, passes + 1
        elif plies < opening_plies:
            move = rng.choice(legal)
        else:
            agent, side = players[board.to_move], board.to_move
            t0 = time.perf_counter()
            move = agent.choose(board)
            stats[side]["time"] += time.perf_counter() - t0
            stats[side]["nodes"] += agent.nodes
            stats[side]["moves"] += 1
            if move not in legal:
                raise ValueError(f"{agent.name} chose illegal move {move}")
        if legal:
            plies += 1
        if verbose:
            print(f"{_NAME[board.to_move]}: {_move_name(move)}")
        board = board.apply(move)
        moves.append(move)
        history.append(board)
    if verbose:
        print(board)
    return {
        "winner": board.winner(),
        "score": board.score(),
        "n_moves": len(moves) - passes,
        "passes": passes,
        "history": history,
        "moves": moves,
        "stats": stats,
    }


def round_robin(
    agents, games_per_pair=4, size=8, progress=True, opening_plies=4, seed=0
):
    """Every pair plays `games_per_pair` games, alternating colours (both colours
    get the same random opening). Returns
      {'agents': names, 'wins': W, 'draws': D, 'games': G,    # numpy (k x k)
       'avg_time': per-agent seconds per move, 'avg_nodes': per-agent nodes per move}
    W[i, j] = games agent i beat agent j; win rate = W / G."""
    names = []
    for a in agents:  # make names unique
        nm, k = a.name, 1
        while nm in names:
            k += 1
            nm = f"{a.name}#{k}"
        names.append(nm)
    k = len(agents)
    wins, draws, games = (np.zeros((k, k), dtype=int) for _ in range(3))
    tot_time, tot_nodes, tot_moves = np.zeros(k), np.zeros(k), np.zeros(k)
    for i in range(k):
        for j in range(i + 1, k):
            for g in range(games_per_pair):
                bi, wi = (i, j) if g % 2 == 0 else (j, i)
                res = play_game(
                    agents[bi],
                    agents[wi],
                    size,
                    opening_plies=opening_plies,
                    seed=seed + g // 2,
                )
                games[i, j] += 1
                games[j, i] += 1
                w = res["winner"]
                if w == EMPTY:
                    draws[i, j] += 1
                    draws[j, i] += 1
                else:
                    win, lose = (bi, wi) if w == BLACK else (wi, bi)
                    wins[win, lose] += 1
                for side, idx in ((BLACK, bi), (WHITE, wi)):
                    s = res["stats"][side]
                    tot_time[idx] += s["time"]
                    tot_nodes[idx] += s["nodes"]
                    tot_moves[idx] += s["moves"]
            if progress:
                print(
                    f"  {names[i]} vs {names[j]}: {wins[i, j]}-{wins[j, i]}"
                    f" ({draws[i, j]} draws)"
                )
    per = np.maximum(tot_moves, 1)
    return {
        "agents": names,
        "wins": wins,
        "draws": draws,
        "games": games,
        "avg_time": tot_time / per,
        "avg_nodes": tot_nodes / per,
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def draw_board(board, ax=None, legal=None, last_move=None):
    """Draw the board with matplotlib. legal: list of moves to mark with dots
    (or True for the side to move's legal moves); last_move: (r, c) to highlight."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    n = board.size
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.clear()
    ax.add_patch(Rectangle((0, 0), n, n, color="#2e8b57"))
    for k in range(n + 1):
        ax.plot([k, k], [0, n], color="black", lw=1)
        ax.plot([0, n], [k, k], color="black", lw=1)
    for r in range(n):
        for c in range(n):
            v = board.cells[r * n + c]
            if v != EMPTY:
                ax.add_patch(
                    Circle(
                        (c + 0.5, r + 0.5),
                        0.42,
                        facecolor="black" if v == BLACK else "white",
                        edgecolor="black",
                        lw=1.2,
                    )
                )
    if legal is True:
        legal = board.legal_moves()
    for r, c in legal or []:
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.09, color="black", alpha=0.55))
    if last_move is not None:
        r, c = last_move
        ax.add_patch(
            Rectangle(
                (c + 0.04, r + 0.04), 0.92, 0.92, fill=False, edgecolor="#e53935", lw=3
            )
        )
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks([c + 0.5 for c in range(n)])
    ax.set_xticklabels([chr(97 + c) for c in range(n)])
    ax.set_yticks([r + 0.5 for r in range(n)])
    ax.set_yticklabels([str(r + 1) for r in range(n)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    b, w = board.score()
    ax.set_title(f"Black {b}  -  White {w}", y=1.08)
    return ax


def play_widget(ai_agent, size=8, human=BLACK):
    """Clickable human-vs-AI board. Returns the widget (display it as the last
    expression of a cell, or with IPython.display.display)."""
    import ipywidgets as W

    state = {"board": Board.initial(size), "last": None, "msg": ""}
    status = W.HTML()
    new_btn = W.Button(description="New game", button_style="info")
    cell_layout = lambda: W.Layout(width="46px", height="46px", margin="0", padding="0")
    buttons = [
        [W.Button(layout=cell_layout()) for _ in range(size)] for _ in range(size)
    ]

    def refresh():
        b = state["board"]
        legal = (
            set(b.legal_moves())
            if (b.to_move == human and not b.is_terminal())
            else set()
        )
        for r in range(size):
            for c in range(size):
                v, btn = b.cells[r * size + c], buttons[r][c]
                btn.description = (
                    "⚫"
                    if v == BLACK
                    else "⚪" if v == WHITE else "•" if (r, c) in legal else ""
                )
                btn.style.button_color = (
                    "#e8c547" if (r, c) == state["last"] else "#2e8b57"
                )
        bl, wh = b.score()
        if b.is_terminal():
            w = b.winner()
            text = (
                "<b>Game over: "
                + ("draw" if w == EMPTY else ("you win!" if w == human else "AI wins"))
                + "</b>"
            )
        else:
            text = "Your turn" if b.to_move == human else "AI thinking..."
        status.value = (
            f"Black ⚫ {bl} &nbsp; White ⚪ {wh} &nbsp;|&nbsp; "
            f"You: {_NAME[human]} &nbsp;|&nbsp; {text} {state['msg']}"
        )

    def advance():
        """Let the AI move (and handle passes) until it's the human's turn."""
        b, notes = state["board"], []
        while not b.is_terminal():
            if not b.legal_moves():
                notes.append(("You" if b.to_move == human else "AI") + " must pass.")
                b = b.apply(None)
            elif b.to_move == human:
                break
            else:
                mv = ai_agent.choose(b)
                b, state["last"] = b.apply(mv), mv
                notes.append(f"AI played {_move_name(mv)}.")
        state["board"], state["msg"] = b, " ".join(notes[-2:])

    def click(r, c):
        b = state["board"]
        if b.to_move == human and (r, c) in b.legal_moves():
            state["board"], state["last"] = b.apply((r, c)), (r, c)
            advance()
            refresh()

    def new_game(_=None):
        state.update(board=Board.initial(size), last=None, msg="")
        advance()
        refresh()

    for r in range(size):
        for c in range(size):
            buttons[r][c].on_click(lambda _b, r=r, c=c: click(r, c))
    new_btn.on_click(new_game)
    new_game()
    rows = [W.HBox(row, layout=W.Layout(margin="0")) for row in buttons]
    return W.VBox([status, W.VBox(rows, layout=W.Layout(margin="0")), new_btn])


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.perf_counter()
    # 1. random vs random: games finish, counts consistent
    for size in (4, 6, 8):
        for s in range(5):
            res = play_game(RandomAgent(s), RandomAgent(100 + s), size)
            last = res["history"][-1]
            b, w = res["score"]
            assert (
                last.is_terminal()
                and b + w == sum(v != EMPTY for v in last.cells) <= size * size
            )
            assert b + w == 4 + res["n_moves"], (b, w, res["n_moves"])
    print("random vs random: OK")

    # 2. alpha-beta (no ordering) picks the same move as minimax; compare nodes
    rnd = random.Random(1)
    mid = Board.initial(8)
    for _ in range(12):
        mid = mid.apply(rnd.choice(mid.legal_moves() or [None]))
    for name, pos in [("initial", Board.initial(8)), ("midgame", mid)]:
        mm = MinimaxAgent(3)
        ab = AlphaBetaAgent(3, move_ordering=False)
        abo = AlphaBetaAgent(3, move_ordering=True)
        t = time.perf_counter()
        m1 = mm.choose(pos)
        tm = time.perf_counter() - t
        t = time.perf_counter()
        m2 = ab.choose(pos)
        ta = time.perf_counter() - t
        t = time.perf_counter()
        m3 = abo.choose(pos)
        to = time.perf_counter() - t
        assert m1 == m2, (m1, m2)
        print(
            f"{name:8s} d3: minimax {mm.nodes:6d} nodes {tm:.2f}s | alpha-beta {ab.nodes:6d} nodes "
            f"{ta:.2f}s | +ordering {abo.nodes:6d} nodes {to:.2f}s (move {m1}/{m3})"
        )
    rnd = random.Random(7)
    pos, same = Board.initial(6), 0
    for _ in range(30):
        mv = pos.legal_moves()
        if not mv:
            break
        a, b = MinimaxAgent(3).choose(pos), AlphaBetaAgent(
            3, move_ordering=False
        ).choose(pos)
        assert a == b
        same += 1
        pos = pos.apply(rnd.choice(mv))
    print(f"minimax == alpha-beta on {same} positions: OK")

    # 3. strength checks
    def match(agent, n, size=8, **kw):
        wins = 0
        for g in range(n):
            a, r = agent, RandomAgent(g)
            black, white = (a, r) if g % 2 == 0 else (r, a)
            res = play_game(black, white, size, **kw)
            wins += res["winner"] == (BLACK if g % 2 == 0 else WHITE)
        return wins

    t = time.perf_counter()
    print(
        f"AlphaBeta(d3) beat Random {match(AlphaBetaAgent(3), 6)}/6 "
        f"({time.perf_counter() - t:.1f}s for 6 games)"
    )
    t = time.perf_counter()
    mc = MCTSAgent(0.2, seed=0)
    print(
        f"MCTS(0.2s) beat Random {match(mc, 4)}/4  (last move: {mc.iterations} iterations; "
        f"{time.perf_counter() - t:.1f}s)"
    )
    t = time.perf_counter()
    ab = AlphaBetaAgent(time_limit=0.2)
    ab.choose(mid)
    print(
        f"iterative deepening 0.2s from midgame: depth {ab.depth_reached}, {ab.nodes} nodes"
    )
    print(f"total self-check {time.perf_counter() - t0:.1f}s")
