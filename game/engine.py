"""Standalone Othello engine + iterative-deepening Alpha-Beta bot (no pygame)."""

import math
import time

EMPTY, BLACK, WHITE = 0, 1, -1
INF = float("inf")
WIN = 1e6
N = 8
NAME = {BLACK: "Black", WHITE: "White", EMPTY: "Draw"}

_DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _build_tables(n):
    rays = []
    for r in range(n):
        for c in range(n):
            cell = []
            for dr, dc in _DIRS:
                ray, rr, cc = [], r + dr, c + dc
                while 0 <= rr < n and 0 <= cc < n:
                    ray.append(rr * n + cc)
                    rr, cc = rr + dr, cc + dc
                if len(ray) >= 2:
                    cell.append(tuple(ray))
            rays.append(cell)
    corners = [0, n - 1, n * (n - 1), n * n - 1]
    xc = []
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
    value = []
    for r in range(n):
        for c in range(n):
            dr, dc = min(r, n - 1 - r), min(c, n - 1 - c)
            if dr == 0 and dc == 0:
                v = 100
            elif dr == 1 and dc == 1:
                v = -40
            elif (dr, dc) in ((0, 1), (1, 0)):
                v = -20
            elif dr == 0 or dc == 0:
                v = 5
            else:
                v = 0
            value.append(v)
    return rays, corners, xc, edges, value


RAYS, CORNERS, XC, EDGES, SQ_VALUE = _build_tables(N)


class Board:
    """Immutable-style Othello position; apply() returns a new Board."""

    def __init__(self, cells, to_move=BLACK):
        self.cells, self.to_move = cells, to_move
        self._moves = {}
        self._terminal = None

    @staticmethod
    def initial():
        cells = [EMPTY] * (N * N)
        c = N // 2
        cells[(c - 1) * N + c - 1] = cells[c * N + c] = WHITE
        cells[(c - 1) * N + c] = cells[c * N + c - 1] = BLACK
        return Board(cells, BLACK)

    def _table(self, player):
        if player in self._moves:
            return self._moves[player]
        cells, opp = self.cells, -player
        table = {}
        for i in range(N * N):
            if cells[i] != EMPTY:
                continue
            flips = []
            for ray in RAYS[i]:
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
                table[(i // N, i % N)] = flips
        self._moves[player] = table
        return table

    def legal_moves(self, player=None):
        return list(self._table(self.to_move if player is None else player))

    def flips(self, move):
        """List of (r, c) cells flipped by `move` for the side to move."""
        f = self._table(self.to_move).get(tuple(move))
        if f is None:
            raise ValueError(f"illegal move {move}")
        return [(j // N, j % N) for j in f]

    def apply(self, move):
        player = self.to_move
        if move is None:
            return Board(self.cells, -player)
        f = self._table(player).get(tuple(move))
        if f is None:
            raise ValueError(f"illegal move {move}")
        cells = self.cells[:]
        cells[move[0] * N + move[1]] = player
        for j in f:
            cells[j] = player
        return Board(cells, -player)

    def is_terminal(self):
        if self._terminal is None:
            self._terminal = not self._table(BLACK) and not self._table(WHITE)
        return self._terminal

    def score(self):
        return self.cells.count(BLACK), self.cells.count(WHITE)

    def winner(self):
        b, w = self.score()
        return BLACK if b > w else WHITE if w > b else EMPTY


def move_name(move):
    return "pass" if move is None else f"{chr(97 + move[1])}{move[0] + 1}"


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
    cells, opp = board.cells, -player
    mine, theirs = cells.count(player), cells.count(opp)
    corner_diff = sum(cells[i] for i in CORNERS) * player
    bad = 0
    for corner, adj in XC:
        if cells[corner] == EMPTY:
            bad += sum(cells[i] for i in adj)
    xc_val = -bad * player / 12.0
    edge_diff = sum(cells[i] for i in EDGES) * player / max(1, len(EDGES))
    return {
        "pieces": _ratio(mine, theirs),
        "mobility": _ratio(len(board._table(player)), len(board._table(opp))),
        "corners": corner_diff / 4.0,
        "xc_squares": xc_val,
        "edges": edge_diff,
    }


def evaluate(board, player, weights=DEFAULT_WEIGHTS):
    if board.is_terminal():
        b, w = board.score()
        diff = (b - w) * player
        return 0.0 if diff == 0 else math.copysign(WIN, diff) + diff
    f = features(board, player)
    return sum(weights[k] * f[k] for k in weights)


def successors(board, order=False):
    moves = board.legal_moves()
    if not moves:
        return [(None, board.apply(None))]
    if order:
        moves.sort(key=lambda m: -SQ_VALUE[m[0] * N + m[1]])
    return [(m, board.apply(m)) for m in moves]


class _Abort(Exception):
    pass


class AlphaBeta:
    """Iterative-deepening alpha-beta. Pass fixed_depth to disable the clock."""

    def __init__(
        self, time_limit=1.0, fixed_depth=None, stop=None, weights=DEFAULT_WEIGHTS
    ):
        self.time_limit, self.fixed_depth = time_limit, fixed_depth
        self.stop, self.weights = stop, weights
        self.info = {}
        self.nodes = 0
        self.depth_reached = 0
        self.value = 0.0

    def choose(self, board):
        t0 = time.perf_counter()
        self.me, self.nodes, self._deadline = board.to_move, 1, None
        self.depth_reached, self.value = 0, 0.0
        if not board.legal_moves():
            self._fill(None, t0)
            return None
        if self.fixed_depth:
            best, self.value = self._root(board, self.fixed_depth, None)
            self.depth_reached = self.fixed_depth
            self._fill(best, t0)
            return best
        best = None
        for d in range(1, board.cells.count(EMPTY) + 1):
            self._deadline = None if d == 1 else t0 + self.time_limit
            try:
                move, value = self._root(board, d, best)
            except _Abort:
                break
            best, self.value, self.depth_reached = move, value, d
            if abs(value) >= WIN or time.perf_counter() - t0 > self.time_limit:
                break
            if self.stop is not None and self.stop.is_set():
                break
        self._fill(best, t0)
        return best

    def _fill(self, move, t0):
        self.info = {
            "move": move,
            "depth_reached": self.depth_reached,
            "nodes": self.nodes,
            "time": time.perf_counter() - t0,
            "value": self.value,
        }

    def _root(self, board, depth, first):
        kids = successors(board, True)
        if first is not None:
            kids.sort(key=lambda mc: mc[0] != first)
        best, alpha = None, -INF
        for move, child in kids:
            v = self._ab(child, depth - 1, alpha, INF)
            if v > alpha:
                best, alpha = move, v
        return best, alpha

    def _ab(self, board, depth, alpha, beta):
        self.nodes += 1
        if self.nodes % 256 == 0:
            if self.stop is not None and self.stop.is_set() and self._deadline:
                raise _Abort
            if self._deadline and time.perf_counter() > self._deadline:
                raise _Abort
        if depth == 0 or board.is_terminal():
            return evaluate(board, self.me, self.weights)
        if board.to_move == self.me:
            for _, child in successors(board, True):
                alpha = max(alpha, self._ab(child, depth - 1, alpha, beta))
                if alpha >= beta:
                    break
            return alpha
        for _, child in successors(board, True):
            beta = min(beta, self._ab(child, depth - 1, alpha, beta))
            if alpha >= beta:
                break
        return beta
