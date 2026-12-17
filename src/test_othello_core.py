"""Rule tests for othello_core. Run: pytest test_othello_core.py  (or python test_othello_core.py)"""

from othello_core import (
    BLACK,
    DEFAULT_WEIGHTS,
    EMPTY,
    WHITE,
    Board,
    RandomAgent,
    evaluate,
    features,
    play_game,
)


def make(rows, to_move=BLACK):
    """Build a board from strings of X (black), O (white), . (empty)."""
    sym = {"X": BLACK, "O": WHITE, ".": EMPTY}
    cells = [sym[ch] for row in rows for ch in row]
    return Board(len(rows), cells, to_move)


def test_initial_position():
    b = Board.initial(8)
    assert b.score() == (2, 2)
    assert b.grid[3][3] == WHITE and b.grid[4][4] == WHITE
    assert b.grid[3][4] == BLACK and b.grid[4][3] == BLACK
    assert sorted(b.legal_moves()) == [(2, 3), (3, 2), (4, 5), (5, 4)]
    assert len(b.legal_moves(WHITE)) == 4 and not b.is_terminal()


def test_apply_flips_and_switches_turn():
    b = Board.initial(8).apply((2, 3))
    assert b.score() == (4, 1) and b.to_move == WHITE
    assert b.grid[3][3] == BLACK


def test_apply_returns_new_board_and_rejects_illegal():
    b = Board.initial(8)
    b.apply((2, 3))
    assert b.score() == (2, 2)  # original untouched
    try:
        b.apply((0, 0))
        assert False, "illegal move accepted"
    except ValueError:
        pass


def test_flip_multiple_directions():
    # black plays (2,2): flips up (1,2) [anchor (0,2)] and diagonal (1,1) [anchor (0,0)]
    c = make(["X.X.", ".OO.", "....", "...."], to_move=BLACK)
    assert (2, 2) in c.legal_moves()
    c2 = c.apply((2, 2))
    assert c2.grid[1][2] == BLACK and c2.grid[1][1] == BLACK
    assert c2.score() == (5, 0)


def test_pass_handling():
    # White to move but cannot; black can still play -> pass, not terminal
    b = make(["XO..", "....", "....", "...."], to_move=BLACK)
    assert b.legal_moves(BLACK) == [(0, 2)]
    b2 = b.apply((0, 2))  # black wins the only white disc
    assert b2.score() == (3, 0)
    b = make(["OX..", "....", "....", "...."], to_move=BLACK)
    assert b.legal_moves(BLACK) == [] and b.legal_moves(WHITE) == [(0, 2)]
    assert not b.is_terminal()  # white can move
    passed = b.apply(None)
    assert passed.to_move == WHITE and passed.score() == b.score()


def test_terminal_and_winner():
    b = make(["XXXX", "XXXX", "XXOO", "OOOO"])
    assert b.is_terminal() and b.winner() == BLACK
    assert evaluate(b, BLACK) > 1e5 and evaluate(b, WHITE) < -1e5
    d = make(["XXXX", "XXXX", "OOOO", "OOOO"])
    assert d.is_terminal() and d.winner() == EMPTY and evaluate(d, BLACK) == 0


def test_features_range_and_symmetry():
    b = Board.initial(8)
    f = features(b, BLACK)
    assert all(-1 <= v <= 1 for v in f.values()) and set(f) == set(DEFAULT_WEIGHTS)
    assert abs(evaluate(b, BLACK) + evaluate(b, WHITE)) < 1e-9  # symmetric start
    g = features(b.apply((2, 3)), WHITE)
    assert all(-1 <= v <= 1 for v in g.values())


def test_other_sizes_and_random_games():
    for size in (4, 6, 8):
        b = Board.initial(size)
        assert b.score() == (2, 2)
        res = play_game(RandomAgent(1), RandomAgent(2), size)
        assert res["history"][-1].is_terminal()
        assert sum(res["score"]) == 4 + res["n_moves"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
