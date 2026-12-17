import os
import random
import sys

import engine as E
import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")


def test_start_moves():
    b = E.Board.initial()
    assert sorted(b.legal_moves()) == [(2, 3), (3, 2), (4, 5), (5, 4)]
    assert b.score() == (2, 2)


def test_flips_known_move():
    b = E.Board.initial()
    assert b.flips((2, 3)) == [(3, 3)]
    nb = b.apply((2, 3))
    assert nb.score() == (4, 1) and nb.to_move == E.WHITE
    assert nb.cells[2 * 8 + 3] == E.BLACK and nb.cells[3 * 8 + 3] == E.BLACK


def test_illegal_move():
    with pytest.raises(ValueError):
        E.Board.initial().apply((0, 0))


def test_pass_and_terminal():
    cells = [E.EMPTY] * 64
    cells[0], cells[1] = E.BLACK, E.WHITE  # White to move has no capture
    b = E.Board(cells, E.WHITE)
    assert b.legal_moves() == [] and b.legal_moves(E.BLACK) == [(0, 2)]
    assert not b.is_terminal()
    assert b.apply(None).to_move == E.BLACK
    full = E.Board([E.BLACK] * 40 + [E.WHITE] * 24, E.BLACK)
    assert full.is_terminal() and full.winner() == E.BLACK
    assert E.evaluate(full, E.BLACK) == 1e6 + 16
    assert E.evaluate(full, E.WHITE) == -(1e6 + 16)
    assert E.evaluate(E.Board([E.BLACK] * 32 + [E.WHITE] * 32), E.BLACK) == 0.0


def _random_positions(k, seed=42):
    rng = random.Random(seed)
    out = []
    while len(out) < k:
        b = E.Board.initial()
        for _ in range(rng.randint(8, 24)):
            m = b.legal_moves()
            if not m:
                b = b.apply(None)
                if b.is_terminal():
                    break
                continue
            b = b.apply(rng.choice(m))
        if not b.is_terminal() and b.legal_moves():
            out.append(b)
    return out


def test_eval_symmetry():
    for b in _random_positions(10):
        assert E.evaluate(b, E.BLACK) == pytest.approx(
            -E.evaluate(b, E.WHITE), abs=1e-9
        )


def _src():
    if not os.path.isdir(SRC):
        pytest.skip("src missing")
    sys.path.insert(0, SRC)
    try:
        import othello_core as core
    except ImportError:
        pytest.skip("src import failed")
    return core


def _to_core(core, b):
    cb = core.Board(8, b.cells[:], b.to_move)
    return cb


def test_equivalence_with_src():
    core = _src()
    for b in _random_positions(10, seed=7):
        cb = _to_core(core, b)
        for p in (E.BLACK, E.WHITE):
            assert E.evaluate(b, p) == pytest.approx(core.evaluate(cb, p), abs=1e-9)
        assert sorted(b.legal_moves()) == sorted(cb.legal_moves())
        ab = E.AlphaBeta(fixed_depth=3)
        ab.choose(b)
        ref = core.AlphaBetaAgent(3)
        ref.me, ref.nodes, ref._deadline = cb.to_move, 1, None
        _, ref_value = ref._root(cb, 3, None)
        assert ab.value == pytest.approx(ref_value, abs=1e-9)


def test_time_limited_and_stop():
    import threading

    b = _random_positions(1)[0]
    ab = E.AlphaBeta(0.2)
    m = ab.choose(b)
    assert m in b.legal_moves() and ab.info["depth_reached"] >= 1
    ev = threading.Event()
    ev.set()
    ab2 = E.AlphaBeta(5.0, stop=ev)
    ab2.choose(b)
    assert ab2.info["time"] < 2.0
