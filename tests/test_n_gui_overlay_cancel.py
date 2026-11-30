"""#35: overlay reads share one Negamax, so only one may search at a time.

A new overlay read (a human turn, an undo, an overlay toggle) cancels the
read still running, which stops before the new one touches the engine's
``_root_ply``, ``_deadline``, ``nodes`` or transposition table. A
cancelled read's result is never drawn.

The GUI tests need tkinter but no display: they drive the overlay worker
on a window object that was never built.
"""

import os
import queue
import threading
import time
import types
import unittest
from unittest import mock

from n_in_a_row import game, search

_JOIN_SECONDS = 10.0


def _import_gui(test):
    try:
        from n_in_a_row import gui
    except (ImportError, SystemExit):
        if os.environ.get('CI'):
            raise
        test.skipTest('tkinter is not available')
    return gui


class _SlowEngine:
    """Stands in for the shared Negamax; each read takes ``seconds``.

    It keeps one piece of instance-wide state, like Negamax's ``_root_ply``,
    and records whether a second read ever ran while one was in progress or
    overwrote that state under it.
    """

    def __init__(self, seconds):
        self.seconds = seconds
        self.cancelled = None
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.root_ply = None
        self.clobbered = False
        self.outcomes = {}
        self.started = threading.Event()

    def evaluate_moves(self, board):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        ply = board.ply
        self.root_ply = ply
        self.started.set()
        try:
            end = time.monotonic() + self.seconds
            while True:
                check = self.cancelled
                if check is not None and check():
                    self.outcomes[ply] = 'cancelled'
                    raise search.SearchCancelled()
                if time.monotonic() >= end:
                    break
                time.sleep(0.005)
            if self.root_ply != ply:
                self.clobbered = True
            self.outcomes[ply] = 'done'
            return {
                m: search.SearchResult(m, float(ply), 1, 1, True, 0.0)
                for m in board.legal_moves()
            }
        finally:
            with self._guard:
                self.active -= 1


class TestOverlayReadsTakeTurns(unittest.TestCase):
    def setUp(self):
        self.gui = _import_gui(self)
        self.threads = []

        def thread(*args, **kwargs):
            t = threading.Thread(*args, **kwargs)
            self.threads.append(t)
            return t

        fake = types.SimpleNamespace(Thread=thread, Lock=threading.Lock)
        patcher = mock.patch.object(self.gui, 'threading', fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _window(self, engine):
        """A two-human window on a 3x3 board, never built or drawn."""
        w = object.__new__(self.gui.TicTacToeGUI)
        w.root = mock.Mock()
        w.board = game.Board(3, 3, 3)
        w.agent = None
        w.human_side = game.X
        w.thinking = False
        w.generation = 1
        w.queue = queue.Queue()
        w.solver_values = {}
        w.solver_engine = engine
        w.show_solver = mock.Mock()
        w.show_solver.get.return_value = True
        w.draw = mock.Mock()
        # The fix's state; ignored by the code before it.
        w._overlay_read = 0
        w._overlay_thread = None
        return w

    def _join(self):
        for t in self.threads:
            t.join(_JOIN_SECONDS)
            self.assertFalse(t.is_alive(), 'an overlay worker hung')

    def _solver_items(self, w):
        items = []
        while True:
            try:
                item = w.queue.get_nowait()
            except queue.Empty:
                return items
            if item[0] == 'solver':
                items.append(item)

    def _play(self, w, move):
        w.board.push(move)
        w.solver_values = {}
        w.after_move()

    def test_new_read_cancels_the_running_one(self):
        # Read 1 is cancelled long before it could finish on its own.
        engine = _SlowEngine(seconds=_JOIN_SECONDS / 2)
        w = self._window(engine)
        self._play(w, 4)
        self.assertTrue(engine.started.wait(_JOIN_SECONDS))
        engine.seconds = 0.2
        self._play(w, 0)
        self._join()

        self.assertEqual(engine.outcomes, {1: 'cancelled', 2: 'done'})
        self.assertEqual(engine.max_active, 1, 'two reads searched at once')
        self.assertFalse(engine.clobbered)
        items = self._solver_items(w)
        self.assertEqual(len(items), 1)
        values = items[0][4]
        self.assertEqual({r.value for r in values.values()}, {2.0})

    def test_second_read_is_the_one_drawn(self):
        engine = _SlowEngine(seconds=0.5)
        w = self._window(engine)
        self._play(w, 4)
        self.assertTrue(engine.started.wait(_JOIN_SECONDS))
        self._play(w, 0)
        self._join()
        w._poll()

        self.assertEqual(sorted(w.solver_values), w.board.legal_moves())
        self.assertEqual({r.value for r in w.solver_values.values()}, {2.0})

    def test_many_quick_reads_never_overlap(self):
        engine = _SlowEngine(seconds=0.3)
        w = self._window(engine)
        for move in (4, 0, 8, 2):
            self._play(w, move)
        self._join()

        self.assertEqual(engine.max_active, 1, 'two reads searched at once')
        self.assertFalse(engine.clobbered)
        self.assertEqual(engine.outcomes.get(4), 'done')
        self.assertNotIn('done', [engine.outcomes.get(p) for p in (1, 2, 3)])
        items = self._solver_items(w)
        self.assertEqual([item[3] for item in items], [w.board.hash])

    def test_overlay_toggled_off_cancels_the_running_read(self):
        engine = _SlowEngine(seconds=_JOIN_SECONDS / 2)
        w = self._window(engine)
        self._play(w, 4)
        self.assertTrue(engine.started.wait(_JOIN_SECONDS))
        # What the overlay checkbox does: new_game(keep_position=True).
        w.show_solver.get.return_value = False
        w.generation += 1
        w.after_move()
        self._join()

        self.assertEqual(engine.outcomes, {1: 'cancelled'})
        self.assertEqual(self._solver_items(w), [])

    def test_superseded_read_is_never_drawn(self):
        # The read finishes before a newer read is asked for on the same
        # position and game; its result is still that of a cancelled read.
        engine = _SlowEngine(seconds=0.0)
        w = self._window(engine)
        self._play(w, 4)
        self._join()
        w.show_solver.get.return_value = False
        w.after_move()
        w._poll()

        self.assertEqual(w.solver_values, {})


class TestNegamaxCancel(unittest.TestCase):
    def test_cancel_before_start_raises_and_keeps_board(self):
        engine = search.Negamax(max_depth=None, time_limit=2.0)
        engine.cancelled = lambda: True
        b = game.Board(3, 3, 3)
        b.push(4)
        before = (list(b.cells), b.ply, b.hash)
        with self.assertRaises(search.SearchCancelled):
            engine.evaluate_moves(b)
        self.assertEqual((list(b.cells), b.ply, b.hash), before)

    def test_cancel_stops_a_running_search_promptly(self):
        engine = search.Negamax(max_depth=None, time_limit=None)
        engine.cancelled = lambda: engine.nodes >= 1024
        b = game.Board(4, 4, 4)
        with self.assertRaises(search.SearchCancelled):
            engine.search(b)
        # Stopped at a cancel check, not after searching the board.
        self.assertLessEqual(engine.nodes, 4096)
        self.assertEqual((b.ply, b.hash), (0, 0))
        self.assertTrue(all(c == game.EMPTY for c in b.cells))

    def test_cancelled_search_leaves_the_engine_usable(self):
        engine = search.Negamax(max_depth=None, time_limit=None)
        engine.cancelled = lambda: engine.nodes >= 1024
        b = game.Board(3, 3, 3)
        with self.assertRaises(search.SearchCancelled):
            engine.evaluate_moves(b)
        engine.cancelled = None
        warm = engine.evaluate_moves(b)
        fresh = search.Negamax().evaluate_moves(game.Board(3, 3, 3))
        self.assertEqual(
            {m: r.value for m, r in warm.items()},
            {m: r.value for m, r in fresh.items()},
        )

    def test_no_cancel_hook_by_default(self):
        self.assertIsNone(search.Negamax().cancelled)


if __name__ == '__main__':
    unittest.main()
