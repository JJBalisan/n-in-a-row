"""#64: a failed opponent load keeps the previous game and opponent.

Decision (30 Nov 2026): when the opponent spec fails to load, the GUI
shows the error dialog and leaves the previous game and opponent alone;
no fallback to "perfect".
"""

import os
import threading
import unittest
from unittest import mock

from n_in_a_row import game


def _import_gui(test):
    try:
        from n_in_a_row import gui
    except (ImportError, SystemExit):
        if os.environ.get('CI'):
            raise
        test.skipTest('tkinter is not available')
    return gui


class _Agent:
    def select(self, board):
        return board.legal_moves()[0]

    def explain(self, board):
        del board
        return ''


class TestFailedOpponentLoad(unittest.TestCase):
    def setUp(self):
        gui = _import_gui(self)
        try:
            self.root = gui.tk.Tk()
        except gui.tk.TclError:
            if os.environ.get('CI'):
                raise
            self.skipTest('no display')
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.workers = []

        def thread(target, args=(), kwargs=None, daemon=None, **_):
            self.workers.append((target, tuple(args), dict(kwargs or {})))
            return mock.Mock()

        fake = mock.Mock()
        fake.Lock = threading.Lock
        fake.Thread.side_effect = thread
        patcher = mock.patch.object(gui, 'threading', fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(gui.messagebox, 'showerror')
        self.showerror = patcher.start()
        self.addCleanup(patcher.stop)
        self.gui = gui

    def _window(self, spec, side=game.X):
        return self.gui.TicTacToeGUI(
            self.root,
            3,
            3,
            3,
            opponent_spec=spec,
            human_side=side,
            show_solver=False,
        )

    def _drain(self, window):
        while self.workers:
            target, args, kwargs = self.workers.pop(0)
            target(*args, **kwargs)
        window._poll()

    def _fail_new_game(self, window, spec='nosuch:agent'):
        window.opp_var.set(spec)
        window.rows_var.set(5)
        window.side_var.set('O' if window.human_side == game.X else 'X')
        load = mock.patch.object(
            self.gui.agents,
            'load_agent',
            side_effect=ValueError(f'unknown agent spec {spec!r}'),
        )
        with load as loader:
            window.new_game()
        return loader

    def test_human_game_is_kept(self):
        window = self._window('human')
        window.board.push(4)
        board, generation = window.board, window.generation
        loader = self._fail_new_game(window)
        self.showerror.assert_called_once()
        self.assertEqual(self.showerror.call_args[0][0], 'Cannot load opponent')
        loader.assert_called_once()
        self.assertIs(window.board, board)
        self.assertEqual(window.board.spec, (3, 3, 3))
        self.assertEqual(window.board.ply, 1)
        self.assertEqual(window.opponent_spec, 'human')
        self.assertIsNone(window.agent)
        self.assertEqual(window.human_side, game.X)
        self.assertEqual(window.generation, generation)

    def test_engine_opponent_is_kept(self):
        first = _Agent()
        with mock.patch.object(
            self.gui.agents, 'load_agent', return_value=first
        ):
            window = self._window('negamax:3')
        self._drain(window)
        window.board.push(4)
        lock = window.agent_lock
        loader = self._fail_new_game(window, 'perfekt')
        loader.assert_called_once()
        self.showerror.assert_called_once()
        self.assertIs(window.agent, first)
        self.assertIs(window.agent_lock, lock)
        self.assertEqual(window.opponent_spec, 'negamax:3')
        self.assertEqual(window.board.ply, 1)

    def test_pending_engine_move_still_lands(self):
        with mock.patch.object(
            self.gui.agents, 'load_agent', return_value=_Agent()
        ):
            window = self._window('negamax:3', side=game.O)
        self.assertTrue(window.thinking)
        self._fail_new_game(window)
        self.assertTrue(window.thinking)
        self._drain(window)
        self.assertEqual(window.board.ply, 1)
        self.assertFalse(window.thinking)
        self.showerror.assert_called_once()

    def test_startup_failure_still_falls_back_to_perfect(self):
        # Not covered by the decision: at startup there is no previous
        # game to keep, so the old fallback stays until JJ decides.
        perfect = _Agent()

        def load(spec, rng, board=None):
            del rng, board
            if spec == 'perfect':
                return perfect
            raise ValueError(f'unknown agent spec {spec!r}')

        with mock.patch.object(self.gui.agents, 'load_agent', side_effect=load):
            window = self._window('perfekt')
        self.showerror.assert_called_once()
        self.assertIs(window.agent, perfect)
        self.assertEqual(window.opponent_spec, 'perfect')
        self.assertEqual(window.opp_var.get(), 'perfect')


if __name__ == '__main__':
    unittest.main()
