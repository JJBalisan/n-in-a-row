"""#71: the GUI's New game checks a `locked:` spec against the board played.

Decision (7 Dec 2026, JJ): New game loads the opponent with the board it
is about to play, so a `locked:` cell that is not on that board (say
`locked:zz9`) is refused with the usual "Cannot load opponent" dialog,
naming the spec, and the previous game is kept (#64). A cell that is on
the chosen board loads.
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


class TestLockedCellsOnTheBoard(unittest.TestCase):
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

        # No engine thread runs: the opponent is only loaded, not asked.
        fake = mock.Mock()
        fake.Lock = threading.Lock
        patcher = mock.patch.object(gui, 'threading', fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(gui.messagebox, 'showerror')
        self.showerror = patcher.start()
        self.addCleanup(patcher.stop)
        self.window = gui.TicTacToeGUI(
            self.root,
            3,
            3,
            3,
            opponent_spec='human',
            human_side=game.X,
            show_solver=False,
        )

    def _new_game(self, spec, size):
        self.window.opp_var.set(spec)
        self.window.rows_var.set(size)
        self.window.cols_var.set(size)
        self.window.k_var.set(3)
        self.window.new_game()

    def test_cell_off_the_board_is_refused(self):
        board = self.window.board
        for spec in ('locked:zz9', 'locked:d1'):
            with self.subTest(spec=spec):
                self.showerror.reset_mock()
                self._new_game(spec, 3)
                self.showerror.assert_called_once()
                title, message = self.showerror.call_args[0]
                self.assertEqual(title, 'Cannot load opponent')
                self.assertTrue(
                    message.startswith(f'agent spec {spec!r}: cell '), message
                )
                self.assertIs(self.window.board, board)
                self.assertEqual(self.window.opponent_spec, 'human')
                self.assertIsNone(self.window.agent)

    def test_cell_on_the_board_loads(self):
        # d1 is on a 4x4 board, though not on the 3x3 one being replaced.
        self._new_game('locked:d1', 4)
        self.showerror.assert_not_called()
        self.assertEqual(self.window.board.spec, (4, 4, 3))
        self.assertEqual(self.window.opponent_spec, 'locked:d1')
        self.assertIsNotNone(self.window.agent)


if __name__ == '__main__':
    unittest.main()
