"""#41: the GUI plays the shape on its command line, or refuses it.

Decision (30 Nov 2026): `main()` exits 2 with a usage error naming the
3..15 range for a shape the window would not play as given, and the k
spinbox minimum is 2, so `-k 2` is played as given.
"""

import contextlib
import io
import os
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


class TestMainRefusesShape(unittest.TestCase):
    def setUp(self):
        self.gui = _import_gui(self)

    def _main(self, argv):
        err = io.StringIO()
        no_window = mock.patch.object(
            self.gui.tk, 'Tk', side_effect=AssertionError('window opened')
        )
        quiet = contextlib.redirect_stderr(err)
        raises = self.assertRaises(SystemExit)
        with no_window, quiet, raises as caught:
            self.gui.main(argv)
        return caught.exception.code, err.getvalue()

    def test_shapes_the_window_would_change_are_refused(self):
        for argv in (
            ['--size', '20'],
            ['--size', '2', '-k', '2'],
            ['--size', '16'],
            ['--rows', '3', '--cols', '20'],
            ['--rows', '0'],
            ['-k', '1'],
            ['-k', '0'],
            ['--size', '3', '-k', '4'],
            ['--rows', '4', '--cols', '5', '-k', '6'],
        ):
            with self.subTest(argv=argv):
                code, err = self._main(argv)
                self.assertEqual(code, 2)
                self.assertIn('usage:', err)
                self.assertIn('3..15', err)
                self.assertNotIn('Traceback', err)


class TestWindowPlaysTheShape(unittest.TestCase):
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
        patcher = mock.patch.object(gui.messagebox, 'showerror')
        self.showerror = patcher.start()
        self.addCleanup(patcher.stop)
        self.gui = gui

    def test_accepted_shapes_are_played_as_given(self):
        for shape in (
            (3, 3, 2),
            (4, 4, 2),
            (3, 3, 3),
            (15, 15, 15),
            (3, 15, 2),
        ):
            with self.subTest(shape=shape):
                window = self.gui.TicTacToeGUI(
                    self.root,
                    *shape,
                    opponent_spec='human',
                    human_side=game.X,
                    show_solver=False,
                )
                self.assertEqual(window.board.spec, shape)
                self.assertEqual(window.k_var.get(), shape[2])
                self.showerror.assert_not_called()

    def test_main_opens_an_accepted_shape(self):
        seen = {}

        def window(root, rows, cols, k, **_):
            seen['shape'] = (rows, cols, k)

        fake_window = mock.patch.object(
            self.gui, 'TicTacToeGUI', side_effect=window
        )
        with fake_window, mock.patch.object(self.gui.tk, 'Tk') as tk_root:
            self.assertEqual(self.gui.main(['--size', '3', '-k', '2']), 0)
        tk_root.return_value.mainloop.assert_called_once()
        self.assertEqual(seen['shape'], (3, 3, 2))


if __name__ == '__main__':
    unittest.main()
