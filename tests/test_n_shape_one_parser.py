"""#61 (merged into #58): one board-shape parser for every entry point.

TestCharacterisation probes each entry point's real argument handling on
the inputs where all the copies agreed on f75c4a1 (it passed there and
must still pass). TestOneParser is the decision (30 Nov 2026): 0 for
rows, cols or k is an error everywhere, and train_policy.py gains
--rows/--cols.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

from n_in_a_row import cli, game


class _Shape(Exception):  # noqa: N818 (a probe's escape hatch)
    pass


def _need_numpy(test):
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        if os.environ.get("CI"):
            raise
        test.skipTest("NumPy is not installed")


def _probe_cli(argv):
    class Recorded(game.Board):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            raise _Shape(self.spec)

    with mock.patch.object(cli.game, "Board", Recorded):
        try:
            cli.main(["solve", *argv])
        except _Shape as shape:
            return shape.args[0]
    raise AssertionError("no board built")


def _probe_gui(test, argv):
    try:
        from n_in_a_row import gui
    except (ImportError, SystemExit):
        if os.environ.get("CI"):
            raise
        test.skipTest("tkinter is not available")

    def window(root, rows, cols, k, **_):
        raise _Shape((rows, cols, k))

    with (
        mock.patch.object(gui, "TicTacToeGUI", side_effect=window),
        mock.patch.object(gui.tk, "Tk"),
    ):
        try:
            gui.main(argv)
        except _Shape as shape:
            return shape.args[0]
    raise AssertionError("no window opened")


def _shape_from(*args):
    raise _Shape(args[:3])


def _probe_learn(argv):
    from examples import learn_from_solver

    with (
        mock.patch.object(
            learn_from_solver, "collect_positions", side_effect=_shape_from
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        try:
            learn_from_solver.main(argv)
        except _Shape as shape:
            return shape.args[0]
    raise AssertionError("no positions gathered")


def _probe_train(argv):
    from examples import train_policy

    def train(games, opponent, rows, cols, k, **_):
        raise _Shape((rows, cols, k))

    with (
        mock.patch.object(train_policy, "train", side_effect=train),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        try:
            train_policy.main(argv)
        except _Shape as shape:
            return shape.args[0]
    raise AssertionError("no training run")


def _probe_distil(*args):
    from n_in_a_row.harness import trainer

    with mock.patch.object(
        trainer, "collect_positions", side_effect=_shape_from
    ):
        try:
            trainer.distil(*args)
        except _Shape as shape:
            return shape.args[0]
    raise AssertionError("no positions gathered")


# argv -> (rows, cols, k); every entry point with these flags agreed.
AGREED = {
    (): (3, 3, 3),
    ("--size", "4"): (4, 4, 4),
    ("--size", "5", "-k", "4"): (5, 5, 4),
    ("--rows", "3", "--cols", "5"): (3, 5, 3),
    ("--rows", "4"): (4, 4, 4),
    ("--cols", "5"): (3, 5, 3),
    ("--size", "6", "--rows", "4", "-k", "3"): (4, 4, 3),
}
SIZE_AND_K_ONLY = [(), ("--size", "4"), ("--size", "5", "-k", "4")]
# Library arguments (rows, cols, k) -> shape.
LIBRARY = {
    (3,): (3, 3, 3),
    (4,): (4, 4, 4),
    (3, 5): (3, 5, 3),
    (5, 5, 4): (5, 5, 4),
    (3, None, None): (3, 3, 3),
}
GUI_PLAYS = {(), ("--size", "4"), ("--rows", "4"), ("--cols", "5")}


class TestCharacterisation(unittest.TestCase):
    def test_cli(self):
        for argv, want in AGREED.items():
            with self.subTest(argv=argv):
                self.assertEqual(_probe_cli(list(argv)), want)

    def test_gui(self):
        for argv in GUI_PLAYS | {("--rows", "3", "--cols", "5")}:
            with self.subTest(argv=argv):
                self.assertEqual(_probe_gui(self, list(argv)), AGREED[argv])

    def test_learn_from_solver(self):
        _need_numpy(self)
        for argv, want in AGREED.items():
            with self.subTest(argv=argv):
                self.assertEqual(_probe_learn(list(argv)), want)

    def test_train_policy(self):
        _need_numpy(self)
        for argv in SIZE_AND_K_ONLY:
            with self.subTest(argv=argv):
                self.assertEqual(_probe_train(list(argv)), AGREED[argv])

    def test_library(self):
        _need_numpy(self)
        from n_in_a_row import env

        for args, want in LIBRARY.items():
            with self.subTest(args=args):
                self.assertEqual(game.Board(*args).spec, want)
                self.assertEqual(env.TicTacToeEnv(*args).board.spec, want)
                self.assertEqual(_probe_distil(*args), want)

    def test_negative_sizes_raise(self):
        _need_numpy(self)
        from n_in_a_row import env

        for args in ((-1,), (3, -2), (3, 3, -1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    game.Board(*args)
                with self.assertRaises(ValueError):
                    env.TicTacToeEnv(*args)


class TestOneParser(unittest.TestCase):
    def test_resolve_shape(self):
        self.assertEqual(game.resolve_shape(3), (3, 3, 3))
        self.assertEqual(game.resolve_shape(3, 5), (3, 5, 3))
        self.assertEqual(game.resolve_shape(5, 5, 4), (5, 5, 4))
        for bad in ((0,), (4, 0), (3, 3, 0), (3, 3, 4), (-1, 3)):
            with self.subTest(args=bad), self.assertRaises(ValueError):
                game.resolve_shape(*bad)

    def test_zero_is_an_error_in_distil(self):
        _need_numpy(self)
        for args in ((4, 0), (3, 3, 0), (0,)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                _probe_distil(*args)

    def test_zero_is_a_usage_error_in_the_examples(self):
        _need_numpy(self)
        for probe in (_probe_learn, _probe_train):
            for argv in (
                ["--size", "4", "--rows", "0"],
                ["--cols", "0"],
                ["-k", "0"],
                ["--size", "0"],
            ):
                with self.subTest(probe=probe.__name__, argv=argv):
                    err = io.StringIO()
                    with (
                        contextlib.redirect_stderr(err),
                        self.assertRaises(SystemExit) as caught,
                    ):
                        probe(argv)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn("usage:", err.getvalue())

    def test_zero_in_the_cli(self):
        for argv in (["--rows", "0"], ["-k", "0"], ["--size", "0"]):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = cli.main(["solve", *argv])
                self.assertEqual(code, 2)
                self.assertTrue(err.getvalue().startswith("error: "))

    def test_train_policy_takes_rows_and_cols(self):
        _need_numpy(self)
        for argv, want in AGREED.items():
            with self.subTest(argv=argv):
                self.assertEqual(_probe_train(list(argv)), want)


if __name__ == "__main__":
    unittest.main()
