"""#71: a bad depth, agent spec or agent/board mismatch is a usage error.

Each case used to end in a traceback with exit 1 (solve printed the board
first). Now main() prints one line, `error: ...`, and exits 2.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

from n_in_a_row import cli


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(cli, "_color", return_value=False),
        mock.patch("sys.stdin", io.StringIO("")),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class TestUsageErrors(unittest.TestCase):
    def _assert_usage_error(self, argv, words):
        code, out, err = _run(argv)
        self.assertEqual(code, 2, err)
        self.assertTrue(err.startswith("error: "), err)
        self.assertEqual(err.count("\n"), 1, err)
        self.assertIn(words, err)
        return out

    def test_solve_depth_zero_prints_no_board(self):
        out = self._assert_usage_error(
            ["solve", "--depth", "0"], "max_depth must be at least 1"
        )
        self.assertEqual(out, "")

    def test_negamax_zero_in_match(self):
        self._assert_usage_error(
            ["match", "--a", "negamax:0", "--b", "random", "--games", "1"],
            "max_depth must be at least 1",
        )

    def test_bench_depth_zero(self):
        self._assert_usage_error(
            ["bench", "--games", "1", "--depth", "0"],
            "max_depth must be at least 1",
        )

    def test_unknown_agent_spec(self):
        for argv in (
            ["play", "--opponent", "nosuch"],
            ["match", "--a", "random", "--b", "nosuch", "--games", "1"],
            ["selfplay", "--agent", "nosuch", "--games", "1"],
        ):
            with self.subTest(argv=argv):
                self._assert_usage_error(argv, "unknown agent 'nosuch'")

    def test_missing_agent_module(self):
        self._assert_usage_error(
            ["play", "--opponent", "no_such_module_xyz:agent"],
            "no_such_module_xyz",
        )

    def test_missing_agent_attribute(self):
        self._assert_usage_error(
            ["match", "--a", "n_in_a_row.agents:Nope", "--b", "random"],
            "has no attribute 'Nope'",
        )

    def test_attribute_that_is_not_an_agent(self):
        self._assert_usage_error(
            ["match", "--a", "math:pi", "--b", "random", "--games", "1"],
            "did not yield an Agent",
        )

    def test_weights_for_another_board_in_match(self):
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            if os.environ.get("CI"):
                raise
            self.skipTest("NumPy is not installed")
        self._assert_usage_error(
            [
                "match",
                "--size",
                "4",
                "-k",
                "3",
                "--a",
                "examples.learn_from_solver:agent",
                "--b",
                "random",
                "--games",
                "2",
            ],
            "weights fit a board of 9 cells, not 4x4",
        )


if __name__ == "__main__":
    unittest.main()
