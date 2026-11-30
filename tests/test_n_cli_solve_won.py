"""#70: solve on an already-won position says who won, not "loss in 0".

Decision (JJ, 30 Nov 2026): `solve` reports an already-won position in
plain words ("X has won").
"""

import contextlib
import io
import unittest

from n_in_a_row import cli


def _solve(moves):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["solve", "--size", "3", *moves])
    return code, out.getvalue()


class TestSolveWonPosition(unittest.TestCase):
    def test_x_has_won(self):
        code, out = _solve(["a1", "b1", "a2", "b2", "a3"])
        self.assertEqual(code, 0)
        self.assertIn("X has won", out)
        self.assertNotIn("loss in 0", out)

    def test_o_has_won(self):
        code, out = _solve(["a1", "b1", "a2", "b2", "c3", "b3"])
        self.assertEqual(code, 0)
        self.assertIn("O has won", out)
        self.assertNotIn("loss in 0", out)

    def test_unfinished_position_unchanged(self):
        code, out = _solve(["a1", "b1"])
        self.assertEqual(code, 0)
        self.assertIn("X to move: ", out)
        self.assertNotIn("has won", out)


if __name__ == "__main__":
    unittest.main()
