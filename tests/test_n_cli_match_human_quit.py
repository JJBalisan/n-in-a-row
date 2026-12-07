"""#77: undo and quit for a human seat inside `match`.

Decisions: a human seat's quit (or end of input) stops the match with a
non-zero exit and prints the partial totals (30 Nov 2026); its "undo" is
not available, so a message says so and the move is asked for again
(1 Dec 2026).
"""

import contextlib
import io
import unittest
from unittest import mock

from n_in_a_row import cli

# X a1 b1 c1 against O a2 b2: X wins in five moves.
X_WINS = "a1\na2\nb1\nb2\nc1\n"


def _run(argv, stdin_text):
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch("sys.stdin", io.StringIO(stdin_text)),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def _match(a, b, games, *extra):
    return ["match", "--a", a, "--b", b, "--games", str(games), *extra]


class TestQuit(unittest.TestCase):
    def test_quit_after_a_game_prints_partial_totals(self):
        code, out, err = _run(_match("human", "human", 3), X_WINS + "quit\n")
        self.assertNotEqual(code, 0)
        self.assertIn("resigned", err)
        self.assertIn("stopped after 1 of 3 games", out)
        self.assertIn("human vs human over 1 games: 1-0-0", out)

    def test_quit_in_the_first_game(self):
        code, out, err = _run(_match("human", "random", 2), "quit\n")
        self.assertNotEqual(code, 0)
        self.assertIn("resigned", err)
        self.assertIn("stopped after 0 of 2 games", out)
        self.assertIn("over 0 games: 0-0-0", out)

    def test_input_ending_as_b_stops_the_match(self):
        argv = _match("random", "human", 1, "--no-alternate", "--seed", "1")
        code, out, err = _run(argv, "")
        self.assertNotEqual(code, 0)
        self.assertIn("stopped", err)
        self.assertIn("over 0 games", out)

    def test_finished_match_still_exits_zero(self):
        code, out, _ = _run(_match("human", "human", 1), X_WINS)
        self.assertEqual(code, 0)
        self.assertNotIn("stopped after", out)


class TestUndo(unittest.TestCase):
    def test_undo_is_not_available_and_asks_again(self):
        code, out, err = _run(_match("human", "human", 1), "undo\n" + X_WINS)
        self.assertEqual(code, 0, err)
        self.assertIn("undo is not available in a match", out)
        self.assertIn("over 1 games: 1-0-0", out)

    def test_undo_mid_game_as_b(self):
        stdin = "a1\nu\na2\nb1\nb2\nc1\n"
        code, out, err = _run(_match("human", "human", 1), stdin)
        self.assertEqual(code, 0, err)
        self.assertIn("undo is not available in a match", out)
        self.assertIn("over 1 games: 1-0-0", out)

    def test_noisy_wrapped_human_undo(self):
        argv = _match("noisy:0:human", "human", 1)
        code, out, err = _run(argv, "undo\n" + X_WINS)
        self.assertEqual(code, 0, err)
        self.assertIn("undo is not available in a match", out)

    def test_zoo_wrapped_human_undo_then_quit(self):
        # A human behind a zoo agent still gets the match's undo message,
        # not main()'s "undo only works in play"; q then stops the match.
        for spec in (
            "saboteur:0.1:human",
            "stealth:1:0.5:0.1:human",
            "noisy:0:saboteur:0.1:human",
        ):
            with self.subTest(spec=spec):
                argv = _match(spec, "random", 1, "--seed", "1")
                code, out, err = _run(argv, "u\nq\n")
                self.assertEqual(code, 1, err)
                self.assertNotIn("undo only works in play", err)
                self.assertIn("undo is not available in a match", out)
                self.assertIn("stopped after 0 of 1 games", out)


if __name__ == "__main__":
    unittest.main()
