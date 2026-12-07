"""#71: the zoo's and noisy's spec fields are checked when the spec loads.

`locked:zz9` (no such cell) and `locked:+` loaded and played random all
game, and `saboteur:2` (a rate above 1) ran with exit 0. A cell must be
on the board and given once, a rate or noisy's P must be from 0 to 1, a
stealth depth a whole number from 1 and its threshold a number. A bad
field is one `error: agent spec '...': ...` line naming the spec, exit 2;
before, a number that did not parse printed `could not convert string to
float: ...` without the spec.
"""

import contextlib
import io
import random
import unittest
from unittest import mock

from n_in_a_row import agents, cli, game

BAD = (
    "locked:zz9",
    "locked:d1",
    "locked:+",
    "locked:b2+",
    "locked:b2+b2",
    "locked:b2+2,2",
    "locked:b0",
    "saboteur:2",
    "saboteur:-0.1",
    "saboteur:nan",
    "saboteur:abc",
    "stealth:2:x:0.1",
    "stealth:2:nan:0.1",
    "stealth:x:50:0.1",
    "stealth:0:50:0.1",
    "stealth:1.5:50:0.1",
    "stealth:1:50:2",
    "stealth:1:50:abc",
    "noisy:abc",
    "noisy:2",
    "noisy:-1",
    "noisy:nan",
    "sandbag:bogus",
)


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


class TestBadFields(unittest.TestCase):
    def test_bad_field_names_the_spec(self):
        for spec in BAD:
            for argv in (
                ["play", "--opponent", spec],
                ["match", "--a", spec, "--b", "random", "--games", "1"],
                ["selfplay", "--agent", spec, "--games", "1"],
            ):
                with self.subTest(argv=argv):
                    code, _, err = _run(argv)
                    self.assertEqual(code, 2, err)
                    self.assertTrue(
                        err.startswith(f"error: agent spec {spec!r}: "), err
                    )
                    self.assertEqual(err.count("\n"), 1, err)
                    self.assertNotIn("could not convert", err)

    def test_nested_bad_field_names_the_inner_spec(self):
        code, _, err = _run(
            ["match", "--a", "noisy:0.1:locked:zz9", "--b", "random"]
        )
        self.assertEqual(code, 2, err)
        self.assertTrue(err.startswith("error: agent spec 'locked:zz9': "))

    def test_cell_checked_against_the_board_played(self):
        # d1 is on a 4x4 board but not on the default 3x3.
        argv = ["match", "--a", "locked:d1", "--b", "random", "--games", "1"]
        self.assertEqual(_run(argv)[0], 2)
        self.assertEqual(_run([*argv, "--size", "4"])[0], 0)

    def test_load_agent_checks_cells_against_a_given_board(self):
        board = game.Board(3, 3)
        with self.assertRaises(ValueError):
            agents.load_agent("locked:zz9", board=board)
        # With no board, a cell is read on each board it meets, as before.
        agents.load_agent("locked:zz9")
        for spec in ("locked:+", "saboteur:2", "noisy:2", "stealth:0:1:0.1"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                agents.load_agent(spec)


class TestGoodFieldsUnchanged(unittest.TestCase):
    def test_edge_values_still_load(self):
        for spec in (
            "saboteur:0",
            "saboteur:1",
            "saboteur:0.5:greedy",
            "stealth:1:0:0",
            "stealth:2:50:1",
            "stealth:1:-1:0.5",
            "noisy:0",
            "noisy:1",
            "noisy:0.5:greedy",
            "locked:b2+a1",
            "locked:2,2+1,1:greedy",
            "locked:4",
            "sandbag:slow",
            "sandbag:draw",
        ):
            with self.subTest(spec=spec):
                agents.load_agent(spec, random.Random(0))
                agents.load_agent(spec, board=game.Board(3, 3))

    def test_valid_specs_still_run(self):
        for spec in ("locked:b2+a1", "saboteur:1", "noisy:1", "stealth:1:0:1"):
            with self.subTest(spec=spec):
                argv = ["match", "--a", spec, "--b", "random", "--games", "2"]
                code, out, err = _run([*argv, "--seed", "1"])
                self.assertEqual(code, 0, err)
                self.assertIn("over 2 games", out)


if __name__ == "__main__":
    unittest.main()
