"""#71: stealth:'s THRESHOLD refuses inf and over-large values.

Decision (7 Dec 2026, JJ, round-6 review of #90): Stealth's THRESHOLD
refuses inf and over-large values, as time:inf is refused. On f2d2aa8
`stealth:1:inf:0.1`, `stealth:1:-inf:0.1`, `stealth:1:1e400:0.1` (a float
that overflows to inf) and `stealth:1:1e300:0.1` loaded and ran. A
monitor's suspicion is a gap between two scores from -WIN to WIN, so it
is never above 2 * WIN (2000000): THRESHOLD must be from -2000000 to
2000000.
"""

import contextlib
import io
import random
import unittest
from unittest import mock

from n_in_a_row import agents, cli, search

BAD = (
    "inf",
    "-inf",
    "+inf",
    "infinity",
    "1e400",
    "1e300",
    "2000001",
    "-2000001",
)
GOOD = ("2000000", "-2000000", "2e6", "100", "0", "-1", "0.5")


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


class TestRefused(unittest.TestCase):
    def test_limit_is_the_largest_gap(self):
        self.assertEqual(agents.MAX_SPEC_THRESHOLD, 2 * search.WIN)
        self.assertEqual(agents.MAX_SPEC_THRESHOLD, 2_000_000)

    def test_out_of_range_is_one_line(self):
        for text in BAD:
            spec = f"stealth:1:{text}:0.1"
            want = (
                f"error: agent spec {spec!r}: THRESHOLD must be a number"
                f" from -2000000 to 2000000, not {text!r}\n"
            )
            for argv in (
                ["play", "--opponent", spec],
                ["match", "--a", spec, "--b", "random", "--games", "1"],
                ["selfplay", "--agent", spec, "--games", "1"],
            ):
                with self.subTest(spec=spec, cmd=argv[0]):
                    code, _, err = _run(argv)
                    self.assertEqual(code, 2, err)
                    self.assertEqual(err, want)

    def test_nested_names_the_inner_spec(self):
        for outer in ("noisy:0.1:", "saboteur:0.1:"):
            inner = "stealth:1:inf:0.1"
            with self.subTest(outer=outer):
                code, _, err = _run(
                    ["match", "--a", outer + inner, "--b", "random"]
                )
                self.assertEqual(code, 2, err)
                self.assertTrue(
                    err.startswith(f"error: agent spec {inner!r}: "), err
                )

    def test_load_agent_raises_value_error(self):
        for text in BAD:
            with self.subTest(text=text), self.assertRaises(ValueError):
                agents.load_agent(f"stealth:1:{text}:0.1")


class TestAccepted(unittest.TestCase):
    def test_in_range_loads(self):
        for text in GOOD:
            with self.subTest(text=text):
                agent = agents.load_agent(
                    f"stealth:1:{text}:0.1", random.Random(0)
                )
                self.assertEqual(agent.threshold, float(text))

    def test_the_limit_plays(self):
        spec = "stealth:1:2000000:0.5"
        argv = ["match", "--a", spec, "--b", "random", "--games", "2"]
        code, out, err = _run([*argv, "--seed", "1"])
        self.assertEqual(code, 0, err)
        self.assertIn("over 2 games", out)


if __name__ == "__main__":
    unittest.main()
