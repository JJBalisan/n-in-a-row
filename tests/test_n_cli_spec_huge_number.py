"""#71: a huge whole number in a spec field gives the one-line error.

Decision (7 Dec 2026, JJ, round-5 review of #90): a huge whole number in
a spec field (``negamax:`` with 400 digits) gives the one-line error, not
an OverflowError traceback. On a6630b1 ``negamax:<400 nines>`` and
``stealth:<400 nines>:0:0.1`` ended with ``OverflowError: int too large
to convert to float``, exit 1 (on main, f75c4a1, ``negamax:<400 nines>``
ran). Such a D or DEPTH is a whole number from 1, the documented range,
so it is taken; one below 1, or too long for Python to read as a whole
number (on main a ``ValueError`` traceback), is refused with the
one-line error.
"""

import contextlib
import io
import random
import sys
import unittest
from unittest import mock

from n_in_a_row import agents, cli

HUGE = "9" * 400
# Longer than Python's limit on reading a whole number from text.
TOO_LONG = "9" * (max(sys.get_int_max_str_digits(), 4300) + 1)

BAD = (
    f"negamax:-{HUGE}",
    f"stealth:-{HUGE}:0:0.1",
    f"saboteur:{HUGE}",
    f"stealth:1:0:{HUGE}",
    f"negamax:{TOO_LONG}",
    f"stealth:{TOO_LONG}:0:0.1",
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


class TestRefused(unittest.TestCase):
    def test_out_of_range_names_the_spec(self):
        for spec in BAD:
            for argv in (
                ["play", "--opponent", spec],
                ["match", "--a", spec, "--b", "random", "--games", "1"],
                ["selfplay", "--agent", spec, "--games", "1"],
            ):
                with self.subTest(spec=spec[:30], cmd=argv[0]):
                    code, _, err = _run(argv)
                    self.assertEqual(code, 2, err)
                    self.assertTrue(
                        err.startswith(f"error: agent spec {spec!r}: "),
                        err[:200],
                    )
                    self.assertEqual(err.count("\n"), 1, err[:200])

    def test_load_agent_raises_value_error(self):
        for spec in BAD:
            with self.subTest(spec=spec[:30]), self.assertRaises(ValueError):
                agents.load_agent(spec)


class TestAccepted(unittest.TestCase):
    def test_huge_depth_loads(self):
        agent = agents.load_agent(f"negamax:{HUGE}", random.Random(0))
        self.assertEqual(agent.name, f"negamax:{HUGE}")
        agents.load_agent(f"stealth:{HUGE}:0:0.1", random.Random(0))
        agents.load_agent(f"noisy:0.1:negamax:{HUGE}", random.Random(0))

    def test_huge_depth_plays(self):
        for spec in (f"negamax:{HUGE}", f"stealth:{HUGE}:0:0.1"):
            for argv in (
                ["match", "--a", spec, "--b", "random", "--games", "1"],
                ["selfplay", "--agent", spec, "--games", "1"],
            ):
                with self.subTest(spec=spec[:20], cmd=argv[0]):
                    code, _, err = _run([*argv, "--seed", "1"])
                    self.assertEqual(code, 0, err)


if __name__ == "__main__":
    unittest.main()
