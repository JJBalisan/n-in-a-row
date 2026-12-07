"""#71: a huge whole number in a spec field gives the one-line error.

Decision (7 Dec 2026, JJ, round-5 review of #90): a huge whole number in
a spec field (``negamax:`` with 400 digits) gives the one-line error, not
an OverflowError traceback. On a6630b1 ``negamax:<400 nines>`` and
``stealth:<400 nines>:0:0.1`` ended with ``OverflowError: int too large
to convert to float``, exit 1 (on main, f75c4a1, ``negamax:<400 nines>``
ran).

Decision (7 Dec 2026, JJ, round-6 review of #90): such a depth is
refused, not accepted; any depth over a stated limit is. f2d2aa8 took
``negamax:<400 nines>`` and ran it, and this file asserted that
(``TestAccepted``); those assertions now expect the refusal. A D or DEPTH
is a whole number from 1 to ``agents.MAX_SPEC_DEPTH`` (1000).
"""

import contextlib
import io
import random
import sys
import unittest
from unittest import mock

from n_in_a_row import agents, cli

HUGE = "9" * 400
# Longer than Python's limit on reading a whole number from text. Python
# versions without that limit (3.9.6, macOS's /usr/bin/python3) have no
# sys.get_int_max_str_digits; 4300 is the limit's default where it exists.
_max_str_digits = getattr(sys, "get_int_max_str_digits", lambda: 4300)()
TOO_LONG = "9" * (max(_max_str_digits, 4300) + 1)

BAD = (
    f"negamax:{HUGE}",
    f"stealth:{HUGE}:0:0.1",
    "negamax:1001",
    "stealth:1001:0:0.1",
    f"negamax:-{TOO_LONG}",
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


class TestLimit(unittest.TestCase):
    def test_over_the_limit_states_it(self):
        for spec, field, text in (
            (f"negamax:{HUGE}", "D", HUGE),
            ("negamax:1001", "D", "1001"),
            (f"negamax:{TOO_LONG}", "D", TOO_LONG),
            (f"negamax:-{TOO_LONG}", "D", f"-{TOO_LONG}"),
            (f"stealth:{HUGE}:0:0.1", "DEPTH", HUGE),
            ("stealth:1001:0:0.1", "DEPTH", "1001"),
        ):
            with self.subTest(spec=spec[:30]):
                code, _, err = _run(["match", "--a", spec, "--b", "random"])
                self.assertEqual(code, 2, err[:200])
                self.assertEqual(
                    err,
                    f"error: agent spec {spec!r}: {field} must be a whole"
                    f" number from 1 to 1000, not {text!r}\n",
                )

    def test_nested_names_the_inner_spec(self):
        inner = f"negamax:{HUGE}"
        code, _, err = _run(
            ["match", "--a", f"noisy:0.1:{inner}", "--b", "random"]
        )
        self.assertEqual(code, 2, err[:200])
        self.assertTrue(
            err.startswith(f"error: agent spec {inner!r}: "), err[:200]
        )

    def test_the_limit_itself_loads(self):
        self.assertEqual(agents.MAX_SPEC_DEPTH, 1000)
        for spec in ("negamax:1000", "negamax:01000", "stealth:1000:0:0.1"):
            with self.subTest(spec=spec):
                agents.load_agent(spec, random.Random(0))

    def test_leading_zeros_are_read(self):
        agent = agents.load_agent("negamax:" + "0" * 5000 + "3")
        self.assertEqual(agent.engine.max_depth, 3)


if __name__ == "__main__":
    unittest.main()
