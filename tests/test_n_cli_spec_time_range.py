"""#71: ``time:S`` refuses S of 0 or less, and ``inf``.

Decision (7 Dec 2026, JJ, round-5 review of #90): ``time:S`` must refuse
S of 0 or less, and ``inf``. Before, ``time:0``, ``time:-1`` and
``time:inf`` loaded and ran. Each is now one ``error: agent spec '...':
...`` line, exit 2, also under ``noisy:``. ``time:nan`` stays refused.
"""

import contextlib
import io
import random
import unittest
from unittest import mock

from n_in_a_row import agents, cli

BAD = (
    "time:0",
    "time:0.0",
    "time:-0",
    "time:-1",
    "time:-0.5",
    "time:inf",
    "time:+inf",
    "time:-inf",
    "time:infinity",
    "time:1e400",
    f"time:{'9' * 400}",
    "time:nan",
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


def _argvs(spec):
    return (
        ["play", "--opponent", spec],
        ["match", "--a", spec, "--b", "random", "--games", "1"],
        ["selfplay", "--agent", spec, "--games", "1"],
    )


class TestRefused(unittest.TestCase):
    def _assert_one_line(self, argv, named):
        code, _, err = _run(argv)
        self.assertEqual(code, 2, err)
        self.assertTrue(err.startswith(f"error: agent spec {named!r}: "), err)
        self.assertEqual(err.count("\n"), 1, err)

    def test_bad_s_names_the_spec(self):
        for spec in BAD:
            for argv in _argvs(spec):
                with self.subTest(spec=spec[:20], cmd=argv[0]):
                    self._assert_one_line(argv, spec)

    def test_bad_s_under_noisy_names_the_inner_spec(self):
        for inner in BAD:
            for argv in _argvs(f"noisy:0.1:{inner}"):
                with self.subTest(spec=inner[:20], cmd=argv[0]):
                    self._assert_one_line(argv, inner)

    def test_load_agent_raises_value_error(self):
        for spec in BAD:
            with self.subTest(spec=spec[:20]), self.assertRaises(ValueError):
                agents.load_agent(spec)


class TestAccepted(unittest.TestCase):
    def test_positive_finite_s_loads(self):
        for spec in ("time:0.05", "time:1e-9", "time:2", f"time:{'9' * 300}"):
            with self.subTest(spec=spec[:20]):
                agent = agents.load_agent(spec, random.Random(0))
                self.assertEqual(agent.name, "perfect")


if __name__ == "__main__":
    unittest.main()
