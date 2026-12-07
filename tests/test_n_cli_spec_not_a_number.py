"""#71: a depth field that is not a whole number says so.

Decision (7 Dec 2026, JJ, round-6 review of #90): `negamax:+-5` and
`negamax:²` should say the value is not a number, not "too many digits".
On f2d2aa8 both said `D has too many digits`: the check stripped every
leading sign and took `²` (a digit to `str.isdigit`, but not one `int`
reads) as a digit.
"""

import contextlib
import io
import unittest
from unittest import mock

from n_in_a_row import agents, cli

BAD = (
    ("negamax:+-5", "D"),
    ("negamax:-+5", "D"),
    ("negamax:²", "D"),
    ("negamax:1²", "D"),
    ("stealth:+-5:0:0.1", "DEPTH"),
    ("stealth:²:0:0.1", "DEPTH"),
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


class TestNotANumber(unittest.TestCase):
    def test_says_not_a_whole_number(self):
        for spec, field in BAD:
            text = spec.split(":")[1]
            want = (
                f"error: agent spec {spec!r}: {field} must be a whole"
                f" number, not {text!r}\n"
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

    def test_load_agent_message(self):
        for spec, field in BAD:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError) as cm:
                    agents.load_agent(spec)
                self.assertIn(
                    f"{field} must be a whole number", str(cm.exception)
                )
                self.assertNotIn("too many digits", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
