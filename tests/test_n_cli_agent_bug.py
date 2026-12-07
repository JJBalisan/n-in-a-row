"""A bug inside a user's own agent during a game is not a usage error.

#71 made main() print one `error: ...` line and exit 2 for a bad depth,
agent spec or board. The first fix caught every ValueError and ImportError
from the whole command, so a ValueError raised by a `module:attribute`
agent's select() mid-game also became a one-line error with exit 2, with
no traceback, and a match lost its totals. Only the setup phase is a usage
error: an error raised while a game is played propagates, as it did before
#71 (a traceback, exit 1).
"""

import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

from n_in_a_row import cli

_TESTS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_TESTS)
sys.path.insert(0, _TESTS)  # so load_agent can import fake_agent

_BUGGY = "fake_agent:BuggyMidGame"


def _main(argv, stdin=""):
    with (
        mock.patch.object(cli, "_color", return_value=False),
        mock.patch("sys.stdin", io.StringIO(stdin)),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        return cli.main(argv)


class TestAgentBugPropagates(unittest.TestCase):
    def test_match(self):
        with self.assertRaisesRegex(ValueError, "bug inside the agent"):
            _main(["match", "--a", _BUGGY, "--b", "random", "--games", "3"])

    def test_play(self):
        # The agent moves first; the human's reply from stdin brings it to
        # its second move, where it fails.
        with self.assertRaisesRegex(ValueError, "bug inside the agent"):
            _main(["play", "--opponent", _BUGGY, "--side", "O"], "c3\nc2\nc1\n")

    def test_selfplay(self):
        with self.assertRaisesRegex(ValueError, "bug inside the agent"):
            _main(["selfplay", "--agent", _BUGGY, "--games", "2"])

    def test_match_from_the_shell_gives_a_traceback(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [_ROOT, _TESTS] + [p for p in [env.get("PYTHONPATH")] if p]
        )
        proc = subprocess.run(  # noqa: S603 (our own interpreter)
            [
                sys.executable,
                "-m",
                "n_in_a_row",
                "match",
                "--a",
                _BUGGY,
                "--b",
                "random",
                "--games",
                "3",
            ],
            cwd=_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("Traceback", proc.stderr)
        self.assertIn("ValueError: bug inside the agent", proc.stderr)


if __name__ == "__main__":
    unittest.main()
