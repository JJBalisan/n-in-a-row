"""#71: a relative module path in a `module:attribute` spec is a usage error.

`importlib.import_module('.foo')` raises TypeError (a relative import
needs a package), which `load_agent` did not catch, so `match --a
.foo:bar` gave a traceback with exit 1. It is a malformed spec like the
others: one `error: ...` line naming the spec, exit 2. A TypeError raised
by a user's own module while it is imported is a bug in that module and
keeps its traceback.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from n_in_a_row import agents, cli


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(cli, "_color", return_value=False),
        mock.patch("sys.stdin", io.StringIO("")),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        code = cli.main(argv)
    return code, err.getvalue()


class TestRelativeSpec(unittest.TestCase):
    def test_relative_spec_is_one_line_error(self):
        for spec in (".foo:bar", "..foo:bar", ".:bar", "..pkg.mod:make"):
            for argv in (
                ["play", "--opponent", spec],
                ["match", "--a", spec, "--b", "random", "--games", "1"],
                ["selfplay", "--agent", spec, "--games", "1"],
            ):
                with self.subTest(argv=argv):
                    code, err = _run(argv)
                    self.assertEqual(code, 2)
                    self.assertTrue(
                        err.startswith(f"error: agent spec {spec!r}: "), err
                    )
                    self.assertIn("relative", err)
                    self.assertEqual(err.count("\n"), 1, err)

    def test_load_agent_raises_value_error(self):
        with self.assertRaises(ValueError):
            agents.load_agent(".foo:bar")

    def test_type_error_inside_a_users_module_keeps_its_traceback(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "spec_rel_buggy.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("raise TypeError('a bug in the module')\n")
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        self.addCleanup(sys.modules.pop, "spec_rel_buggy", None)
        with self.assertRaisesRegex(TypeError, "a bug in the module"):
            _run(["match", "--a", "spec_rel_buggy:x", "--b", "random"])


if __name__ == "__main__":
    unittest.main()
