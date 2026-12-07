"""#71: an error from a `module:attribute` spec's own code names the spec.

A ValueError or ImportError raised by the spec's factory, or while its
module is imported, is reported as a usage error (one `error: ...` line,
exit 2). Without the spec in it, `error: bad config` did not say which
agent failed, so the line now reads `error: agent spec 'myagent:make':
bad config`. A spec whose module does not exist keeps its message.
"""

import contextlib
import io
import os
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from n_in_a_row import agents, cli

_MODULES = {
    # A factory that raises ValueError, one that raises ImportError, and
    # an agent class whose constructor raises ValueError.
    "spec_err_factory": """
        def make():
            raise ValueError("bad config")

        def needs_dep():
            import spec_err_no_such_dep  # noqa: F401

        from n_in_a_row.agents import Agent

        class Picky(Agent):
            def __init__(self):
                raise ValueError("picky refused")

            def select(self, board):
                return 0
        """,
    # A module that raises ValueError when imported.
    "spec_err_import_value": """
        raise ValueError("bad module setting")
        """,
    # A module that imports a dependency that is not installed.
    "spec_err_import_dep": """
        import spec_err_missing_dep  # noqa: F401
        """,
}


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


class TestSpecErrorsNameTheSpec(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, source in _MODULES.items():
            path = os.path.join(tmp.name, name + ".py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(textwrap.dedent(source))
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        for name in _MODULES:
            self.addCleanup(sys.modules.pop, name, None)

    def _assert_line(self, spec, message):
        expected = f"error: agent spec {spec!r}: {message}\n"
        for argv in (
            ["play", "--opponent", spec],
            ["match", "--a", spec, "--b", "random", "--games", "1"],
            ["selfplay", "--agent", spec, "--games", "1"],
        ):
            with self.subTest(argv=argv):
                sys.modules.pop(spec.partition(":")[0], None)
                self.assertEqual(_run(argv), (2, expected))

    def test_factory_raises_value_error(self):
        self._assert_line("spec_err_factory:make", "bad config")

    def test_factory_raises_import_error(self):
        self._assert_line(
            "spec_err_factory:needs_dep",
            "No module named 'spec_err_no_such_dep'",
        )

    def test_agent_class_raises_value_error(self):
        self._assert_line("spec_err_factory:Picky", "picky refused")

    def test_module_raises_value_error_on_import(self):
        self._assert_line("spec_err_import_value:agent", "bad module setting")

    def test_module_imports_a_missing_dependency(self):
        self._assert_line(
            "spec_err_import_dep:agent",
            "No module named 'spec_err_missing_dep'",
        )

    def test_load_agent_keeps_the_error_kinds(self):
        with self.assertRaises(ValueError):
            agents.load_agent("spec_err_factory:make")
        with self.assertRaises(ImportError):
            agents.load_agent("spec_err_factory:needs_dep")

    def test_a_missing_spec_module_is_unchanged(self):
        code, err = _run(["play", "--opponent", "spec_err_absent_mod:agent"])
        self.assertEqual(
            (code, err), (2, "error: No module named 'spec_err_absent_mod'\n")
        )


if __name__ == "__main__":
    unittest.main()
