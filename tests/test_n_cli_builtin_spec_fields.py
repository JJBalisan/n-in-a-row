"""#71: a built-in spec's bad numeric field names the spec.

Decision (7 Dec 2026, JJ): `negamax:abc` and `time:abc`, and any other
built-in spec with a bad numeric field, give one `error: agent spec
'...': ...` line naming the spec and exit 2, like the zoo specs. Before,
they printed `invalid literal for int() with base 10: 'abc'` or `could
not convert string to float: 'abc'`, and `negamax:0` printed
`max_depth must be at least 1, got 0`, none naming the spec;
`time:nan` loaded and ran.
"""

import contextlib
import io
import random
import unittest
from unittest import mock

from n_in_a_row import agents, cli

BAD = (
    "negamax:abc",
    "negamax",
    "negamax:",
    "negamax:2.5",
    "negamax:nan",
    "negamax:0",
    "negamax:-1",
    "time:abc",
    "time",
    "time:",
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


class TestBadBuiltinFields(unittest.TestCase):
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
                    self.assertNotIn("invalid literal", err)
                    self.assertNotIn("could not convert", err)

    def test_nested_bad_field_names_the_inner_spec(self):
        for inner in ("negamax:abc", "time:abc"):
            with self.subTest(inner=inner):
                code, _, err = _run(
                    ["match", "--a", f"noisy:0.1:{inner}", "--b", "random"]
                )
                self.assertEqual(code, 2, err)
                self.assertTrue(
                    err.startswith(f"error: agent spec {inner!r}: "), err
                )

    def test_load_agent_raises_value_error(self):
        for spec in BAD:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                agents.load_agent(spec)


class TestGoodBuiltinFieldsUnchanged(unittest.TestCase):
    def test_valid_specs_still_load(self):
        for spec, name in (
            ("negamax:1", "negamax:1"),
            ("negamax:6", "negamax:6"),
            ("negamax: 3", "negamax:3"),
            ("time:0.5", "perfect"),
            ("time:2", "perfect"),
            ("noisy:0.5:negamax:2", "noisy:0.5:negamax:2"),
        ):
            with self.subTest(spec=spec):
                agent = agents.load_agent(spec, random.Random(0))
                self.assertEqual(agent.name, name)

    def test_valid_specs_still_run(self):
        for spec in ("negamax:2", "time:0.05"):
            with self.subTest(spec=spec):
                argv = ["match", "--a", spec, "--b", "random", "--games", "2"]
                code, out, err = _run([*argv, "--seed", "1"])
                self.assertEqual(code, 0, err)
                self.assertIn("over 2 games", out)


if __name__ == "__main__":
    unittest.main()
