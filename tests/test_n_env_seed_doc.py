"""#67: TicTacToeEnv's ``seed`` seeds only ``env.rng``, and says so.

Decision (JJ, 30 Nov 2026), option (a): no behaviour change; the docstring
says that ``seed`` seeds only ``env.rng`` and that callers seed the
opponent themselves.
"""

import os
import unittest


def _require_numpy(test):
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        if os.environ.get("CI"):
            test.fail(
                "numpy is not installed but CI is set; "
                "install the test extra: pip install -e '.[test]'"
            )
        test.skipTest("numpy not installed (set CI=1 to make this a failure)")


class TestSeedDoc(unittest.TestCase):
    def setUp(self):
        _require_numpy(self)
        from n_in_a_row import env as rl_env  # noqa: PLC0415

        self.env = rl_env

    def test_seed_seeds_env_rng(self):
        a = self.env.TicTacToeEnv(3, seed=5).rng.random()
        b = self.env.TicTacToeEnv(3, seed=5).rng.random()
        self.assertEqual(a, b)

    def test_docstring_says_opponent_is_not_seeded(self):
        doc = " ".join(self.env.TicTacToeEnv.__init__.__doc__.split())
        self.assertIn("only ``env.rng``", doc)
        self.assertIn("seed the opponent", doc)


if __name__ == "__main__":
    unittest.main()
