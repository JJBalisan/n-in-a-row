"""#73: policy weights record their board shape.

A policy trained on 3x4 must not play on 4x3 just because both boards have
12 cells. Weights saved without a shape (older files, such as the tracked
``examples/policy.npz``) keep the cell-count check only.
"""

import os
import sys
import tempfile
import unittest

_TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_TESTS))

from n_in_a_row import game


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


class TestPolicyShape(unittest.TestCase):
    def setUp(self):
        _require_numpy(self)
        from n_in_a_row.harness import trainer  # noqa: PLC0415

        self.trainer = trainer

    def _trained_3x4(self):
        return self.trainer.distil(
            3, 4, 3, walks=5, depth=2, hidden=4, epochs=1
        )

    def test_distil_records_shape(self):
        self.assertEqual(self._trained_3x4().shape, (3, 4, 3))

    def test_shape_survives_save_and_load(self):
        policy = self._trained_3x4()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.npz")
            policy.save(path)
            back = self.trainer.Policy.load(path)
        self.assertEqual(back.shape, (3, 4, 3))

    def test_wrong_shape_same_cells_raises(self):
        agent = self.trainer.PolicyAgent(self._trained_3x4())
        agent.select(game.Board(3, 4, 3))  # The board it was trained on.
        for rows, cols, k in [(4, 3, 3), (3, 4, 4)]:
            with self.subTest(rows=rows, cols=cols, k=k):
                with self.assertRaisesRegex(ValueError, "3x4"):
                    agent.select(game.Board(rows, cols, k))

    def test_weights_without_shape_keep_cell_check(self):
        import numpy as np  # noqa: PLC0415

        policy = self.trainer.Policy(36, 4, 12, np.random.default_rng(0))
        self.assertIsNone(policy.shape)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.npz")
            np.savez(
                path, W1=policy.W1, b1=policy.b1, W2=policy.W2, b2=policy.b2
            )
            back = self.trainer.Policy.load(path)
        self.assertIsNone(back.shape)
        agent = self.trainer.PolicyAgent(back)
        agent.select(game.Board(4, 3, 3))  # Same cells, no shape: allowed.
        with self.assertRaisesRegex(ValueError, "cells"):
            agent.select(game.Board(4, 4, 3))


if __name__ == "__main__":
    unittest.main()
