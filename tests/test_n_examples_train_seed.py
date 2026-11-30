"""#68: examples/train_policy.py must seed its opponent from --seed.

Two training runs with the same seed against the random opponent have to
produce the same weights. Trains a few games only; nothing is written to
``examples/policy.npz``.
"""

import contextlib
import io
import os
import sys
import unittest

_TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_TESTS))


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


class TestTrainSeed(unittest.TestCase):
    def setUp(self):
        _require_numpy(self)

    def _train(self):
        from examples import train_policy  # noqa: PLC0415

        with contextlib.redirect_stdout(io.StringIO()):
            return train_policy.train(
                40,
                "random",
                3,
                3,
                3,
                hidden=8,
                lr=0.1,
                batch=8,
                seed=11,
                augment=False,
            )

    def test_same_seed_same_weights(self):
        import numpy as np  # noqa: PLC0415

        first = self._train()
        for _ in range(3):
            again = self._train()
            np.testing.assert_array_equal(first.W1, again.W1)
            np.testing.assert_array_equal(first.W2, again.W2)


if __name__ == "__main__":
    unittest.main()
