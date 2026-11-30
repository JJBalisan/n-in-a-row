"""#79: the README's release steps must bump ``n_in_a_row/__init__.py``.

``tests/test_n_version_dunder.py`` requires ``__version__`` to equal the
``[project] version`` in ``pyproject.toml``, so a release that bumps only
``pyproject.toml`` fails CI.
"""

import os
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestReleaseSteps(unittest.TestCase):
    def test_releasing_names_init(self):
        with open(os.path.join(_ROOT, "README.md"), encoding="utf-8") as fh:
            text = fh.read()
        start = text.index("## Releasing")
        end = text.find("\n## ", start + 1)
        section = text[start : end if end != -1 else None]
        self.assertIn("n_in_a_row/__init__.py", section)
        self.assertIn("__version__", section)


if __name__ == "__main__":
    unittest.main()
