"""Check copied helper behavior in this repository."""

import os
import pathlib
import runpy
import tempfile
import unittest
import unittest.mock

ROOT = pathlib.Path(__file__).resolve().parents[1]


class HelperTest(unittest.TestCase):
    def test_version_ignores_caller_repository(self):
        version = runpy.run_path(str(ROOT / "n_in_a_row/version.py"))
        self.assertEqual(version["REPO_ROOT"], ROOT)
        with unittest.mock.patch.dict(os.environ, REPO_VERSION=""):
            clean = version["repo_version"]()
            self.assertNotEqual(clean, "unknown")
            os.environ["GIT_DIR"] = str(ROOT / "missing-repository")
            self.assertEqual(version["repo_version"](), clean)

    def test_reject_dot_only_fragment_name(self):
        helper = runpy.run_path(str(ROOT / "lib/changelog.py"))
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / "changes").mkdir()
            (root / "changes/..md").touch()
            with self.assertRaises(helper["ChangelogError"]):
                helper["fragments"](root)


if __name__ == "__main__":
    unittest.main()
