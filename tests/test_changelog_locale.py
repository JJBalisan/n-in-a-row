"""lib/changelog.py reads and writes UTF-8 whatever the locale.

dev-toolchain#116: before v2.6.2 every read followed the locale, so under
an ASCII or cp1252 locale a fragment holding a non-ASCII character made
`check` fail with a Unicode error. This runs the repo's copy in a scratch
repository under an ASCII locale.

Stdlib only:  python3 -m unittest discover -s tests
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

CHANGELOG = """# Changelog

Intro ← with a non-ASCII arrow.

## [Unreleased]

## [1.0.0] - 2026-09-01

- First release.

[Unreleased]: https://github.com/o/r/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/o/r/releases/tag/v1.0.0
"""

FRAGMENT = "### Fixed\n\n- A fix ← with an arrow (#5).\n"


def ascii_env() -> dict:
    """An environment whose locale encoding is ASCII, as cp1252 would be."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LC_", "LANG", "PYTHON"))
    }
    # Without these two, Python coerces the C locale to UTF-8.
    env.update(LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    return env


class TestChangelogLocale(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = pathlib.Path(tmp.name)
        (self.repo / "lib").mkdir()
        shutil.copy(ROOT / "lib" / "changelog.py", self.repo / "lib")
        (self.repo / "changes").mkdir()
        (self.repo / "changes" / "README.md").write_bytes(b"Fragments.\n")
        (self.repo / "CHANGELOG.md").write_bytes(CHANGELOG.encode())
        (self.repo / "changes" / "5-fix.md").write_bytes(FRAGMENT.encode())

    def run_ascii(self, *args: str) -> subprocess.CompletedProcess:
        script = str(self.repo / "lib" / "changelog.py")
        return subprocess.run(  # noqa: S603 (our own script)
            [sys.executable, "-B", script, *args],
            capture_output=True,
            env=ascii_env(),
            check=False,
        )

    def test_the_ascii_env_really_is_ascii(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import locale; print(locale.getpreferredencoding(False))",
            ],
            capture_output=True,
            text=True,
            env=ascii_env(),
            check=True,
        )
        self.assertNotIn("utf", proc.stdout.lower())

    def test_check_reads_a_non_ascii_fragment(self):
        proc = self.run_ascii("check")
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())

    def test_show_prints_a_non_ascii_fragment(self):
        proc = self.run_ascii("show")
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        self.assertIn("←".encode(), proc.stdout)


if __name__ == "__main__":
    unittest.main()
