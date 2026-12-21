"""Preserve the reviewed behavior of the copied release helpers."""

import pathlib
import runpy
import subprocess
import tempfile
import unittest
import unittest.mock

ROOT = pathlib.Path(__file__).resolve().parents[1]


class SharedHelperTest(unittest.TestCase):
    def test_decode_malformed_git_output(self):
        helper = runpy.run_path(str(ROOT / 'n_in_a_row/version.py'))
        self.assertEqual(helper['REPO_ROOT'], ROOT)
        for operation in ('describe', 'status'):
            with unittest.mock.patch.object(subprocess, 'run') as run:
                run.return_value.returncode = 0
                helper['run_git'](operation)
                self.assertEqual(run.call_args.kwargs.get('encoding'), 'utf-8')
                self.assertEqual(run.call_args.kwargs.get('errors'), 'replace')

    def test_ignore_backups_but_check_markdown(self):
        helper = runpy.run_path(str(ROOT / 'lib/changelog.py'))
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            subprocess.run(  # noqa: S603 - isolated local repository
                ['git', 'init', '-q', folder],  # noqa: S607
                check=True,
            )
            (root / '.gitignore').write_text('*~\n*.md\n', encoding='utf-8')
            changes = root / 'changes'
            changes.mkdir()
            (changes / 'backup.md~').touch()
            real = changes / '.42-real.md'
            real.touch()
            self.assertEqual(helper['fragments'](root), [real])
            (changes / '..md').touch()
            with self.assertRaises(helper['ChangelogError']):
                helper['fragments'](root)


if __name__ == '__main__':
    unittest.main()
