"""Release ordering follows numeric versions, not heading order."""

import pathlib
import runpy
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HELPER = ROOT / 'lib/changelog.py'


class ReleaseOrderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.log = self.root / 'CHANGELOG.md'
        self.note = self.root / 'changes/42-fix.md'
        self.note.parent.mkdir()
        self.note.write_text('### Fixed\n\n- Example.\n', encoding='utf-8')
        self.helper = runpy.run_path(str(HELPER))
        self.write_versions('2.9.9', '2.10.0', '1.99.99')

    def write_versions(self, *versions):
        sections = ''.join(f'## [{v}] - 2026-01-01\n\n' for v in versions)
        self.log.write_text(
            '## [Unreleased]\n\n'
            + sections
            + '[Unreleased]: https://github.com/o/r/commits/main\n',
            encoding='utf-8',
        )

    def release(self, version):
        self.helper['release'](self.root, version, '2026-12-21')

    def test_older_release_leaves_everything_untouched(self):
        before = self.log.read_bytes(), self.note.read_bytes()
        with self.assertRaises(self.helper['ChangelogError']):
            self.release('2.9.10')
        self.assertEqual(
            before, (self.log.read_bytes(), self.note.read_bytes())
        )

    def test_compare_from_highest_version(self):
        self.release('2.10.1')
        self.assertIn(
            '/compare/v2.10.0...v2.10.1', self.log.read_text(encoding='utf-8')
        )

    def test_separate_maintenance_changelog(self):
        self.write_versions('2.9.9')
        self.release('2.9.10')
        self.assertIn(
            '/compare/v2.9.9...v2.9.10', self.log.read_text(encoding='utf-8')
        )


if __name__ == '__main__':
    unittest.main()
