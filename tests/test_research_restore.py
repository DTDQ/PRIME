"""Verify archive restoration cannot clobber files or escape the checkout."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location('restore_research_code', Path(__file__).resolve().parents[1] / 'scripts/restore_research_code.py')
restore_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore_module)


class ResearchRestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'research/workflows/example/run.py'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('print("archived")\n')
        self.destination = self.root / 'outputs/example/code/run.py'
        self.entry = {'workflow': 'example', 'source': 'research/workflows/example/run.py',
                      'destination': 'outputs/example/code/run.py',
                      'sha256': hashlib.sha256(self.source.read_bytes()).hexdigest()}
        self.save_manifest([self.entry])

    def save_manifest(self, files):
        (self.root / 'research/manifest.json').write_text(json.dumps({'workflows': ['example'], 'files': files}))

    def test_restore_and_repeat_preserve_identical_content(self):
        self.assertEqual(restore_module.restore(self.root, None)['new_files'], 1)
        self.assertEqual(self.destination.read_bytes(), self.source.read_bytes())
        self.assertEqual(restore_module.restore(self.root, None)['unchanged_files'], 1)

    def test_preflight_conflict_leaves_all_destinations_untouched(self):
        conflict = self.destination.with_name('existing.py')
        conflict.parent.mkdir(parents=True)
        conflict.write_text('local changes')
        self.save_manifest([self.entry, {**self.entry, 'destination': 'outputs/example/code/existing.py'}])
        with self.assertRaises(FileExistsError):
            restore_module.restore(self.root, None)
        self.assertFalse(self.destination.exists())
        self.assertEqual(conflict.read_text(), 'local changes')

    def test_dry_run_creates_nothing(self):
        self.assertEqual(restore_module.restore(self.root, None, True)['new_files'], 1)
        self.assertFalse((self.root / 'outputs').exists())

    def test_modified_archive_is_rejected(self):
        self.source.write_text('changed')
        with self.assertRaises(ValueError):
            restore_module.restore(self.root, None)
        self.assertFalse(self.destination.exists())

    def test_path_traversal_is_rejected(self):
        self.save_manifest([{**self.entry, 'destination': 'outputs/../../outside.py'}])
        with self.assertRaises(ValueError):
            restore_module.restore(self.root, None)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            (self.root / 'outputs').symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                restore_module.restore(self.root, None)
            self.assertFalse((Path(outside) / 'example').exists())


if __name__ == '__main__':
    unittest.main()
