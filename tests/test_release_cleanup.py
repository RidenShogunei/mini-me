"""The release check reads the index, never the developer's uncommitted edits."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECK = Path(".agents/skills/mini-me-release-cleanup/scripts/check.py")


class ReleaseCleanupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.run_command("git", "init", "--quiet")
        self.source = self.repo / "mini_me" / "示例 file.py"
        self.source.parent.mkdir()
        self.source.write_text("value = 1\n", encoding="utf8")
        self.run_command("git", "add", "--", "mini_me")

    def run_command(self, *args, check=True):
        return subprocess.run(args, cwd=self.repo, env=self.env, check=check, capture_output=True)

    def test_partial_staging_and_non_destructive_checks(self):
        command = (sys.executable, "-I", "-B", ROOT / CHECK, "--quick")
        self.source.write_text("broken(\n", encoding="utf8")
        self.run_command(*command)
        self.assertEqual(self.source.read_text(), "broken(\n")
        self.run_command("git", "add", "--", "mini_me")
        self.source.write_text("value = 2\n", encoding="utf8")
        result = self.run_command(*command, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"SyntaxError", result.stderr)
        self.assertEqual(self.source.read_text(), "value = 2\n")

    def test_forced_backup_is_rejected_by_hook(self):
        shutil.copy(ROOT / ".gitignore", self.repo)
        (self.repo / "saved.partial").write_text("synthetic", encoding="utf8")
        self.run_command("git", "add", "-f", "--", ".gitignore", "saved.partial")
        result = self.run_command("git", "-c", f"core.hooksPath={(ROOT / '.githooks').as_posix()}",
                                  "hook", "run", "pre-commit", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"saved.partial", result.stderr)
        self.assertTrue((self.repo / "saved.partial").exists())

    @unittest.skipUnless(importlib.util.find_spec("pylint") and importlib.util.find_spec("ruff"),
                         "requires requirements/quality.txt")
    def test_cycle_including_local_import_blocks_full_review(self):
        package = self.source.parent
        (package / "__init__.py").touch()
        (package / "a.py").write_text("def run():\n    from .b import other\n    return other()\n")
        (package / "b.py").write_text("from .a import run\ndef other():\n    return run()\n")
        self.run_command("git", "add", "--", "mini_me")
        result = self.run_command(sys.executable, "-I", "-B", ROOT / CHECK, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"import cycle", result.stderr)
