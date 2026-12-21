"""End-to-end CLI checks on synthetic records."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CommandTests(unittest.TestCase):
    def command(self, *args):
        return subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "mini_me.clean", *args],
                              capture_output=True, encoding="utf8")

    def test_two_sources_repeat_and_changed_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wx, gpt = root / "incoming.txt", root / "conversations.json"
            wx.write_text("消息数：2\n[2025-09-10 10:00] 甲：带书吗\n"
                          "[2025-09-10 10:01] 我：好", encoding="utf8")
            gpt.write_text(json.dumps({"id": "example", "current_node": "b", "mapping": {
                "a": {"parent": None, "message": {"author": {"role": "assistant"},
                      "content": {"content_type": "text", "parts": ["哪个颜色"]}}},
                "b": {"parent": "a", "message": {"author": {"role": "user"},
                      "content": {"content_type": "text", "parts": ["米白色"]}}}}}), encoding="utf8")
            args = ["--wechat", wx, "--chatgpt", gpt, "--out", root / "snap"]
            first = self.command(*args)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(first.stdout)["counts"]["review"], 2)
            for value in ("带书", "米白色", str(root)):
                self.assertNotIn(value, first.stdout + first.stderr)
            self.assertEqual(self.command(*args).stdout, first.stdout)
            self.assertNotEqual(self.command(*args, "--history", "1").returncode, 0)

    def test_error_never_prints_source_or_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sensitive-name.json"
            source.write_text("sensitive-content", encoding="utf8")
            result = self.command("--chatgpt", source, "--out", Path(tmp) / "snap")
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("sensitive", result.stdout + result.stderr)
            self.assertFalse((Path(tmp) / "snap").exists())
