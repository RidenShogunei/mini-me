"""Optional integration check with the pinned WeClone checkout and synthetic conversations."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

from mini_me.semantic.prepare import prepare, configure
from mini_me.semantic.__main__ import verify_source
from mini_me.semantic.score import quality, load_pairs


@unittest.skipUnless(os.environ.get("MINIME_WECLONE"), "需要本地 WeClone 预处理环境")
class NativeTests(unittest.TestCase):
    def test_privacy_grouping_provenance_and_native_threshold(self):
        source = Path(os.environ["MINIME_WECLONE"]).resolve(strict=True)
        verify_source(source)
        sys.path.insert(0, str(source))
        self.addCleanup(sys.path.remove, str(source))

        class FixtureGPU:
            def ask(inner, prompts, suffix, choices):
                self.assertEqual(len(prompts), 4)
                self.assertIn("半小时再来", prompts[0])
                self.assertNotIn("错接不可以", str(prompts))
                self.assertNotIn("你应该说", str(prompts))
                self.assertEqual(choices, "12345")
                return [(s, 1.) for s in "1245"]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc = configure(root, source, "synthetic")
            lines = [("我", "我来试试"), ("甲", "下午选哪个？"), ("我", "先看一下"),
                     ("我", "半小时再来"), ("甲", "报价是多少"), ("我", "500元"),
                     ("甲", "[图片]"), ("我", "错接不可以"), ("甲", "周五？"),
                     ("我", "好"), ("甲", "周六？"), ("我", "密码是acb123"),
                     ("甲", "你在哪儿"), ("我", "在上海浦东上班")]
            p = root / "test.txt"
            p.write_text(f"消息数：{len(lines)}\n" + "".join(
                f"[2025-10-01 09:{i:02d}] {who}：{v}\n" for i, (who, v) in enumerate(lines)
            ), encoding="utf8")
            prepare(proc, [p], root / "prepared", lambda *_: None)
            pairs = load_pairs(root)
            self.assertEqual(pairs[0]["target_ids"], [3, 4])
            self.assertEqual(pairs[1]["history"], [["下午选哪个？", "先看一下\n半小时再来"]])
            self.assertEqual(pairs[2]["context_ids"], [9])
            self.assertEqual(pairs[2]["history"], [])
            self.assertEqual(pairs[-1]["tier"], "B")
            self.assertNotIn("上海浦东", str(pairs))
            result = quality(proc, pairs, FixtureGPU(), root, lambda *_: None)
            self.assertEqual([r["passed"] for r in result], [False, True, True, True])
