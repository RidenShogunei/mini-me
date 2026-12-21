"""The extra check must only see the final original reply."""

import tempfile
import unittest
from pathlib import Path

from mini_me.semantic.evidence import CHOICES, INSTRUCTION, recheck


class EvidenceTests(unittest.TestCase):
    def test_personal_only_and_preserve_rescue_status(self):
        rows = [dict(id=i, disposition=k, context=["前文数据"], history=[["问", "答"]],
                     target=[f"回复{i}", "下一句"], category="判断线索")
                for i, k in enumerate(["style", "judgment", "rescue", "low_quality", "judgment"])]

        class Fake:
            def ask(inner, prompts, suffixes, choices):
                self.assertEqual(prompts, [INSTRUCTION + f"回复{i} 下一句" for i in [1, 2, 4]])
                return [(CHOICES[0], .9), (CHOICES[0], .8), (CHOICES[1], .6)]

        with tempfile.TemporaryDirectory() as folder:
            result = recheck(rows, Fake(), Path(folder), lambda *_: None)
        self.assertEqual([r["id"] for r in result], [1, 2, 4])
        self.assertEqual([r["supported"] for r in result], [True, True, False])
        self.assertEqual(result[1]["source"], "rescue")
        self.assertNotIn("下一句", str(result))
        self.assertFalse(any(r["training_approved"] for r in result))
