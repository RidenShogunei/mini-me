import importlib.util
import unittest

from mini_me.memory.spoken_benchmark import CASES, run


@unittest.skipUnless(importlib.util.find_spec("jieba"), "Chinese text index")
class SpokenTests(unittest.TestCase):
    def test_spoken_acceptance_summary(self):
        questions = [question for question, _ in CASES]
        self.assertGreaterEqual(len(questions), 90)
        self.assertEqual(len(questions), len(set(questions)))
        summary = run()
        self.assertEqual(summary["题数"], len(CASES))
        self.assertEqual(summary["唯一题数"], len(set(questions)))
        for key in ("正确率", "误召回", "漏召回", "缺证", "错例"):
            self.assertIn(key, summary)
        self.assertEqual(summary["正确"] + len(summary["错例"]), summary["题数"])
        self.assertGreaterEqual(summary["缺证"], 0)
        self.assertEqual(summary["误召回"], 0)
        self.assertGreaterEqual(summary["正确率"], 0.95)
        self.assertGreaterEqual(summary["漏召回"], 0)

    def test_rewrite_scope_and_failure(self):
        from unittest.mock import Mock
        from mini_me.memory.query import plan
        from mini_me.memory.store import Card
        cards = [Card("a", "a", "home", "露营/装备", "天幕")]
        hints = dict(subject="本人", topic_hint="露营", attr_hint="装备", needs_memory=True)
        rewrite = Mock(return_value=hints)
        self.assertIsNone(plan("我哥哥露营要备点啥", cards, rewrite))
        rewrite.assert_not_called()
        self.assertEqual(plan("露营要备点啥", cards, rewrite), "露营/装备")
        for bad in ("oops", hints | {"subject": "其他"}, hints | {"attr_hint": "职业"}):
            rewrite.return_value = bad
            self.assertIsNone(plan("露营要备点啥", cards, rewrite))
        rewrite.side_effect = TimeoutError
        self.assertIsNone(plan("露营要备点啥", cards, rewrite))
        self.assertEqual(plan("露营带什么装备", cards, rewrite), "露营/装备")
