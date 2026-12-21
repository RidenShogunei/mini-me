"""Only fabricated replies. The peer must not decide what is highlighted."""

import unittest

from mini_me.highlights import evidence, sample_view


class HighlightTests(unittest.TestCase):
    def test_include_limits_and_changed_choice_across_bubbles(self):
        self.assertIn("验证范围", evidence(["目前只确认能登录", "全部功能还没测试"]))
        self.assertIn("目标冲突", evidence(["如果加快了反而错误更多", "所以我选择慢一点"]))
        self.assertIn("条件选择", evidence(["如果费用超预算", "那我就换乘地铁"]))
        self.assertIn("判断依据", evidence(["因为单程就要三个小时", "所以我决定带本书"]))

    def test_weak_cues_and_routine_chat_are_not_decisions(self):
        for reply in ("我觉得还是这样吧", "明天十二点", "还是周三去吗", "好的", "买个8G的吧"):
            self.assertFalse(evidence([reply]))

    def test_preview_diversity_does_not_lose_the_pool(self):
        items = [dict(id="a", chat="1", signals=["判断依据"], score=8),
                 dict(id="b", chat="1", signals=["判断依据"], score=7),
                 dict(id="c", chat="2", signals=["条件选择"], score=6)]
        self.assertEqual([r["id"] for r in sample_view(items, 2)], ["a", "c"])
        self.assertEqual(len(items), 3)
        self.assertEqual(sample_view([], 2), [])
