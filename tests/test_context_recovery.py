"""Verify source chronology and partition boundaries with invented exchanges."""

import unittest
from mini_me.sft.recover import prior_wechat, eligible_suffix


class RecoveryTests(unittest.TestCase):
    def test_message_ids_and_text_must_both_match(self):
        def row(i, start, history):
            return dict(id=i, chat="one", event="topic", context_ids=[start], target_ids=[start+1],
                        context=[f"q{i}"], target=[f"a{i}"], history=history, tier="C")
        rows = [row(1, 1, []), row(2, 3, [["q1","a1"]]),
                row(3, 5, [["q1","a1"],["q2","a2"]]), row(4, 9, [["q3","a3"]])]
        result = prior_wechat(rows)
        self.assertEqual([p[0] for p in result["wechat:3"]], ["wechat:1","wechat:2"])
        self.assertEqual(result["wechat:4"], [])
        rows[-2]["history"][-1][0] = "mismatch"
        self.assertEqual(prior_wechat(rows)["wechat:3"], [])

    def test_stop_at_first_unavailable_exchange(self):
        chain = [(str(i),f"question {i}",f"answer {i}",{"ordinal":i}) for i in range(3)]
        entry = dict(ref="current", split="test")
        for assignments, text_splits, withheld in [({"1":"train"},{},set()),
                          ({},{"answer1":{"validation"}},set()), ({},{},{"1"})]:
            result = eligible_suffix(chain,entry,"actual",assignments,text_splits,withheld)
            self.assertEqual(result["evidence"], [{"ordinal":2}])
            self.assertEqual([m["role"] for m in result["prefix"]], ["user","assistant"])
        self.assertFalse(eligible_suffix(chain,entry,"answer 2",{},{},set())["prefix"])
