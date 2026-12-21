"""Only synthetic partitions and anonymous token IDs appear in these tests."""

import unittest
from collections import Counter
from types import SimpleNamespace

from mini_me.sft.recipe import draw, resample


class RecipeTests(unittest.TestCase):
    def test_replace_minimum_and_repeat_at_most_once(self):
        kinds = ["judgment"] * 1197 + ["style"] * 796
        for percent, target in [(50, 996), (70, 1395)]:
            order = draw(kinds, percent)
            self.assertEqual(order, draw(kinds, percent))
            self.assertEqual(len(order), len(kinds))
            self.assertEqual(sum(kinds[i] == "judgment" for i in order), target)
            self.assertEqual(len(set(order)), len(kinds) - abs(1197 - target))
            self.assertEqual(max(Counter(order).values()), 2)
        self.assertNotEqual(draw(kinds, 50, seed=21), draw(kinds, 50))

    def test_mixed_partition_is_a_view_of_training_only(self):
        records = [SimpleNamespace(kind=k, ref=f"local:{i}")
                   for i, k in enumerate(["style"] * 3 + ["judgment"] * 2)]
        train = [{"labels": [-100, i, 0]} for i in range(5)]
        data = dict(train=train, validation=[{"labels": [999]}])
        mixed, detail = resample(data, records, 80)
        self.assertIs(data["validation"], mixed["validation"])
        self.assertTrue(all(x in train for x in mixed["train"]))
        self.assertEqual(data["train"], train)
        self.assertEqual(detail["supervised_tokens"], dict(judgment=8, style=2))
        self.assertEqual(detail["unique"], 3)
        self.assertEqual(draw([r.kind for r in records], 40), list(range(5)))
        for unsafe in [dict(data, test=[]), dict(data, train=train[:2])]:
            with self.assertRaises(ValueError):
                resample(unsafe, records, 70)

    def test_refuse_missing_kind_excess_oversampling_and_invalid_percent(self):
        for p in (-1, 0, 1, 50, 100, 101):
            with self.assertRaises(ValueError):
                draw(["style"] * 9 + ["judgment"], p)
        with self.assertRaises(ValueError):
            draw(["style"] * 2, 50)
