"""Synthetic offline tests for the WeClone client and semantic handoff."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_me.clean.pipeline import _digest
from mini_me.semantic.classify import decision, LocalGPU
from mini_me.semantic.score import load_pairs, _batch


class InferenceTests(unittest.TestCase):
    def test_reject_invalid_scores(self):
        self.assertEqual(decision([0, 100, 50], "123")[0], "2")
        for logits in ([0, 1], [0, float("nan"), 1], [0, 1, float("inf")]):
            with self.assertRaises(ValueError):
                decision(logits, "123")

    def test_child_process_never_inherits_another_interpreters_stdlib(self):
        inherited = {"PYTHONHOME": "another", "PYTHONPATH": "another", "USE_TORCH": "0"}
        with patch("mini_me.semantic.classify.os.environ", inherited):
            with patch("mini_me.semantic.classify.subprocess.Popen") as popen:
                LocalGPU("python", "local")
                env = popen.call_args.kwargs["env"]
        self.assertFalse({"PYTHONHOME", "PYTHONPATH", "USE_TORCH"}.intersection(env))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_reuse_requires_identical_prompts_and_checked_ids(self):
        class Synthetic:
            calls = 0

            def ask(self, prompts, suffix, options):
                self.calls += 1
                return [(options[0], .9)] * len(prompts)

        gpu = Synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)

            def ask(value, ids=(1,)):
                return _batch(path, "judge", [value], ["结果"], "12345", list(ids), gpu)

            first = ask("测试一")
            self.assertEqual(first, ask("测试一"))
            cache, = path.glob("*.json")
            self.assertNotIn("测试一", cache.read_text("utf8"))
            cache.write_text('[[2,"1",0.9]]', encoding="utf8")
            with self.assertRaises(ValueError):
                ask("测试一")
            self.assertEqual(gpu.calls, 1)
            ask("测试二")
            self.assertEqual(gpu.calls, 2)
            with self.assertRaises(ValueError):
                ask("测试二", (1, 1))

    def test_inputs_must_match_recorded_hash_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "prepared"
            p.mkdir()
            data = p / "pairs.jsonl"
            data.write_text('{"id":1}\n', encoding="utf8")
            meta = dict(counts={"submitted": 1}, sha256=_digest(data))
            (p / "report.json").write_text(json.dumps(meta), encoding="utf8")
            self.assertEqual(load_pairs(root), [{"id": 1}])
            data.write_text('{"id":2}\n', encoding="utf8")
            with self.assertRaises(ValueError):
                load_pairs(root)


class SemanticResultTests(unittest.TestCase):
    def test_verify_cannot_see_first_label_score_or_future(self):
        from mini_me.semantic.score import categorize

        class Scripted:
            def ask(inner, prompts, suffix, choices):
                self.assertNotIn("未来结论", prompts[0])
                self.assertNotIn("错误提示", prompts[0])
                self.assertNotIn("最早一轮", prompts[0])
                self.assertTrue(prompts[0].endswith("对方：问题\n本人：先试一遍 不行再换"))
                self.assertIn("上一轮", prompts[0])
                return [("选择" if "选择" in choices else "分析", .9)]

        row = dict(id=7, score=2, context=["问题"], target=["先试一遍", "不行再换"],
                   history=[["最早一轮", "早"], ["之前", "嗯"], ["上一轮", "好"]],
                   note="错误提示", future="未来结论")
        with tempfile.TemporaryDirectory() as tmp:
            labeled = categorize([row], Scripted(), Path(tmp), lambda *_: None)
            self.assertEqual(labeled[0]["category"], "D")
            reviewed = categorize(labeled, Scripted(), Path(tmp), lambda *_: None, verify=True)
            self.assertEqual(reviewed[0]["verification"], "有")
            self.assertEqual(reviewed[0]["target"], row["target"])

    def test_low_quality_is_also_checked_and_everything_stays_unapproved(self):
        from mini_me.semantic.classify import LABELS
        from mini_me.semantic.run import metrics, resolve
        specs = [(2, "A", "无"), (4, "C", "有"), (1, "C", "有"),
                 (2, "H", "无"), (1, "A", "无"), (5, "F", "无")]
        original = [dict(id=i, score=n, passed=n >= 2, tier="C", chat="x", event=str(i),
                         target=["短答"]) for i, (n, _, _) in enumerate(specs)]
        reviewed = [dict(row, category=code, label=LABELS[code], verification=flag)
                    for row, (_, code, flag) in zip(original, specs)]
        rows = resolve(original, reviewed)
        self.assertEqual([row["disposition"] for row in rows],
                         ["style", "judgment", "rescue", "off_topic", "low_quality", "uncertain"])
        self.assertFalse(any(row["training_approved"] for row in rows))
        counts = metrics(rows)
        self.assertEqual((counts["submitted"], counts["passed"], counts["retained"]), (6, 4, 2))
        self.assertEqual(counts["short"], 2)
        self.assertEqual(sum(counts["disposition"].values()), len(specs))
        with self.assertRaises(ValueError):
            resolve(original, reviewed[:-1])
        with self.assertRaises(ValueError):
            resolve(original, reviewed[::-1])
        with self.assertRaises(ValueError):
            resolve(original, reviewed[:-1] + [dict(reviewed[-1], target=["改写后的回复"])])
