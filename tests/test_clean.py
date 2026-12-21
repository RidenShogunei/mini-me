"""Cleaning decisions and publication safety, using synthetic inputs only."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from mini_me.clean import Candidate, Message
from mini_me.clean.pipeline import decide, run


def pair(text, question="下午见？"):
    return Candidate("wechat", "c", "e", "text_export", (Message(1, "peer", question),),
                     (Message(2, "self", text),))


class DecisionTests(unittest.TestCase):
    def test_short_reply_is_eligible_for_review_only(self):
        self.assertEqual(decide(pair("嗯"), set()), ("review", "pending_review", None))

    def test_blocked_material_never_reaches_scorer(self):
        def judge(row):
            self.fail("scorer received restricted text")
        for text in ["转发消息：好的", "「这是引用」", "[聊天记录]", "https://example.invalid",
                     "验证码 １２３４５６", "sk-test-secret-value", "demo@example.invalid"]:
            for row in (pair(text), pair("好", text)):
                with self.subTest(text=text):
                    self.assertNotEqual(decide(row, set(), judge)[0], "review")

    def test_privacy_categories_never_contain_values_or_count_a_word_twice(self):
        hits = Counter()
        row = pair("密钥怎么换密钥", "sk-demo-value-test")
        self.assertEqual(decide(row, set(), privacy_counts=hits)[1], "privacy_risk")
        self.assertEqual(hits, {"target.credential_keyword": 1, "context.credential_pattern": 1})

    def test_number_across_bubbles_with_zero_width_and_full_width_characters(self):
        row = Candidate("wechat", "c", "e", "paired", (Message(1, "peer", "编号呢"),),
                        (Message(2, "self", "１２３\u200b"), Message(3, "self", "4-5 6")))
        self.assertEqual(decide(row, set())[1], "privacy_risk")

    def test_ai_markdown_is_attributed_but_checked_for_privacy(self):
        def chat(ai, answer):
            return Candidate("chatgpt", "c", "e", "conversation", (Message(1, "ai", ai),),
                             (Message(2, "self", answer),))
        self.assertEqual(decide(chat("## 方案", "试试"), set())[0], "review")
        self.assertEqual(decide(chat("## 方案", "> 引用"), set())[1], "unclear_attribution")
        self.assertEqual(decide(chat("## 方案\n密码", "试试"), set())[1], "privacy_risk")

    def test_duplicate_pair_not_duplicate_answer(self):
        seen = set()
        self.assertEqual(decide(pair("好"), seen)[0], "review")
        self.assertEqual(decide(pair(" 好 "), seen)[1], "duplicate")
        self.assertEqual(decide(pair("好", "要带水吗"), seen)[0], "review")

    def test_scoring_never_promotes_to_training(self):
        self.assertEqual(decide(pair("好的"), set(), lambda _: 5),
                         ("review", "pending_review", 5))
        self.assertEqual(decide(pair("好的"), set(), lambda _: 1)[1], "low_quality")
        self.assertEqual(decide(pair("好的"), set(), lambda _: None)[1], "score_failed")

    def test_only_self_is_target(self):
        bad = Candidate("chatgpt", "c", "e", "conversation", (Message(1, "self", "问题"),),
                        (Message(2, "ai", "错误归属"),))
        self.assertEqual(decide(bad, set())[1], "invalid_role")


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "synthetic.jsonl"
        self.out = self.root / "out"
        self.inputs = [("wechat", self.source)]
        rows = [dict(source="wechat", conversation_id="private-chat-id", event_id="e",
                     context_origin="preceding_peer_bubbles", reply_gap_min=0,
                     context=[dict(id=1, text="合适吗")], target=[dict(id=2, text=t)])
                for t in ("嗯", "嗯", "test@example.invalid")]
        self.source.write_text("".join(json.dumps(r)+"\n" for r in rows)+"broken\n", encoding="utf8")

    def test_strict_replay_accounting_and_privacy(self):
        report = run(self.inputs, self.out, wechat_privacy="strict")
        self.assertEqual(report["counts"], {"review": 1, "quarantine": 2, "exclude": 1})
        self.assertEqual(report["privacy_hits"], {"target.contact_pattern": 1})
        data = "".join(p.read_text("utf8") for p in self.out.iterdir())
        for value in ("example.invalid", "private-chat-id", str(self.source)):
            self.assertNotIn(value, data)
        audit = (self.out / "audit.jsonl").read_text("utf8")
        self.assertEqual(len(audit.splitlines()), 4)
        self.assertNotIn("合适吗", audit)
        row = json.loads((self.out / "review.jsonl").read_text("utf8"))
        self.assertEqual(row["target"][0]["text"], "嗯")
        self.assertEqual(row["status"], "pending_review")

    def test_idempotent_and_never_overwrite_snapshot(self):
        report = run(self.inputs, self.out)
        self.assertEqual(report, run(self.inputs, self.out))
        previous = (self.out / "report.json").read_bytes()
        self.source.write_text("changed\n")
        with self.assertRaises(FileExistsError):
            run(self.inputs, self.out)
        self.assertEqual(previous, (self.out / "report.json").read_bytes())

    def test_publication_failure_leaves_no_new_output(self):
        with self.assertRaises(FileNotFoundError):
            run(self.inputs + [("chatgpt", self.root / "missing.json")], self.out)
        self.assertFalse(self.out.exists())

    def test_output_in_repository_is_blocked(self):
        with self.assertRaises(ValueError):
            run(self.inputs, Path(__file__).resolve().parent / "private-export")
