"""Synthetic privacy boundaries. No private conversations are used here."""

import json
import tempfile
import unittest
from pathlib import Path

from mini_me.clean import Candidate, Message
from mini_me.clean.pipeline import decide, run
from mini_me.clean.privacy import WeChatPrivacy


def sample(*replies, context="选哪个？"):
    return Candidate("wechat", "c", "e", "paired", (Message(1, "peer", context),),
                     tuple(Message(n, "self", t) for n, t in enumerate(replies, 2)))


class TierTests(unittest.TestCase):
    def setUp(self):
        self.policy = WeChatPrivacy({"虚构甲", "虚构乙"})

    def test_credentials_hidden_in_either_side_and_across_bubbles(self):
        for row in [sample("密\u200b码是", "BlueZ9!"), sample("７６３４", context="验证码是多少"),
                    sample("sk-", "fakecredential"), sample("银行卡号 ６２２２", "００００ ４４４４ ３３３３"),
                    sample("不用了", context="Bearer fakestring0123"), sample("验证码：七七九二"),
                    sample("这次是", "１２３４５６", "收到吗"),
                    sample("https://example.invalid/?token=abcDEF111222")]:
            with self.subTest(key=row.key):
                result = self.policy.apply(row)
                self.assertEqual(result.privacy_tier, "A")
                self.assertEqual(result.key, row.key)
                self.assertFalse(any(m.text for m in result.context + result.target))
                self.assertEqual(decide(result, set())[:2], ("quarantine", "sensitive_value"))

    def test_names_linked_within_pair_and_do_not_leak_between_pairs(self):
        row = self.policy.apply(sample("虚构乙也在。虚构甲说先试试", context="问过虚构甲了吗"))
        self.assertEqual(row.privacy_tier, "B")
        self.assertEqual(row.context[0].text, "问过[联系人1]了吗")
        self.assertEqual(row.target[0].text, "[联系人2]也在。[联系人1]说先试试")
        self.assertEqual(self.policy.apply(sample("虚构乙")).target[0].text, "[联系人1]")

    def test_phone_split_across_bubbles_and_external_identifiers(self):
        row = self.policy.apply(sample("１２３", "４５６７８９０１", "联系 demo@example.invalid",
                                       "https://example.invalid", "住在示例路33号"))
        self.assertEqual(row.privacy_tier, "B")
        self.assertEqual(len(row.target), 5)
        for value in ["１２３", "４５６７８９０１", "example.invalid", "示例路33号"]:
            self.assertNotIn(value, str(row))
        self.assertEqual(decide(row, set())[0], "review")

    def test_title_and_local_entities_have_distinct_placeholders(self):
        policy = WeChatPrivacy(entities=lambda text: [("机构", "虚构甲学院")])
        row = policy.apply(sample("金老师建议先去虚构甲学院", context="金老师的建议呢"))
        self.assertEqual(row.privacy_tier, "B")
        self.assertEqual(row.context[0].text, "[称呼1]的建议呢")
        self.assertEqual(row.target[0].text, "[称呼1]建议先去[机构1]")

    def test_talk_about_privacy_or_money_is_not_a_credential(self):
        for text in ("怎么换密钥", "我想选这家公司，虽然工资低了500元。", "我的目标是赚100000元",
                     "我不太想借钱", "先去医院再说", "我觉得这个大学太远了", "这个密码应该怎么设置"):
            with self.subTest(text=text):
                result = self.policy.apply(sample(text))
                self.assertEqual(result.privacy_tier, "C")
                self.assertEqual(result.target[0].text, text)
                self.assertTrue(result.privacy_tags)
                self.assertEqual(decide(result, set())[0], "review")

    def test_credential_wins_over_redaction_and_redaction_preserves_topics(self):
        self.assertEqual(self.policy.apply(sample("虚构甲的密码是abc123")).privacy_tier, "A")
        row = self.policy.apply(sample("虚构甲觉得工资还行"))
        self.assertEqual(row.privacy_tier, "B")
        self.assertIn("财务", row.privacy_tags)

    def test_unsupported_attribution_is_never_recovered(self):
        row = self.policy.apply(sample("转发给你看看：工资清单"))
        self.assertEqual(decide(row, set())[1], "unclear_attribution")

    def test_tiered_default_and_strict_replay_for_raw_wechat(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.txt"
            p.write_text("消息数：4\n[2025-09-10 10:00] 虚构甲：选谁\n"
                         "[2025-09-10 10:01] 我：虚构甲，因为更合适\n"
                         "[2025-09-10 10:02] 虚构甲：密码是abc123\n"
                         "[2025-09-10 10:03] 我：我知道了", encoding="utf8")
            out = p.parent / "tiers"
            report = run([("wechat", p)], out)
            self.assertEqual(report["wechat_privacy"], {"B": 1, "A": 1})
            self.assertEqual(report["counts"]["review"], 1)
            data = "".join(f.read_text("utf8") for f in out.iterdir())
            for value in ("虚构甲", "abc123", "我知道了"):
                self.assertNotIn(value, data)
            self.assertEqual(json.loads((out / "review.jsonl").read_text("utf8"))["privacy_tier"], "B")
            old = run([("wechat", p)], p.parent / "old", wechat_privacy="strict")
            self.assertEqual(old["counts"]["review"], 0)
            self.assertIn("contact_in_text", old["reasons"])
