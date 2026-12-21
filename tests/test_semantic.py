"""Offline fixtures for the semantic pipeline."""
import tempfile
import unittest
from pathlib import Path

from mini_me.clean.privacy import WeChatPrivacy
from mini_me.semantic.prepare import read_private, genuine_pairs, eligible, _joined_privacy, _Trace


class PrepareTests(unittest.TestCase):
    def test_recheck_identifiers_and_credentials_across_bubbles(self):
        def traced(*bubbles):
            group = _Trace("\n".join(bubbles))
            group.ids = list(range(len(bubbles)))
            group.bubbles = bubbles
            return group

        def check(*pieces):
            return _joined_privacy(WeChatPrivacy(), "s", "e", traced("发给我"), traced(*pieces))

        masked = check("编号 4321", "5678", "知道了")
        self.assertEqual(masked.privacy_tier, "B")
        self.assertNotIn("4321", masked.target[0].text)
        self.assertNotIn("5678", masked.target[1].text)
        self.assertEqual(masked.target[2].text, "知道了")
        self.assertEqual(check("验证码", "1 2 3 4").privacy_tier, "A")
        self.assertEqual(check("先试两次", "不行就换").privacy_tier, "C")

    def test_no_target_leak_and_no_future_context(self):
        messages = [("user", "<begin_chat>你应该说：开场</begin_chat>"), ("assistant", "开场"),
                    ("user", "开始了？"), ("assistant", "还没"),
                    ("user", "几点"), ("assistant", "晚上")]
        rows = list(genuine_pairs(messages))
        self.assertEqual(rows, [("开始了？", "还没"), ("几点", "晚上")])

    def test_ordinary_numbers_and_long_replies_survive(self):
        self.assertTrue(eligible("买2个就行，明天试试看"))
        self.assertTrue(eligible("先看完整的执行日志。" * 28))
        for bad in ("[图片]", "[语音]", "<msg>消息</msg>", "「引文」\n回复", "密码是abc123"):
            self.assertFalse(eligible(bad))

    def test_no_group_and_no_ambiguous_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.txt"
            p.write_text("消息数：3\n[2025-01-01 10:00] 甲：早\n"
                         "[2025-01-01 10:01] 乙：晚上呢\n[2025-01-01 10:02] 我：可以", encoding="utf8")
            chats, counts = read_private([p])
            self.assertEqual(chats, [])
            self.assertEqual(counts["ambiguous_files"], 1)
            p.write_text("合成会话\n群聊 · 2 条 · 2025\n", encoding="utf8")
            self.assertEqual(read_private([p])[1]["groups_skipped"], 1)
