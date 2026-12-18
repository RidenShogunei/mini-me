import unittest
from unittest.mock import Mock, patch

from mini_me.demo.repetition import chat_reply, copied_reply, loop_boundary, repair_history


class RepetitionTests(unittest.TestCase):
    def test_copy_check_requires_a_substantial_part_of_the_answer(self):
        phrase = "我先把桌上的书和练习册一起放进纸箱"
        self.assertTrue(copied_reply(phrase, "刚才说过" + phrase))
        self.assertFalse(copied_reply("好的", phrase))
        self.assertFalse(copied_reply(phrase + "，然后把空出来的桌子留给一起整理资料的同事。", phrase))

    def test_alternating_cycle_and_distinct_sentences(self):
        cycle = "先把桌上的物品清点一遍，再把摆好的物品装进盒子，"
        text = "我已经想好了，" + cycle * 3
        self.assertEqual(text[:loop_boundary(text)], "我已经想好了，" + cycle)
        self.assertIsNone(loop_boundary("先把桌上的物品清点一遍，再确认有几个盒子，最后按清单装箱。"))
        self.assertIsNone(loop_boundary("好，好，好。"))

    def test_only_model_history_is_repaired(self):
        text = "我想把桌上的东西收起来，" * 4
        rows = [{"role": "user", "content": text}, {"role": "assistant", "content": text},
                {"role": "user", "content": "辛苦了"}]
        fixed = repair_history(rows)
        self.assertEqual(fixed[0]["role"], "system")
        self.assertEqual(fixed[1], rows[0])
        self.assertEqual(fixed[2]["content"], "我想把桌上的东西收起来")
        self.assertEqual(fixed[-1], rows[-1])
        self.assertEqual(rows[1]["content"], text)

    def test_short_answer_uses_only_original_decode(self):
        result = {"text": "好，等会儿见。", "ended": True}
        with patch("mini_me.demo.repetition.decode", return_value=[result]) as decode:
            self.assertIs(chat_reply(None, None, [1], 192, Mock()), result)
            decode.assert_called_once_with(None, None, [[1]], 192)

    def test_retry_still_looping_ends_at_first_cycle(self):
        text = "我想把桌上的东西收起来，" * 4
        with patch("mini_me.demo.repetition.decode", side_effect=[
                [{"text": text}], [{"text": text, "ended": True}]]), patch("mini_me.demo.repetition.ReplyPenalty"):
            result = chat_reply(None, None, [1], 192, Mock())
        self.assertEqual(result["text"], "我想把桌上的东西收起来")
        self.assertEqual(result["stop_reason"], "repetition")
        self.assertTrue(result["retried"])
