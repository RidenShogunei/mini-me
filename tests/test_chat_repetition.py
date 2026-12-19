import unittest
from unittest.mock import Mock, patch

from mini_me.demo.repetition import (
    StopLoop, chat_reply, copied_reply, loop_boundary, repair_history, repeated_ending,
)


class RepetitionTests(unittest.TestCase):
    def test_recurring_endings_trigger_retry_but_parallel_openings_do_not(self):
        self.assertFalse(repeated_ending("我先去找一个合适的箱子，我先去找一个合适的架子，我先去找一个合适的房间"))
        text = "我还没想好放在哪里，桌上太乱，确实还没想好放在哪里了，等一等，还是还没想好放在哪里"
        self.assertIsNone(loop_boundary(text))
        with patch("mini_me.demo.repetition.decode", side_effect=[
                [{"text": text}], [{"text": "先放在架子上吧"}]]), patch(
                    "mini_me.demo.repetition.ReplyPenalty"):
            answer = chat_reply(None, None, [1], 192, Mock(), sample=True)
            self.assertTrue(answer["retried"])
            self.assertEqual(answer["text"], "先放在架子上吧")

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
            self.assertEqual(decode.call_count, 1)
            self.assertFalse(decode.call_args.kwargs["sample"])

    def test_sampled_retry_does_not_return_the_previous_turn(self):
        phrase = "这次我想先把手头的事情都整理好了再出发"
        with patch("mini_me.demo.repetition.decode", side_effect=[
                [{"text": phrase}], [{"text": "嗯，" + phrase}]]) as decode, patch(
                    "mini_me.demo.repetition.ReplyPenalty"):
            with self.assertRaisesRegex(ValueError, "重复"):
                chat_reply(None, Mock(), [1], 192, Mock(), phrase, sample=True)
            self.assertEqual(decode.call_count, 2)
            self.assertTrue(all(c.kwargs["sample"] for c in decode.call_args_list))
            self.assertNotIn("logits_processor", decode.call_args_list[0].kwargs)

    def test_early_stop_ignores_loops_in_the_prompt(self):
        prompt = "不要重复这句话，" * 5
        tok = Mock()
        tok.decode.side_effect = lambda ids, **kwargs: "".join(map(chr, ids))
        stop = StopLoop(tok, len(prompt))
        def check(text):
            row = Mock()
            row.tolist.return_value = list(map(ord, text))
            ids = Mock(shape=(1, len(prompt) + len(text)))
            ids.__getitem__ = Mock(return_value=row)
            result = stop(ids, None)
            ids.__getitem__.assert_called_once_with((0, slice(len(prompt), None)))
            return result
        self.assertFalse(check("好的，我再想想。"))
        self.assertTrue(check("我先想一想办法，" * 4))

    def test_retry_still_looping_ends_at_first_cycle(self):
        text = "我想把桌上的东西收起来，" * 4
        with patch("mini_me.demo.repetition.decode", side_effect=[
                [{"text": text}], [{"text": text, "ended": True}]]), patch("mini_me.demo.repetition.ReplyPenalty"):
            result = chat_reply(None, None, [1], 192, Mock())
        self.assertEqual(result["text"], "我想把桌上的东西收起来")
        self.assertEqual(result["stop_reason"], "repetition")
        self.assertTrue(result["retried"])
