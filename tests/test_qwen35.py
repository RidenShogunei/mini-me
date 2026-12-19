import unittest

from mini_me.demo.qwen35 import _PresencePenalty, _ThinkingLimit, brief_prompt, brief_result


class FakeTokenizer:
    def __init__(self, ending="<think>\n"):
        self.ending = ending

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        return messages[-1]["content"] + "<|im_end|>\n<|im_start|>assistant\n" + self.ending

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


class BriefPromptTests(unittest.TestCase):
    def test_keeps_template_and_does_not_close_thinking(self):
        turns = [{"role": "user", "content": "今晚有空吗？"}]
        ids = brief_prompt(FakeTokenizer(), turns)
        self.assertEqual("".join(map(chr, ids)),
                         "今晚有空吗？<|im_end|>\n<|im_start|>assistant\n<think>\n简短判断：")
        self.assertEqual(turns, [{"role": "user", "content": "今晚有空吗？"}])

    def test_rejects_plain_or_closed_templates(self):
        for tail in ("", "<think>\n\n</think>\n\n"):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                brief_prompt(FakeTokenizer(tail), [{"role": "user", "content": "问题"}])

    def test_only_complete_final_answer_is_visible(self):
        text = "检查日程</think>\n\n今晚有空。"
        self.assertEqual(brief_result(text, ended=True), ("complete", "今晚有空。"))
        self.assertEqual(brief_result(text, ended=False), ("limit", ""))
        for bad in ("草稿", "草稿</think>", "</think>答复", "<think>草稿</think>答复",
                    "草稿</think>草稿</think>答复", "草稿</think>答复<think>"):
            with self.subTest(bad=bad):
                self.assertEqual(brief_result(bad, ended=True)[1], "")

    def test_presence_is_per_row_and_excludes_the_entire_prompt(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional in repository-only CI")
        ids = torch.tensor([[0, 1, 2, 2], [1, 2, 0, 1]])
        scores = torch.zeros(2, 3)
        penalty = _PresencePenalty(2)
        self.assertTrue(torch.equal(penalty(ids[:, :2], scores), scores))
        self.assertEqual(penalty(ids, scores).tolist(), [[0, 0, -1.5], [-1.5, -1.5, 0]])

    def test_limit_ignores_old_closures_and_preserves_already_closed_rows(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional in repository-only CI")
        guard = _ThinkingLimit(3, [2, 1, 0])
        ids = torch.zeros(2, 262, dtype=torch.long)
        ids[0, 0] = 1
        ids[1, 258] = 1
        scores = torch.zeros(2, 3)
        self.assertIs(guard(ids[:, :258], scores), scores)
        self.assertIsNone(guard.intervened)
        for step, token in enumerate([2, 1, 0]):
            output = guard(ids[:, :259 + step], scores)
            self.assertEqual(output[0].argmax().item(), token)
            self.assertEqual(output[0].softmax(0)[token].item(), 1.0)
            self.assertTrue(torch.equal(output[1], scores[1]))
        self.assertEqual(guard.intervened.tolist(), [True, False])
        self.assertIs(guard(ids, scores), scores)
