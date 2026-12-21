import unittest

from mini_me.demo.thinking_parser import parse_thinking_output


class ThinkingParserTests(unittest.TestCase):
    def test_complete_block_excludes_reasoning(self):
        self.assertEqual(parse_thinking_output("<think>私有推演</think>\n答案"), ("complete", "答案"))

    def test_plain_text_is_a_direct_answer(self):
        self.assertEqual(parse_thinking_output("  直接回答  "), ("direct_answer", "直接回答"))

    def test_unclosed_block_is_not_displayed(self):
        self.assertEqual(parse_thinking_output("<think>尚未结束"), ("incomplete_thinking", ""))

    def test_open_prefix_in_prompt_is_not_a_direct_answer(self):
        self.assertEqual(parse_thinking_output("尚未结束", open_in_prompt=True), ("incomplete_thinking", ""))

    def test_missing_answer_and_empty_text(self):
        self.assertEqual(parse_thinking_output("<think>内容</think>"), ("empty_answer", ""))
        self.assertEqual(parse_thinking_output("  "), ("empty_answer", ""))

    def test_last_end_marker_for_nested_output(self):
        self.assertEqual(parse_thinking_output("<think>一</think><think>二</think>结论"), ("complete", "结论"))

    def test_new_unclosed_block_after_closed_block_is_not_displayed(self):
        self.assertEqual(
            parse_thinking_output("<think>一</think>草稿<think>二"),
            ("incomplete_thinking", ""),
        )
