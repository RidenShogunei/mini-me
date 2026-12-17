"""Use only fabricated turns and branches."""

import json
import tempfile
import unittest
from pathlib import Path

from mini_me.clean.chatgpt import read_chatgpt


def node(role, text, parent=None):
    return {"parent": parent,
            "message": {"author": {"role": role}, "content": {"content_type": "text", "parts": [text]}}}


class ChatGPTTests(unittest.TestCase):
    def read(self, nodes, current, history=6):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "conversations.json"
            p.write_text(json.dumps([dict(id="example", mapping=nodes, current_node=current)]))
            return list(read_chatgpt(p, history))

    def test_only_user_targets_in_selected_branch_no_future(self):
        data = {"a": node("user", "帮我选个方案"),
                "b": node("assistant", "要不要先问清楚交货时间", "a"),
                "c": node("user", "先看看价格", "b"),
                "d": node("assistant", "价格相同", "c"),
                "e": node("user", "那就先问清楚交货时间", "d"),
                "f": node("assistant", "未来才有的结果", "e"),
                "other": node("user", "另一条分支", "b")}
        first, second, last = self.read(data, "f")
        self.assertEqual(first.issue, "missing_context")
        self.assertEqual([m.text for m in second.context], ["帮我选个方案", "要不要先问清楚交货时间"])
        self.assertEqual(last.target[0].text, "那就先问清楚交货时间")
        self.assertIn("prior_ai_overlap", last.flags)
        self.assertNotIn("未来才有的结果", str(last))
        self.assertNotIn("另一条分支", str(last))
        self.assertEqual(first.event, last.event)

    def test_hidden_input_breaks_context(self):
        nodes = {"a": node("assistant", "原话"),
                 "b": node("tool", "不应显示", "a"),
                 "c": node("user", "嗯", "b")}
        row, = self.read(nodes, "c")
        self.assertEqual(row.issue, "missing_context")
        self.assertFalse(row.context)

    def test_broken_chain_and_circular_export_are_quarantined(self):
        for parent in ("a", "unknown"):
            row, = self.read({"a": node("user", "问题", parent)}, "a")
            self.assertEqual(row.issue, "invalid_branch")

    def test_unavailable_attachment_is_not_a_complete_reply(self):
        node_with_file = node("user", "看附件", "a")
        node_with_file["message"]["metadata"] = {"attachments": [{"id": "mock"}]}
        row, = self.read({"a": node("assistant", "哪份？"), "b": node_with_file}, "b")
        self.assertEqual(row.issue, "incomplete_message")

    def test_summary_does_not_masquerade_as_original_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.jsonl"
            draft = dict(source="chatgpt", conversation_id="x", event_id="x1",
                         context_origin="summary_of_earlier_turns", context=[dict(text="背景摘要")],
                         trace=dict(source_role="userMessage"), target=[dict(text="我先等等")])
            p.write_text(json.dumps(draft) + "\n" + json.dumps(dict(draft, trace={})))
            summary, unknown = read_chatgpt(p)
            self.assertEqual(summary.issue, "summary_needs_source")
            self.assertEqual(unknown.issue, "invalid_pair")
