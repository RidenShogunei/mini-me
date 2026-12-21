"""Synthetic exports. No personal messages or real contact identifiers."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from mini_me.clean.wechat import read_wechat


def transcript(*messages, kind="私聊", count=None):
    n = len(messages) if count is None else count
    lines = ["合成会话", f"{kind} · {n} 条 · 2025-01-01 08:00 至 2025-01-01 23:59", "", "2025-01-01"]
    for who, when, text in messages:
        lines.extend(["", f"{who}  {when}", text])
    return "\n".join(lines)


class WeChatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.txt"

    def read(self, content, **options):
        self.path.write_text(content, encoding="utf-8-sig")
        return list(read_wechat(self.path, **options))

    def test_group_bubbles_keep_short_reply_and_order(self):
        text = transcript(("甲", "09:00", "周五？"), ("我", "09:05", "好"),
                          ("我", "09:07", "下午再确认"))
        row, = self.read(text)
        self.assertEqual([m.text for m in row.target], ["好", "下午再确认"])
        self.assertEqual([m.id for m in row.target], [2, 3])
        self.assertEqual(row.context[0].text, "周五？")
        self.assertEqual(row.gap_minutes, 5)
        self.assertIsNone(row.issue)

    def test_late_reply_has_a_reason_and_window_is_configurable(self):
        text = transcript(("甲", "08:00", "在吗"), ("我", "08:06", "在"))
        self.assertEqual(self.read(text)[0].issue, "reply_window")
        self.assertIsNone(self.read(text, reply_minutes=6)[0].issue)

    def test_unknown_or_missing_message_breaks_context(self):
        text = transcript(("甲", "08:00", "前文"), ("", "08:01", "归属不明"),
                          ("我", "08:02", "嗯"))
        self.assertTrue(self.read(text)[0].issue)
        text = transcript(("甲", "08:00", "前文"), ("甲", "08:01", "[图片]"),
                          ("我", "08:02", "嗯"))
        self.assertTrue(self.read(text)[0].issue)

    def test_declared_count_and_speaker_mismatch(self):
        text = transcript(("甲", "08:00", "问题"), ("我", "08:01", "回复"), count=3)
        self.assertEqual(self.read(text)[0].issue, "count_mismatch")
        text = transcript(("甲", "08:00", "问题"), ("乙", "08:01", "插话"),
                          ("我", "08:01", "回复"))
        self.assertEqual(self.read(text)[0].issue, "ambiguous_speaker")

    def test_export_zip_without_extracting_group_or_index(self):
        z = self.path.with_suffix(".zip")
        pair = (("甲", "12:00", "选择？"), ("我", "12:01", "蓝色"))
        with zipfile.ZipFile(z, "w") as out:
            out.writestr("../synthetic.txt", transcript(*pair))
            out.writestr("group.txt", transcript(*pair, kind="群聊"))
            out.writestr("index.txt", "统计\n共 2 个会话")
        items = list(read_wechat(z))
        self.assertCountEqual([r.issue for r in items], [None, "group", "unrecognized_export"])
        self.assertFalse(self.path.exists())

    def test_second_export_keeps_multiline_text(self):
        text = ("导出\n消息数：2\n\n[2025-02-14 23:59] 甲：几点？\n"
                "[2025-02-15 00:01] 我：上午\n十点")
        row, = self.read(text)
        self.assertEqual(row.target[0].text, "上午\n十点")
        self.assertEqual(row.gap_minutes, 2)

    def test_cursor_package_checks_ids_and_time(self):
        z = self.path.with_suffix(".zip")
        row = dict(source="wechat", conversation_id="C1", event_id="E1",
                   context_origin="preceding_peer_bubbles", reply_gap_min=2,
                   context=[dict(id=1, text="带书吗")], target=[dict(id=2, text="好")])
        with zipfile.ZipFile(z, "w") as out:
            out.writestr("candidates.jsonl", "\n".join(json.dumps(r) for r in (
                row, dict(row, target=[dict(id=9, text="错接")]), dict(row, reply_gap_min=9),
                dict(row, target=[dict(id=2, text="代答", role="peer")]),
                dict(row, context=[dict(id=1, text="重复本人发言", role="self")]))))
        a, b, c, d, e = read_wechat(z)
        self.assertIsNone(a.issue)
        self.assertEqual(b.issue, "message_order")
        self.assertEqual(c.issue, "reply_window")
        self.assertEqual(d.issue, "invalid_role")
        self.assertEqual(e.issue, "invalid_role")
