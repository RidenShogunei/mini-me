import tempfile
import unittest
from pathlib import Path

from mini_me.clean.pipeline import _digest
from mini_me.sft.sources import load
from test_sft_samples import lines, save


def history(path, source, **changes):
    text = "换了场地，两个成绩还能比吗？"
    row = dict(id="msg", thread="thread", turn="turn", source=source, position=0,
               ordinal=1, origin="reply", context="比赛结果提高了。", target=text,
               flags=[], disposition="supported", training_approved=False,
               windows=[dict(start=0, end=len(text))])
    row.update(changes)
    lines(path / "assessment.jsonl", [row])
    save(path / "report.json", dict(sha256=_digest(path / "assessment.jsonl"), source=source,
                                    submitted=1, priority=int(row["disposition"] == "supported"),
                                    training=False))
    return path


class HistoryImportTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)

    def test_two_sources_and_scope(self):
        a = history(self.folder / "one", "chatgpt")
        b = history(self.folder / "two", "codex")
        pool = load(history=[a, b])
        self.assertEqual(set(pool.records), {"chatgpt:msg", "codex:msg"})
        r = pool.records["codex:msg"]
        self.assertEqual(r.prompt, (("user", "比赛结果提高了。"),))
        self.assertEqual(r.answer, "换了场地，两个成绩还能比吗？")
        self.assertEqual(r.event, "codex:thread")
        with self.assertRaises(ValueError):
            load(history=[a, a])
        (b / "assessment.jsonl").write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            load(history=[b])

    def test_incomplete_context_or_unconfirmed(self):
        for args in [dict(flags=["attachment"]), dict(origin="excerpt"), dict(ordinal=0),
                     dict(position=1), dict(disposition="candidate"), dict(context=" ")]:
            path = history(self.folder, "chatgpt", **args)
            self.assertFalse(load(history=[path]).records)
        for args in [dict(windows=[]), dict(training_approved=True), dict(turn="")]:
            path = history(self.folder, "codex", **args)
            with self.assertRaises(ValueError):
                load(history=[path])
