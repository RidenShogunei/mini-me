import tempfile
import unittest
from pathlib import Path

from mini_me.clean import fingerprint
from mini_me.clean.pipeline import _digest
from mini_me.semantic.history import combine
from mini_me.sft.evidence import verify_history
from mini_me.sft.overlap import Groups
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

    def test_fork_join_includes_unselected_shared_turns(self):
        root = self.folder
        raw = root / "staging" / "codex-01.jsonl"
        turns = []
        for thread in ("one", "two"):
            turns.append(dict(head=True, src="codex", id=thread, done=True))
            turns.append(dict(src="codex", id=thread, tid="shared", posts=[]))
        turns.append(dict(src="codex", id="two", tid="current", first=False, prior="实验改进了。",
                          excerpt=False, extra=0, cut=False, ord=1, posts=[dict(id="p", text="样本一样吗")]))
        lines(raw, turns)
        row = dict(id=fingerprint("codex", "current", "p"), thread=fingerprint("codex", "two"),
                   turn=fingerprint("codex", "current"), source="codex", position=0, ordinal=1,
                   origin="reply", context="实验改进了。", target="样本一样吗", flags=[],
                   masked=False, training_approved=False)
        w = dict(start=0, end=len(row["target"]), context=["追问", .8],
                 self=["推理", .9], own=["质疑", .8])
        prepared, result = root / "prepared", root / "results"
        lines(prepared / "messages.jsonl", [row])
        checksum = _digest(prepared / "messages.jsonl")
        save(prepared / "report.json", dict(inputs=[_digest(raw)], sha256=checksum, source="codex",
                                            training=False, entity_masking=True))
        lines(result / "assessment.jsonl", [combine(row, [w])])
        save(result / "report.json", dict(sha256=_digest(result / "assessment.jsonl"), training=False,
                                          input_sha256=checksum, source="codex", submitted=1, priority=1))
        pool = load(history=[result])
        groups = Groups()
        verify_history(result, raw.parent, pool, groups.join)
        a, b = ["codex:" + fingerprint("codex", t) for t in ("one", "two")]
        self.assertEqual(groups.root(a), groups.root(b))
        turns[-1]["posts"][0]["text"] = "改写的内容"
        lines(raw, turns)
        with self.assertRaises(ValueError):
            verify_history(result, raw.parent, pool, groups.join)
