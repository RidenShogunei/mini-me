import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_me.semantic.history import combine, review, view, windows
from mini_me.semantic.history_input import assemble, extract
from mini_me.semantic.history_run import prepare, run, summarize


def head(name="one", length=1):
    return dict(src="codex", id=name, head=True, done=True, turns=length, pages=1, archived=False)


def turn(*messages, name="one", uid="t1", ordinal=0, prior="", first=False):
    return dict(src="codex", id=name, tid=uid, ord=ordinal, first=first, prior=prior,
                posts=[dict(id=str(n), text=t) for n, t in enumerate(messages)],
                cut=False, extra=0, excerpt=False)


def example():
    a, _ = assemble([head(), turn("换了材料，原先的结论还成立吗？", prior="参考结果")])
    return a[0]


class InputTests(unittest.TestCase):
    def test_user_only_and_origins(self):
        body = "# Files mentioned by the user:\nfile\n## My request:\n第一条"
        a, counts = assemble([head(length=3), turn(body, first=True, prior="错配"),
                              turn("第二条", "追补", ordinal=1, uid="t2", prior="真实回复"),
                              turn("第三条", ordinal=2, uid="t3")])
        self.assertEqual([x["origin"] for x in a], ["opening", "reply", "steering", "no_context"])
        self.assertEqual([x["context"] for x in a], ["", "真实回复", "", ""])
        self.assertEqual(a[0]["target"], "第一条")
        self.assertEqual(counts["submitted"], 4)
        self.assertEqual(extract("<in-app-browser-context>\n## My request:\n问题"), "问题")
        self.assertEqual(extract("<heartbeat>example</heartbeat>"), "")
        self.assertEqual(extract("<send_user_message_question_reply>1"), "")

    def test_branch_copy_and_local_item_numbers(self):
        a, counts = assemble([head(), turn("短"), head("fork", 2),
                              turn("短", name="fork"), turn("短", name="fork", ordinal=1, uid="t2")])
        self.assertEqual(counts["branch_copies"], 1)
        self.assertEqual(len({x["id"] for x in a}), 2)
        with self.assertRaises(ValueError):
            assemble([head(), turn("甲"), head("fork"), turn("乙", name="fork")])

    def test_secrets_and_only_attachments(self):
        a, c = assemble([head(), turn("邮箱 a@example.invalid", "密码为12345678", "",
                                      "<heartbeat>wait", "我没说那个")])
        self.assertEqual([c["sensitive"], c["interface"], c["empty"]], [1, 1, 1])
        self.assertEqual(c["submitted"], 2)
        self.assertNotIn("example.invalid", str(a))
        a, c = assemble([head(), turn("以后再试", prior="密码为12345678")])
        self.assertEqual(c["hidden_prior"], 1)
        self.assertFalse(a[0]["context"])
        self.assertNotIn("12345678", str(a))

    def test_missing_or_reordered(self):
        with self.assertRaises(ValueError):
            assemble([dict(head(), done=False), turn("未完整读取")])
        with self.assertRaises(ValueError):
            assemble([head(), turn("内容"), head(), turn("内容")])
        with self.assertRaises(ValueError):
            assemble([head(length=2), turn("内容")])
        with self.assertRaises(ValueError):
            assemble([head(), turn("内容", ordinal=1)])


class AssessmentTests(unittest.TestCase):
    def test_agreement_and_provenance(self):
        row = example()
        part = dict(context=["追问", .8], self=["推理", .8], own=["质疑", .7])
        self.assertEqual(combine(row, [part])["disposition"], "supported")
        self.assertEqual(combine(dict(row, flags=["echo"]), [part])["disposition"], "check_source")
        weak = dict(part, self=["普通", .8])
        self.assertEqual(combine(row, [weak])["disposition"], "candidate")
        self.assertEqual(combine(row, [dict(weak, own=["任务", .9])])["disposition"], "disagreement")
        for name in ("self", "own"):
            self.assertNotIn("参考结果", view(row, name)[0])
        self.assertIn("参考结果", view(row, "context")[0])

    def test_no_stitching_and_full_coverage(self):
        text = "测试" * 1800
        spans = list(windows(text))
        self.assertEqual(set().union(*(set(range(a, b)) for a, b in spans)), set(range(len(text))))
        a = dict(context=["计划", .8], self=["普通", .9], own=["任务", .7])
        b = dict(context=["任务", .9], self=["推理", .9], own=["观点", .8])
        self.assertEqual(combine(example(), [a, b])["disposition"], "disagreement")

    def test_cached_offline_scoring_and_snapshot_integrity(self):
        class Fake:
            calls = 0

            def ask(self, prompts, suffixes, choices):
                self.calls += 1
                answer = next(x for x in ("追问", "推理", "观点") if x in choices)
                return [(answer, .8)] * len(prompts)

        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            path = home / "raw.jsonl"
            path.write_text("\n".join(map(json.dumps, [head(), turn("有根据吗")])), "utf8")
            folder = home / "prepared"
            prepare([path], folder)
            with self.assertRaises(FileExistsError):
                prepare([path], folder)
            gpu = Fake()
            for _ in range(2):
                result = review([example()], gpu, home, lambda *args: None)
                self.assertEqual(summarize(result)["priority"], 1)
                self.assertIs(result[0]["training_approved"], False)
            self.assertEqual(gpu.calls, 3)
            with self.assertRaises(ValueError):
                review([example(), example()], gpu, home, print)
            (folder / "messages.jsonl").write_text("{}", encoding="utf8")
            with patch("mini_me.semantic.history_run.LocalGPU") as gpu:
                with self.assertRaises(ValueError):
                    run(folder, home / "out", "", home, print)
                gpu.assert_not_called()
