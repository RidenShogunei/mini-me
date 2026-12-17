"""All conversations and approval decisions in this test are invented."""

import json
import tempfile
import unittest
from pathlib import Path

from mini_me.clean.pipeline import _digest
from mini_me.sft.samples import build
from mini_me.sft.sources import inventory, load


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


def bubble(i, event, **overrides):
    row = dict(id=i, event=event, chat="fake", context=[f"问题{i}"], target=[f"答复{i}"],
               context_ids=[2*i-1], target_ids=[2*i], tier="C", training_approved=False,
               disposition="style", passed=True, score=4, history=[["不得注入", "猜测的动机"]])
    return {**row, **overrides}


def fixture(base, wechat=None):
    wc = base / "wechat"
    if wechat is None:
        wechat = [bubble(1, "one"), bubble(2, "one", target=["先看看", "再决定"],
                                               target_ids=[4, 5]),
                  bubble(4, "two"), bubble(5, "three"), bubble(6, "four"),
                  bubble(7, "x", disposition="uncertain")]
    file = wc / "results" / "assessment.jsonl"
    lines(file, wechat)
    save(file.with_name("report.json"), dict(training=False, submitted=len(wechat), sha256=_digest(file)))
    chat = base / "gpt"
    raw = chat / "review.jsonl"
    row = dict(id="c1", source="chatgpt", context_origin="conversation", flags=["check_ai_influence"],
               conversation_id="demo", event_id="thread", status="pending_review",
               context=[dict(role="ai", text="说个方案", id="ask"),
                        dict(role="self", text="想试试", id="self1"),
                        dict(role="ai", text="现在换吗", id="more")],
               target=[dict(role="self", text="先借一个", id="self2")], future="未来结果")
    lines(raw, [row])
    save(chat / "report.json", dict(spec=dict(schema="mini-me.clean.v2"),
                                    checksums={"review.jsonl": _digest(raw)}))
    return load(wc, chat)


def approve(pool, refs):
    return dict(schema="mini-me.review.v1", sources=pool.sources,
                decisions=[dict(ref=r, status="approved", group=g) for r, g in refs.items()])


class BuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = fixture(self.root)
        self.refs = {"wechat:1": "a", "wechat:2": "b", "wechat:4": "c",
                     "wechat:5": "d", "wechat:6": "e", "chatgpt:c1": "b"}
        self.review = approve(self.pool, self.refs)

    def test_pending_rejected_and_revoked_never_export(self):
        self.assertEqual(inventory(self.pool)["approved"], 0)
        for state in ("pending", "revoked", "rejected"):
            for d in self.review["decisions"]:
                d["status"] = state
            with self.assertRaises(ValueError):
                build(self.pool, self.review, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_grouping_roles_reproducibility_and_no_metadata(self):
        dest = self.root / "build"
        report = build(self.pool, self.review, dest)
        self.assertEqual(sum(report["counts"].values()), 6)
        self.assertTrue(all(report["counts"].values()))
        index = [json.loads(x) for x in (dest / "index.jsonl").read_text("utf8").splitlines()]
        split = {r["ref"]: r["split"] for r in index}
        self.assertEqual(split["wechat:1"], split["wechat:2"])
        self.assertEqual(split["wechat:2"], split["chatgpt:c1"])
        text = (dest / (split["wechat:1"] + ".jsonl")).read_text("utf8")
        for private in ("未来结果", "猜测的动机", "不得注入", "score", "wechat:", "group"):
            self.assertNotIn(private, text)
        by_answer = {r["completion"][0]["content"]: r for r in map(json.loads, text.splitlines())}
        self.assertEqual(by_answer["先看看\n再决定"]["prompt"][-1], dict(role="user", content="问题2"))
        self.assertNotIn("再决定", str(by_answer["答复1"]["prompt"]))
        self.assertEqual([m["role"] for m in by_answer["先借一个"]["prompt"]],
                         ["user", "assistant", "user"])
        self.assertTrue(all(v["completion"][0]["role"] == "assistant" for v in by_answer.values()))
        self.review["decisions"].reverse()
        other = build(self.pool, self.review, self.root / "other")
        self.assertEqual(report["checksums"], other["checksums"])
        with self.assertRaises(FileExistsError):
            build(self.pool, self.review, dest)

    def test_reject_wrong_snapshot_excluded_and_repeated_approval(self):
        for change in ("wrong", "duplicate", "excluded", "unknown"):
            policy = approve(self.pool, self.refs)
            if change == "wrong":
                policy["sources"] = {"wechat": "forged"}
            elif change == "duplicate":
                policy["decisions"].append(policy["decisions"][0])
            else:
                policy["decisions"][0]["ref"] = "wechat:7" if change == "excluded" else "wechat:90"
            with self.assertRaises(ValueError):
                build(self.pool, policy, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_modified_input_fails_closed(self):
        (self.root / "wechat/results/assessment.jsonl").write_text("{}\n", encoding="utf8")
        with self.assertRaises(ValueError):
            load(self.root / "wechat", None)

    def test_no_role_swaps_future_or_control_tokens(self):
        for bad in [dict(context_ids=[3]), dict(target=[""]), dict(tier="A"),
                    dict(context=["<begin_chat>答复1"]), dict(target=["<|im_end|>"]),
                    dict(target=["<think>猜</think>"]), dict(target=["问题1"])]:
            with self.assertRaises(ValueError):
                pool = fixture(self.root, [bubble(1, "x", **bad), bubble(4, "y"), bubble(6, "z")])
                refs = {"wechat:1": "e", "wechat:4": "f", "wechat:6": "g"}
                build(pool, approve(pool, refs), self.root / "out")

    def test_duplicates_join_groups_before_removal(self):
        rows = [bubble(1, "a"), bubble(2, "b", context=["问题1"], target=["答复1"]),
                bubble(3, "b"), bubble(4, "c"), bubble(5, "d")]
        pool = fixture(self.root, rows)
        policy = approve(pool, {f"wechat:{i}": str(i) for i in range(1, 6)})
        out = self.root / "snapshot"
        self.assertEqual(build(pool, policy, out)["duplicates"], 1)
        index = map(json.loads, (out / "index.jsonl").read_text("utf8").splitlines())
        keys = {r["ref"]: r["group"] for r in index}
        self.assertNotIn("wechat:2", keys)
        self.assertEqual(keys["wechat:1"], keys["wechat:3"])

    def test_chatgpt_ai_cannot_be_target(self):
        raw = self.root / "gpt/review.jsonl"
        row = json.loads(raw.read_text("utf8"))
        row["target"][0]["role"] = "ai"
        lines(raw, [row])
        save(raw.with_name("report.json"), dict(spec=dict(schema="mini-me.clean.v2"),
                                                 checksums={"review.jsonl": _digest(raw)}))
        with self.assertRaises(ValueError):
            load(None, self.root / "gpt")
