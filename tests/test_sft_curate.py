"""Invented turns only. Never import a trainer or fetch a model."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from mini_me.clean.pipeline import _digest
from mini_me.sft.curate import audit, balanced_seed, make, mix, reason, review_candidates
from mini_me.sft.evidence import _matches, wechat_scores
from mini_me.sft.overlap import Groups, deduplicate, key, links
from mini_me.sft.samples import build, plan
from mini_me.sft.sources import Pool, Record, load
from test_sft_samples import bubble, lines, save


def sample(i, question, answer, kind="judgment"):
    return Record(f"codex:{i}", f"thread:{i}", (str(i),), (("user", question),),
                  answer, kind, "review")


def fake_wechat(root):
    rows = []
    for i, word in enumerate("春夏秋冬风雪彩云草木水土东西南北"):
        judge = i < 6
        r = bubble(i + 1, str(i), context=[f"举个例子{word}"], target=[f"举例用{word}字"],
                   disposition="judgment" if judge else "style",
                   verification="有" if judge else "无", category="C" if judge else "A")
        rows.append(r)
    proof = [dict(id=i, supported=True, source="judgment", training_approved=False)
             for i in range(1, 7)]
    pairs = root / "prepared" / "pairs.jsonl"
    scores = root / "results" / "assessment.jsonl"
    focus = root / "focus" / "evidence.jsonl"
    lines(pairs, [{k: r[k] for k in ("id", "target", "context")} for r in rows])
    lines(scores, rows)
    lines(focus, proof)
    save(scores.with_name("report.json"), dict(sha256=_digest(scores), input_sha256=_digest(pairs),
                                               training=False, submitted=16, disposition={"style": 10}))
    save(focus.with_name("report.json"), dict(sha256=_digest(focus), source_sha256=_digest(scores),
                                              training=False, checked=6, priority=6))


class CohortTests(unittest.TestCase):
    def test_text_and_privacy(self):
        self.assertEqual(key("  ＡＢＣ！\n"), "abc")
        self.assertEqual(reason(sample(1, "问", "试试[人名1]的做法")), "masked_target")
        self.assertEqual(reason(sample(2, "好吧", "好！")), "echo")
        self.assertEqual(reason(sample(3, "问", "a@example.invalid")), "possible_identifier")
        self.assertTrue(_matches("从[地点1]到[地点2]", "从东边到西边"))
        self.assertFalse(_matches("从[地点1]到[地点2]", "从到西边"))
        self.assertFalse(_matches("没有改", "改过了"))

    def test_duplicate_answers_near_matches_and_prompt_quotes(self):
        long = "先把旧版的统计区间统一起来，再比较两个方案的表现，这样对双方才比较公平"
        a = sample(1, "第一轮", long)
        b = sample(2, "新问题", long + "啊")
        c = sample(3, "第一轮。", long)
        d = sample(4, "请核对" + long, "只要区间相同就可以")
        e = sample(5, "别的问题", long)
        groups, counts = Groups(), Counter()
        keep = deduplicate([a, b, c, d, e], groups, counts)
        self.assertEqual(keep, [a, d])
        self.assertEqual(counts, dict(near_answer=1, duplicate_pair=1, repeated_answer=1))
        self.assertEqual(len({groups.root(r.event) for r in [a, b, c, d, e]}), 1)
        self.assertIn(("quoted", d.ref, a.ref), list(links(keep)))

    def test_sampling_without_replacement_and_locked_seed(self):
        records = [sample(i, f"材料{i}", f"初步方案{i}", "judgment" if i < 12 else "style")
                   for i in range(30)]
        pool = Pool({"codex": "hash"}, {r.ref: r for r in records}, Counter())
        groups = Groups()
        groups.join(records[0].event, records[1].event)
        policy = review_candidates(pool, {}, groups)
        seed = policy["seed"] = balanced_seed(pool, policy)
        counted = audit(pool, policy, seed)
        self.assertEqual(sum((Counter(x) for x in counted.values()), Counter()),
                         {"codex.judgment": 12, "codex.style": 8})
        chosen, size = plan(pool, policy, seed)
        self.assertEqual(size, 20)
        self.assertEqual(len({r.ref for _, _, r in chosen}), size)
        names = {r.ref: split for split, _, r in chosen}
        self.assertEqual(names["codex:0"], names["codex:1"])
        with self.assertRaises(ValueError):
            plan(pool, policy, seed + 1)
        with self.assertRaises(ValueError):
            mix(records[:12], Counter())

    def test_recheck_inputs_and_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wc = root / "wc"
            fake_wechat(wc)
            dest = root / "dataset"
            data = make(wc, [], root, dest)
            self.assertFalse(data["training"])
            self.assertEqual(sum(data["counts"].values()), 10)
            pool = load(wc)
            review = json.loads((dest / "review.json").read_text("utf8"))
            manifest = json.loads((dest / "samples" / "manifest.json").read_text("utf8"))
            self.assertEqual(build(pool, review, root / "again"), manifest)
            with self.assertRaises(FileExistsError):
                make(wc, [], root, dest)
            (wc / "focus" / "evidence.jsonl").write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                wechat_scores(wc, pool)
