"""Mixed-mode regression checks. No model or optimizer required."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from mini_me.clean.pipeline import _digest
from mini_me.sft.exercises import exercises
from mini_me.sft.multiturn import fitted_prompt
from mini_me.sft.preflight import encode, tokenizer
from mini_me.sft.v7 import reencode, select, validate_splits, verify
from test_sft_preflight import CharTokenizer


def sample(ref, question, answer):
    return dict(ref=ref, prompt=[dict(role="user", content=question)],
                completion=[dict(role="assistant", content=answer)])


class V7Tests(unittest.TestCase):
    def test_reencode_keeps_partitions_and_source_provenance(self):
        parts = {s: [sample("wechat:" + s, s, "短答")] for s in ("train", "validation", "test")}
        report = dict(splits={s: {"rows": 1} for s in parts},
                      recipe=dict(tokenizer="before", labels_sha256="original"))
        data = reencode(parts, report, CharTokenizer(), 512, "after")
        self.assertEqual(set(data), {"train", "validation"})
        self.assertEqual(report["splits"]["test"]["supervised_tokens"], 3)
        self.assertEqual(report["recipe"]["source_tokenizer"], "before")
        self.assertEqual(report["recipe"]["source_labels_sha256"], "original")
        self.assertEqual(report["recipe"]["tokenizer"], "after")
        self.assertEqual(report["recipe"]["categories"]["wechat"]["rows"], 1)
        parts["train"][0]["completion"][0]["reasoning_content"] = "不应给个人样本补写"
        with self.assertRaisesRegex(ValueError, "样本类型"):
            reencode(parts, report, CharTokenizer(), 512, "after")

    def test_prompt_length_uses_ids_in_tokenizer_mapping(self):
        class MappingTokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": [0] * 20}

        prior = [dict(role="user", content="问题"), dict(role="assistant", content="回答")]
        latest = [dict(role="user", content="然后呢")]
        self.assertEqual(fitted_prompt(MappingTokenizer(), prior, latest, 531), latest)
        self.assertEqual(fitted_prompt(MappingTokenizer(), prior, latest, 532), prior + latest)

    @unittest.skipUnless(os.getenv("MINIME_QWEN35"), "需要本地 Qwen3.5 模板")
    def test_prefilled_open_is_never_a_label(self):
        tok = tokenizer(os.environ["MINIME_QWEN35"])
        prompt = [dict(role="user", content="改成明天吗？")]
        for reason in (None, "按最新通知。"):
            data = encode(tok, prompt, "明天。", 512, reasoning=reason)
            prefix = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=reason is not None)
            n = len(tok.encode(prefix, add_special_tokens=False))
            self.assertEqual(data["labels"][:n], [-100] * n)
            expected = reason + "\n</think>\n\n" if reason else ""
            self.assertEqual(tok.decode(data["labels"][n:]), expected + "明天。" + tok.eos_token)
            with self.assertRaises(ValueError):
                encode(tok, prompt, "明天。", len(data["input_ids"]) - 1, reasoning=reason)

    def test_no_repetition_or_personal_rationale(self):
        rows = [sample(f"wechat:{i}", f"第{i}次", str(i)) for i in range(24)]
        rows.extend(sample(f"codex:{i}", f"任务{i}", str(i)) for i in range(10))
        actual = select(rows)
        self.assertEqual(select(list(reversed(rows))), actual)
        rows.append(sample("chatgpt:1", "附件呢", "看一下 [User attached 1 file]"))
        self.assertEqual(select(rows), actual)
        self.assertEqual(Counter(r["ref"].split(":")[0] for r in actual),
                         {"wechat": 18, "codex": 10, "synthetic": 12})
        self.assertEqual(len(set(r["ref"] for r in actual)), 40)
        for row in actual:
            self.assertEqual("reasoning_content" in row["completion"][0],
                             row["ref"].startswith("synthetic:thinking:"))
        with self.assertRaises(ValueError):
            select(rows[20:])
        with self.assertRaises(ValueError):
            list(exercises("boundary", 127))

    def test_reject_changed_sample_even_with_replaced_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "train.jsonl"
            row = sample("wechat:1", "改到几点", "三点")
            path.write_text(json.dumps(sample("wechat:1", "改到几点", "五点")), encoding="utf8")
            manifest = {"checksums": {"train": _digest(path)}}
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            with patch("mini_me.sft.v7.prepare", return_value=({}, {}, {"train": [row]})):
                with self.assertRaisesRegex(ValueError, "样本与来源不符"):
                    verify(folder, None, None, None, None, None, 2048, None)

    def test_check_restored_context_and_preserve_frozen_heldout(self):
        held = sample("wechat:41", "明天呢", "周一开始只在东门交接")
        second = sample("wechat:42", "明天呢？", "没问题")
        row = sample("wechat:2", "今天呢", "可以")
        parts = dict(train=[row], test=[held, second])
        self.assertEqual(validate_splits(parts), {"test": 1})
        with self.assertRaises(ValueError):
            validate_splits(dict(train=[held], test=[second]))
        row["prompt"][:0] = [dict(role="user", content="地点定了吗"),
                             dict(role="assistant", content="周一开始，只在东门交接。")]
        with self.assertRaises(ValueError):
            validate_splits(parts)

    @unittest.skipUnless(os.getenv("MINIME_TOKENIZER"), "需要本地 Qwen3 模板")
    def test_real_modes_and_truncation(self):
        tok = tokenizer(os.environ["MINIME_TOKENIZER"])
        prompt = [dict(role="user", content="先约上午？"), dict(role="assistant", content="可以"),
                  dict(role="user", content="上午不行，改下午两点。几点见？")]
        for reason in (None, "后面的约定更新了时间。"):
            data = encode(tok, prompt, "两点见。", 512, reasoning=reason)
            before = tok.apply_chat_template(prompt, add_generation_prompt=True,
                                             enable_thinking=reason is not None)
            if not isinstance(before, list):
                before = before["input_ids"]
            self.assertEqual(data["input_ids"][:len(before)], before)
            self.assertEqual(data["labels"][:len(before)], [-100] * len(before))
            prefix = f"<think>\n{reason}\n</think>\n\n" if reason else ""
            self.assertEqual(tok.decode(data["labels"][len(before):]), prefix+"两点见。"+tok.eos_token)
            with self.assertRaises(ValueError):
                encode(tok, prompt, "两点见。", len(data["labels"])-1, reasoning=reason)
        for reason in ("", " ", "提前</think>", "<|im_end|>"):
            with self.assertRaises(ValueError):
                encode(tok, prompt, "两点见。", 512, reasoning=reason)
