"""Synthetic checks for masking, source drift and model-specific templates."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from test_sft_samples import approve, fixture
from mini_me.sft.preflight import check, encode, tokenizer
from mini_me.sft.samples import build
from mini_me.sft.sources import read_checked
from mini_me.clean.pipeline import _digest


class CharTokenizer:
    eos_token = "!"
    eos_token_id = ord("!")
    pad_token_id = 0
    chat_template = "synthetic"
    model_max_length = 4096

    def apply_chat_template(self, messages, *, tokenize, enable_thinking, add_generation_prompt):
        assert not tokenize and not enable_thinking
        text = "".join(m["role"] + ":" + m["content"] + "!\n" for m in messages)
        return text + ("assistant:" if add_generation_prompt else "")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


PROMPT = [dict(role="user", content="下周能发吗"), dict(role="assistant", content="先试一轮"),
          dict(role="user", content="测试还没跑呢？")]
ANSWER = "先跑回归。\n再决定要不要发"


class MaskTests(unittest.TestCase):
    def verify(self, tok):
        data = encode(tok, PROMPT, ANSWER, 2048)
        visible = [y for y in data["labels"] if y != -100]
        self.assertEqual(visible, data["input_ids"][-len(visible):])
        self.assertEqual(tok.decode(visible), ANSWER + tok.eos_token)
        self.assertEqual(visible.count(tok.eos_token_id), 1)
        self.assertIn("先试一轮", tok.decode(data["input_ids"][:-len(visible)]))
        with self.assertRaises(ValueError):
            encode(tok, PROMPT, ANSWER, len(data["input_ids"]) - 1)

    def test_target_only_and_no_truncation(self):
        self.verify(CharTokenizer())
        for answer in (" ", "坏!答案"):
            with self.assertRaises(ValueError):
                encode(CharTokenizer(), PROMPT, answer, 1024)

    @unittest.skipUnless(os.getenv("MINIME_TOKENIZER"), "需要离线 Qwen3 分词器")
    def test_real_tokenizer(self):
        self.verify(tokenizer(Path(os.environ["MINIME_TOKENIZER"])))

    def test_reject_template_mutating_answer(self):
        class Changed(CharTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                text = super().apply_chat_template(*args, **kwargs)
                return text if kwargs["add_generation_prompt"] else text.replace(ANSWER, "模型改写")
        with self.assertRaises(ValueError):
            encode(Changed(), PROMPT, ANSWER, 2048)

    def test_revalidate_approval_index_content_and_heldout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = fixture(root)
            policy = approve(pool, {"wechat:1": "a", "wechat:4": "b", "chatgpt:c1": "c"})
            out = root / "snapshot"
            meta = build(pool, policy, out)
            check_data = lambda: check(pool, policy, out, CharTokenizer(), 512)
            report, datasets = check_data()
            self.assertEqual(set(datasets), {"train", "validation"})
            self.assertEqual(report["splits"]["test"]["rows"], 1)
            self.assertFalse(report["training"])
            policy["decisions"][0]["status"] = "revoked"
            with self.assertRaises(ValueError):
                check_data()
            policy["decisions"][0]["status"] = "approved"
            path = out / "train.jsonl"
            malicious, = read_checked(path, meta["checksums"]["train.jsonl"])
            malicious["completion"][0]["content"] = "伪造文字"
            path.write_text(json.dumps(malicious) + "\n", encoding="utf8")
            meta["checksums"]["train.jsonl"] = _digest(path)
            (out / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
            with self.assertRaises(ValueError):
                check_data()
