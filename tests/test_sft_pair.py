"""All reference and generated answers are synthetic."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_me.sft.compare import chunks, compare, losses
from mini_me.sft.context_probe import PROBLEMS, probe_ids
from mini_me.sft.heldout import Case, distractors, normalized, overlap, summary


def fixture():
    return [
        Case("codex:one", "judgment", "a", (1, 2), (7, 9, 0), "明天"),
        Case("codex:two", "judgment", "b", (1, 4, 2), (6, 8, 0), "今天"),
        Case("wechat:one", "style", "c", (1, 3, 2), (5, 0), "好"),
    ]


class PairTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MINIME_TOKENIZER"), "需要离线 Qwen3 分词器")
    def test_context_probe_preserves_constraint_and_options(self):
        from mini_me.sft.preflight import tokenizer
        tok = tokenizer(Path(os.environ["MINIME_TOKENIZER"]))
        for length in (512, 2048, 4096, 8192):
            for task, a, b, left, right in PROBLEMS:
                for condition in (a, b):
                    ids = probe_ids(tok, task, condition, [left, right], length)
                    self.assertEqual(len(ids), length)
                    text = tok.decode(ids)
                    for phrase in (condition, left, right):
                        self.assertIn(phrase, text)

    def test_lexical_and_groups(self):
        self.assertEqual(overlap("", "你好"), 0.0)
        self.assertEqual(overlap("明天", "今天"), .5)
        self.assertEqual(overlap("工 作", "工作"), 1)
        self.assertEqual(normalized("４Ｋ"), "4k")
        self.assertEqual(distractors(fixture()), {"codex:one": "codex:two", "codex:two": "codex:one"})
        batch = list(chunks({r.ref: r.prompt for r in fixture()}, 192))
        self.assertEqual(batch, [["codex:one", "codex:two", "wechat:one"]])

    @unittest.skipUnless(os.getenv("MINIME_SFT_SMOKE"), "需要本地 PyTorch")
    def test_prompt_isolation_scoring_and_resumption(self):
        from contextlib import nullcontext, redirect_stdout
        from io import StringIO

        class Fake:
            def disable_adapter(self):
                return nullcontext()

        prompts = [[r.prompt for r in fixture()]]
        seen = []

        def fake_decode(model, tok, batch, max_new):
            seen.append(batch)
            return [dict(text="今天", ended=True, generated_tokens=2) for _ in batch]

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            with patch("mini_me.sft.compare.safe_decode", side_effect=fake_decode), patch(
                "mini_me.sft.compare.losses", return_value=(3., 2.)
            ):
                first = compare(Fake(), None, fixture(), Path(folder), 192)
                replay = compare(Fake(), None, fixture(), Path(folder), 192)
        self.assertEqual(seen, prompts * 2)
        self.assertEqual(first, replay)
        stats = summary(first)
        self.assertEqual(stats["all"]["groups"], 3)
        self.assertEqual(stats["all"]["base"]["nll"], 9 / 8)
        self.assertEqual(stats["all"]["base"]["paired_context"], 2)
        self.assertEqual(stats["judgment"]["higher_overlap"], 0)
        self.assertEqual(stats["style"]["lower_nll"], 0)

    @unittest.skipUnless(os.getenv("MINIME_SFT_SMOKE"), "需要本地 PyTorch")
    def test_likelihood_aligned_with_first_target_and_eos(self):
        import torch
        from transformers import Qwen3ForCausalLM, Qwen3Config

        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=16, hidden_size=32,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, num_hidden_layers=1, pad_token_id=0, eos_token_id=0)).eval()
        with torch.inference_mode():
            for r in fixture():
                total, body = losses(model, r.prompt, r.response)
                for target, nll in ((r.response, total), (r.response[:-1], body)):
                    ids = torch.tensor([r.prompt + target])
                    labels = ids.clone()
                    labels[:, :len(r.prompt)] = -100
                    expected = model(input_ids=ids, labels=labels).loss.item() * len(target)
                    self.assertAlmostEqual(expected, nll, places=5)
