"""All reference and generated answers are synthetic."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_me.sft.compare import chunks, compare, decode, losses, validate
from mini_me.sft.context_probe import PROBLEMS, last_logits, probe_ids
from mini_me.sft.heldout import (
    Case, cases, describe, distractors, normalized, overlap, summary, validation_metrics,
)
from mini_me.sft.results import read, store


def fixture():
    return [
        Case("codex:one", "judgment", "a", (1, 2), (7, 9, 0), "明天"),
        Case("codex:two", "judgment", "b", (1, 4, 2), (6, 8, 0), "今天"),
        Case("wechat:one", "style", "c", (1, 3, 2), (5, 0), "好"),
    ]


class PairTests(unittest.TestCase):
    def test_failed_result_serialization_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "probe.json"
            store(path, {"结果": 1})
            with self.assertRaises(ValueError):
                store(path, {"结果": math.nan})
            self.assertEqual(read(path), {"结果": 1})
            self.assertFalse(path.with_suffix(".partial").exists())

    @unittest.skipUnless(os.getenv("MINIME_SFT_SMOKE"), "需要本地 Transformers")
    def test_greedy_generation_overrides_model_sampling_defaults(self):
        from types import SimpleNamespace
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=16, hidden_size=32,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, num_hidden_layers=1, pad_token_id=0, eos_token_id=2)).eval()
        model.generation_config.do_sample = True
        model.generation_config.temperature = 0.6
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2, decode=lambda ids, **kw: str(ids))
        with patch("torch.multinomial", side_effect=AssertionError("Unexpected sampling")):
            replies = decode(model, tokenizer, [[1, 3], [1]], 3)
        self.assertEqual(len(replies), 2)

    @unittest.skipUnless(os.getenv("MINIME_SFT_SMOKE"), "需要本地 Transformers")
    def test_sample_generation_uses_untruncated_temperature_sampling(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        import transformers

        model = SimpleNamespace(device="cpu", generate=Mock(return_value=torch.tensor([[1, 3, 2]])))
        tok = SimpleNamespace(pad_token_id=0, eos_token_id=2, decode=lambda ids, **kw: str(ids))
        decode(model, tok, [[1, 3]], 192, sample=True)
        args = model.generate.call_args.kwargs
        cfg = args["generation_config"]
        self.assertTrue(cfg.do_sample)
        self.assertEqual((cfg.temperature, cfg.top_p, cfg.top_k), (0.7, 1.0, 0))
        if transformers.__version__.startswith("4."):
            self.assertFalse(args["use_model_defaults"])
        else:
            self.assertNotIn("use_model_defaults", args)

    def test_selection_excludes_eos_and_uses_equal_answer_weight(self):
        # Each judgment receives a matched and a mismatched prompt. Style has no match.
        values = [(7, 4), (8, 5), (10, 8), (4, 3), (4, 1)]
        with patch("mini_me.sft.compare.losses", side_effect=values):
            rows = validate(None, fixture())
        self.assertEqual([r["body_nll"] for r in rows], [2, 4, 1])
        self.assertEqual([r["preferred"] for r in rows], [True, False, None])
        stats = validation_metrics(rows)
        self.assertAlmostEqual(stats["score"], 2.2)
        self.assertEqual((stats["paired"], stats["preferred"]), (2, 1))
        with self.assertRaises(ValueError):
            validation_metrics(rows[:2])
        with self.assertRaises(ValueError):
            cases(None, None, [], 128, split="train")
        with self.assertRaisesRegex(ValueError, "评估集为空"):
            cases(None, None, [{"split": "test"}], 128, split="validation")

    def test_describe_separates_body_mass_eos_truncation_and_context_pairs(self):
        rows = [
            dict(
                ref="a", source="wx", kind="judgment", group="g1",
                reference="完整回答", target_tokens=4,
                base=dict(text="生成一", nll=4.0, body=3.0, other_body=2.0, overlap=0.5, ended=True),
                tuned=dict(text="生成二", nll=2.0, body=1.0, other_body=3.0, overlap=0.75, ended=False),
            ),
            dict(
                ref="b", source="wx", kind="judgment", group="g2",
                reference="另一答", target_tokens=2,
                base=dict(text=" ", nll=2.0, body=1.0, other_body=None, overlap=0.0, ended=True),
                tuned=dict(text="另一答", nll=2.0, body=1.5, other_body=None, overlap=1.0, ended=True),
            ),
        ]
        stats = describe(rows)
        self.assertAlmostEqual(stats["base"]["nll"], (4.0 + 2.0) / 6)
        self.assertAlmostEqual(stats["base"]["body_ppl"], math.exp(4.0 / (6 - 2)))
        self.assertEqual(stats["base"]["truncated"], 0)
        self.assertEqual(stats["tuned"]["truncated"], 1)
        self.assertEqual(stats["base"]["empty"], 1)
        self.assertEqual(stats["base"]["paired_context"], 1)
        self.assertEqual(stats["base"]["preferred_context"], 0)
        self.assertEqual(stats["tuned"]["preferred_context"], 1)
        self.assertEqual(stats["lower_nll"], 1)
        self.assertEqual(stats["higher_overlap"], 2)

    def test_chunks_use_identical_boundaries_by_length_ref_and_budget(self):
        short = {f"s{i:02d}": (0,) for i in range(33)}
        by_count = [list(b) for b in chunks(short, 64)]
        self.assertEqual(len(by_count), 2)
        self.assertEqual(len(by_count[0]), 32)
        self.assertEqual(len(by_count[1]), 1)

        long_ref = (99,) * 2049
        heavy = {"alpha": long_ref, "beta": long_ref}
        self.assertEqual(list(chunks(heavy, 192)), [["alpha"], ["beta"]])

        width = 100
        max_new = 192
        budget = width + max_new
        limit = 8500 // budget
        refs = {f"k{i:02d}": tuple(range(width)) for i in range(limit + 1)}
        batches = list(chunks(refs, max_new))
        self.assertGreater(len(batches), 1)
        self.assertEqual(sum(len(b) for b in batches), limit + 1)
        self.assertLessEqual(max(len(b) for b in batches), limit)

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
            tokens = [1, 3, 5, 6, 2, 9, 2]
            expected = model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0, -1]
            for block in (1, 3, len(tokens)):
                torch.testing.assert_close(last_logits(model, tokens, block), expected)
            for r in fixture():
                total, body = losses(model, r.prompt, r.response)
                for target, nll in ((r.response, total), (r.response[:-1], body)):
                    ids = torch.tensor([r.prompt + target])
                    labels = ids.clone()
                    labels[:, :len(r.prompt)] = -100
                    expected = model(input_ids=ids, labels=labels).loss.item() * len(target)
                    self.assertAlmostEqual(expected, nll, places=5)
