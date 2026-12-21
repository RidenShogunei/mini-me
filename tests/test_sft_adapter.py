"""Optional model smoke test: random weights, eval mode, no optimizer or backward."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_me.sft.adapter import settings, validate_launch


class LaunchTests(unittest.TestCase):
    def test_default_never_executes_and_requires_external_destination(self):
        args = settings(["--model", "base", "--samples", "s", "--review", "r", "--out", "out"])
        self.assertFalse(args.execute)
        with self.assertRaises(ValueError):
            validate_launch(args, {"cuda": True, "weights": True})
        with tempfile.TemporaryDirectory() as folder:
            args.out = Path(folder) / "adapter"
            with self.assertRaises(ValueError):
                validate_launch(args, {"cuda": False, "weights": True})
            with self.assertRaises(ValueError):
                validate_launch(args, {"cuda": True, "weights": False})

    @unittest.skipUnless(os.getenv("MINIME_SFT_SMOKE"), "需要本地训练依赖与分词器")
    def test_forward_only(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from mini_me.sft.preflight import check, encode, tokenizer
        from mini_me.sft.samples import build
        from mini_me.sft.adapter import attach, trainer
        from test_sft_samples import fixture, approve

        tok = tokenizer(Path(os.environ["MINIME_TOKENIZER"]))
        torch.manual_seed(42)
        base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=True))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pool = fixture(root)
            policy = approve(pool, {"wechat:1": "a", "wechat:2": "b", "wechat:4": "c",
                                    "wechat:5": "d", "wechat:6": "e", "chatgpt:c1": "b"})
            build(pool, policy, root / "samples")
            report, data = check(pool, policy, root / "samples", tok, 512)
            model = attach(base)
            trainable = [n for n, p in model.named_parameters() if p.requires_grad]
            self.assertTrue(trainable)
            self.assertTrue(all("lora_" in name for name in trainable))
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            with patch("transformers.Trainer.train", side_effect=AssertionError("不得训练")):
                runner = trainer(model, tok, data, root / "scratch", cpu=True)
                self.assertEqual(len(runner.train_dataset), report["splits"]["train"]["rows"])
                self.assertEqual(len(runner.eval_dataset), report["splits"]["validation"]["rows"])
                long = encode(tok, [dict(role="user", content="合成的长输入" * 10)], "嗯", 512)
                batch = runner.data_collator(data["train"] + [long])
                self.assertTrue((batch["attention_mask"] == 0).any())
                self.assertTrue((batch["labels"][batch["attention_mask"] == 0] == -100).all())
                model.eval()
                with torch.no_grad():
                    full = {k: torch.tensor([v]) for k, v in long.items()}
                    suffix = runner.data_collator([long])
                    self.assertTrue(torch.equal(suffix["input_ids"], full["input_ids"]))
                    self.assertEqual(suffix["logits_to_keep"],
                                     (full["labels"] != -100).sum().item() + 1)
                    torch.testing.assert_close(model(**full).loss, model(**suffix).loss)
                    loss = model(**batch).loss
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNone(runner.optimizer)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

    @unittest.skipUnless(os.getenv("MINIME_QLORA_SMOKE"), "需要 CUDA 和本地 QLoRA 依赖")
    def test_nf4_gpu_forward_only(self):
        import torch
        import bitsandbytes as bnb
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from mini_me.sft.adapter import _base, trainer
        from mini_me.sft.preflight import encode, tokenizer

        self.assertTrue(torch.cuda.is_available())
        tok = tokenizer(Path(os.environ["MINIME_TOKENIZER"]))
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = Qwen3Config(
                vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
            Qwen3ForCausalLM(config).save_pretrained(root / "tiny", safe_serialization=True)
            model = _base(root / "tiny")
            quant = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
            self.assertTrue(quant and all(m.weight.quant_state.quant_type == "nf4" for m in quant))
            model.eval()
            before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
            self.assertTrue(any("lora_" in n for n in before))
            self.assertTrue(all(p.is_cuda for p in model.parameters()))
            data = {"train": [encode(tok, [dict(role="user", content="明天要去吗")], "有空就去", 512)],
                    "validation": [encode(tok, [dict(role="user", content="几点走")], "八点", 512)]}
            with patch("transformers.Trainer.train", side_effect=AssertionError("不得训练")):
                runner = trainer(model, tok, data, root / "scratch")
                batch = runner.data_collator(data["train"]).to("cuda")
                with torch.no_grad():
                    loss = model(**batch).loss
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNone(runner.optimizer)
            for name, p in model.named_parameters():
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(before[name], p.detach().cpu()))
