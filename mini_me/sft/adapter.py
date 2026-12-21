"""Explicit offline QLoRA entry. Preview is the default. Never called by data preparation."""

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .preflight import check, tokenizer, tokenizer_id
from .recipe import resample
from .samples import digest, plan
from .sources import load

LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            target_modules="all-linear", task_type="CAUSAL_LM")


def settings(argv=None):
    p = argparse.ArgumentParser(description="本地 Qwen3 QLoRA 入口，默认仅预检")
    for name in ("wechat", "chatgpt", "samples", "review", "model", "out"):
        p.add_argument("--" + name, type=Path, required=name not in {"wechat", "chatgpt"})
    p.add_argument("--history", type=Path, action="append", default=[])
    p.add_argument("--context", type=Path, help="按冻结索引排序的多轮前文文件")
    p.add_argument("--limit", type=int, default=2048)
    recipe = p.add_mutually_exclusive_group()
    recipe.add_argument("--judgment-percent", type=int, help="只对训练分区重新抽样，默认沿用原样本")
    recipe.add_argument("--v7", type=Path, help="核验并使用混合模板快照")
    p.add_argument("--source-model", type=Path, help="先用原分词器核验 V7，再用目标模板重新编码")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--execute", action="store_true", help="显式启动一次训练")
    return p.parse_args(argv)


def resources(model):
    import torch
    cuda = torch.cuda.is_available()
    return {"cuda": cuda, "cuda_build": torch.version.cuda,
            "free_bytes": torch.cuda.mem_get_info()[0] if cuda else 0,
            "weights": any(model.glob("*.safetensors"))}


def validate_launch(args, state):
    if (args.out.resolve().is_relative_to(REPO) or args.out.exists()
            or args.out.resolve().is_relative_to(args.model.resolve())
            or args.out.resolve().is_relative_to(args.samples.resolve())):
        raise ValueError("输出必须是仓库、模型和数据快照以外的新目录")
    if not state["cuda"] or not state["weights"]:
        raise ValueError("实际训练需要 CUDA 和本地 safetensors 基座")


def attach(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(**LORA))


def completion_batch(batch):
    """Project only the supervised suffix, with its one-token causal shift."""
    labels = batch["labels"]
    if len(labels) != 1:
        return batch
    positions = (labels[0] != -100).nonzero().flatten()
    if not len(positions) or positions[0].item() == 0:
        raise ValueError("缺少监督目标或前文")
    start = positions[0].item() - 1
    # The full prompt participates in attention. Only the vocabulary projection
    # and shifted labels omit positions whose loss was already masked out.
    batch["labels"] = labels[:, start:].contiguous()
    batch["logits_to_keep"] = labels.shape[1] - start
    return batch


def trainer(model, tok, data, work, *, cpu=False, learning_rate=1e-4):
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    bf16 = not cpu and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(work), report_to="none", push_to_hub=False, save_strategy="no",
        use_cpu=cpu, bf16=bf16, fp16=not cpu and not bf16, seed=42, learning_rate=learning_rate,
        num_train_epochs=1, gradient_accumulation_steps=8, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, eval_strategy="epoch", prediction_loss_only=True,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, dataloader_pin_memory=not cpu, optim="adamw_torch",
        logging_steps=10, logging_first_step=True, disable_tqdm=True, logging_nan_inf_filter=False)
    pad = DataCollatorForSeq2Seq(tokenizer=tok, label_pad_token_id=-100, padding=True)

    def collator(rows):
        batch = pad(rows)
        return completion_batch(batch) if model.config.model_type in {"qwen3", "qwen3_5_text"} else batch

    return Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                   data_collator=collator, processing_class=tok)


def quantized(path, *, training=False):
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    family = json.loads((Path(path) / "config.json").read_text("utf8"))["model_type"]
    if family == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM
        model, info = Qwen3_5ForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            quantization_config=quant, device_map={"": 0}, dtype=dtype,
            output_loading_info=True, attn_implementation="sdpa")
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("文本模型权重不完整")
        # Keep tied embedding/output weights in BF16 on 8 GiB cards.
        model.requires_grad_(False)
        model.config.use_cache = False
        if training:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        quantization_config=quant, device_map={"": 0}, dtype=dtype)
    model.config.use_cache = False
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=training,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})


def _base(path):
    return attach(quantized(path, training=True))


def _verify(args, tok):
    pool = load(args.wechat, args.chatgpt, args.history)
    policy = json.loads(args.review.read_text("utf-8-sig"))
    if args.v7:
        from .v7 import verify
        report, data = verify(args.v7, pool, policy, args.samples, args.context, tok,
                              args.limit, tokenizer_id(args.model), source_model=args.source_model)
    else:
        report, data = check(pool, policy, args.samples, tok, args.limit, context=args.context)
    if args.judgment_percent is not None:
        manifest = json.loads((args.samples / "manifest.json").read_text("utf8"))
        if digest(manifest) != report["manifest"]:
            raise ValueError("配比预检期间快照发生变化")
        rows, _ = plan(pool, policy, manifest["seed"])
        train = [r for split, _, r in rows if split == "train"]
        data, report["recipe"] = resample(data, train, args.judgment_percent)
    report["learning_rate"] = args.learning_rate
    return report, data


def main(argv=None):
    args = settings(argv)
    if args.source_model and not args.v7:
        raise ValueError("指定源分词器时必须提供 V7 快照")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("学习率应为有限正数")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    tok = tokenizer(args.model)
    report, data = _verify(args, tok)
    state = resources(args.model)
    report.update(resources=state, tokenizer=tokenizer_id(args.model), lora=LORA)
    if not args.execute:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    validate_launch(args, state)
    import torch
    from transformers import TrainerCallback, set_seed

    class RunProgress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm", "eval_loss"):
                if name in (logs or {}) and not math.isfinite(float(logs[name])):
                    raise ValueError("损失或梯度非有限")
            print(json.dumps(dict(step=state.global_step, total=state.max_steps,
                                  peak_mib=torch.cuda.max_memory_allocated() // 1048576,
                                  **{k: v for k, v in (logs or {}).items()
                                     if k in ("loss", "eval_loss", "grad_norm", "learning_rate")})),
                  flush=True)

    set_seed(42)
    base_files = sorted(p for p in args.model.glob("*") if p.suffix in {".json", ".safetensors"})
    report.update(base={p.name: _digest(p) for p in base_files},
                  packages={n: importlib.metadata.version(n) for n in
                            ["torch", "peft", "bitsandbytes", "transformers", "accelerate"]},
                  git=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                              text=True).strip())
    model = _base(args.model)
    if len(tok) > model.get_input_embeddings().num_embeddings:
        raise ValueError("基座词表小于分词器")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        stage = Path(folder) / "adapter"
        runner = trainer(model, tok, data, Path(folder) / "work", learning_rate=args.learning_rate)
        runner.add_callback(RunProgress())
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n for n, _ in trainable):
            raise ValueError("可训练参数范围异常")
        report.update(trainable=sum(p.numel() for _, p in trainable),
                      settings=dict(seed=runner.args.seed, lr=runner.args.learning_rate,
                                    epochs=runner.args.num_train_epochs,
                                    accumulation=runner.args.gradient_accumulation_steps,
                                    batch=runner.args.per_device_train_batch_size,
                                    bf16=runner.args.bf16, quantization="NF4-double"))
        # Catch a changed review or withdrawal during model loading.
        fresh, _ = _verify(args, tok)
        if (fresh["manifest"] != report["manifest"] or report["tokenizer"] != tokenizer_id(args.model)
                or fresh.get("recipe") != report.get("recipe")
                or fresh.get("context_sha256") != report.get("context_sha256")):
            raise ValueError("数据快照或模板已变更")
        result = runner.train()
        validation = [x["eval_loss"] for x in runner.state.log_history if "eval_loss" in x]
        if not validation or not math.isfinite(result.training_loss):
            raise ValueError("缺少完整训练和验证结果")
        report.update(validation_loss=validation[-1], seconds=result.metrics["train_runtime"],
                      peak_bytes=torch.cuda.max_memory_allocated(), log=runner.state.log_history)
        model.save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        report.update(training=True, steps=result.global_step, loss=result.training_loss,
                      adapter=_digest(stage / "adapter_model.safetensors"),
                      adapter_config=_digest(stage / "adapter_config.json"))
        (stage / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("SFT 未完成，错误类型 " + type(exc).__name__) from None
