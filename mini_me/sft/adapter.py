"""Explicit offline QLoRA entry. Preview is the default. Never called by data preparation."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import tempfile
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .preflight import check, tokenizer, tokenizer_id
from .sources import load

LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            target_modules="all-linear", task_type="CAUSAL_LM")


def settings(argv=None):
    p = argparse.ArgumentParser(description="本地 Qwen3 QLoRA 入口，默认仅预检")
    for name in ("wechat", "chatgpt", "samples", "review", "model", "out"):
        p.add_argument("--" + name, type=Path, required=name not in {"wechat", "chatgpt"})
    p.add_argument("--history", type=Path, action="append", default=[])
    p.add_argument("--limit", type=int, default=2048)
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


def trainer(model, tok, data, work, *, cpu=False):
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    bf16 = not cpu and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(work), report_to="none", push_to_hub=False, save_strategy="no",
        use_cpu=cpu, bf16=bf16, fp16=not cpu and not bf16, seed=42, learning_rate=1e-4,
        num_train_epochs=1, gradient_accumulation_steps=8, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, eval_strategy="epoch", prediction_loss_only=True,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, dataloader_pin_memory=not cpu, optim="adamw_torch")
    collator = DataCollatorForSeq2Seq(tokenizer=tok, label_pad_token_id=-100, padding=True)
    return Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                   data_collator=collator, processing_class=tok)


def _base(path):
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        quantization_config=quant, device_map={"": 0}, dtype=dtype)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return attach(model)


def _verify(args, tok):
    pool = load(args.wechat, args.chatgpt, args.history)
    policy = json.loads(args.review.read_text("utf-8-sig"))
    return check(pool, policy, args.samples, tok, args.limit)


def main(argv=None):
    args = settings(argv)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    tok = tokenizer(args.model)
    report, data = _verify(args, tok)
    state = resources(args.model)
    report.update(resources=state, tokenizer=tokenizer_id(args.model), lora=LORA)
    if not args.execute:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    validate_launch(args, state)
    from transformers import set_seed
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
        runner = trainer(model, tok, data, Path(folder) / "work")
        # Catch a changed review or withdrawal during model loading.
        fresh, _ = _verify(args, tok)
        if fresh["manifest"] != report["manifest"] or report["tokenizer"] != tokenizer_id(args.model):
            raise ValueError("数据快照或模板已变更")
        result = runner.train()
        model.save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        report.update(training=True, steps=result.global_step, loss=result.training_loss,
                      adapter=_digest(stage / "adapter_model.safetensors"))
        (stage / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(args.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("SFT 未完成，错误类型 " + type(exc).__name__) from None
