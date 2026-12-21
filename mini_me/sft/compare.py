"""Compare one local NF4 base to the same model with its verified adapter enabled."""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .adapter import quantized
from .heldout import cases, distractors, overlap, summary, validation_metrics
from .multiturn import read_context
from .preflight import check, tokenizer, tokenizer_id
from .samples import digest
from .sources import load, read_checked


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def store(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def resolve(args, tok, *, split="test"):
    pool = load(args.wechat, args.chatgpt, args.history)
    policy = read(args.review)
    train = read(args.adapter / "run.json")
    preflight, datasets = check(pool, policy, args.samples, tok, args.limit)
    if ("test" in datasets or train["training"] is not True
            or train["manifest"] != preflight["manifest"]
            or train["tokenizer"] != tokenizer_id(args.model)
            or train["max_length"] != args.limit
            or _digest(args.adapter / "adapter_model.safetensors") != train["adapter"]
            or _digest(args.adapter / "adapter_config.json") != train["adapter_config"]):
        raise ValueError("适配器、基座模板或留出数据发生变化")
    files = [p for p in args.model.iterdir() if p.suffix in {".json", ".safetensors"}]
    if {p.name: _digest(p) for p in files} != train["base"]:
        raise ValueError("基座文件与训练时不同")
    manifest = read(args.samples / "manifest.json")
    index = read_checked(args.samples / "index.jsonl", manifest["checksums"]["index.jsonl"])
    prefixes = {}
    if args.context:
        checksum, prefixes = read_context(args.context, index)
        if train.get("context_sha256") != checksum:
            raise ValueError("评估与训练的多轮来源不同")
    held = cases(tok, pool, index, args.limit, split=split, prefixes=prefixes)
    if len(held) != train["splits"][split]["rows"]:
        raise ValueError("评估条数不符")
    return held, train


def load_pair(base, adapter):
    from peft import PeftModel
    model = PeftModel.from_pretrained(quantized(base), adapter, is_trainable=False,
                                      local_files_only=True)
    model.eval()
    model.requires_grad_(False)
    return model


def chunks(prompts, max_new):
    """Batch by prompt length alone. Use identical batch boundaries for each side."""
    batch = []
    for ref, ids in sorted(prompts.items(), key=lambda x: (len(x[1]), x[0])):
        size = len(batch) + 1
        if batch and (size > 32 or size * len(ids) > 4096 or size * (len(ids) + max_new) > 8500):
            yield batch
            batch = []
        batch.append(ref)
    if batch:
        yield batch


def decode(model, tok, prompts, max_new, *, logits_processor=None, sample=False, stopping_criteria=None):
    import torch
    from transformers import GenerationConfig, __version__

    width = max(map(len, prompts))
    pad, eos = tok.pad_token_id, tok.eos_token_id
    ids = [[pad] * (width - len(p)) + list(p) for p in prompts]
    masks = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    config = GenerationConfig(pad_token_id=pad, eos_token_id=list(dict.fromkeys([eos, pad])),
                              do_sample=sample, max_new_tokens=max_new, use_cache=True,
                              **({"temperature": 0.7, "top_p": 1.0, "top_k": 0} if sample else {}))
    # Transformers 5 removes the use_model_defaults keyword.
    defaults = {"use_model_defaults": False} if __version__.startswith("4.") else {}
    output = model.generate(input_ids=torch.tensor(ids, device=model.device),
                            attention_mask=torch.tensor(masks, device=model.device),
                            generation_config=config, **defaults,
                            logits_processor=logits_processor, stopping_criteria=stopping_criteria)
    replies = []
    for seq in output[:, width:].tolist():
        end = next((i for i, v in enumerate(seq) if v in (pad, eos)), len(seq))
        replies.append(dict(text=tok.decode(seq[:end], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False),
                            ended=end < len(seq), generated_tokens=end))
    return replies


def safe_decode(model, tok, batch, max_new):
    import torch
    try:
        return decode(model, tok, batch, max_new)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    return (safe_decode(model, tok, batch[:mid], max_new)
            + safe_decode(model, tok, batch[mid:], max_new))


def losses(model, prompt, target):
    """Teacher-forced natural-log losses for body + EOS and body alone."""
    import torch
    from torch.nn.functional import cross_entropy
    ids = torch.tensor([prompt + target], device=model.device)
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(target)).logits
    loss = cross_entropy(logits[0].float(), ids[0, -len(target):], reduction="none")
    full, body = torch.stack([loss.sum(), loss[:-1].sum()]).tolist()
    if not math.isfinite(full + body):
        raise ValueError("测试损失非有限")
    return full, body


def score_row(model, row, prompts, paired):
    full, body = losses(model, row.prompt, row.response)
    other = None
    if row.ref in paired:
        other = losses(model, prompts[paired[row.ref]], row.response)[1]
    return dict(nll=full, body=body, other_body=other)


def validate(model, examples):
    prompts = {r.ref: r.prompt for r in examples}
    paired = distractors(examples)
    rows = []
    for row in examples:
        score = score_row(model, row, prompts, paired)
        other = score["other_body"]
        rows.append(dict(ref=row.ref, group=row.group, kind=row.kind,
                         body_nll=score["body"] / (len(row.response) - 1),
                         preferred=None if other is None else score["body"] < other))
    return rows


def compare(model, tok, examples, out, max_new, baseline=False):
    import torch

    prompts = {r.ref: r.prompt for r in examples}
    paired = distractors(examples)
    results = {r.ref: dict(ref=r.ref, source=r.source, kind=r.kind, group=r.group,
                          reference=r.text, target_tokens=len(r.response),
                          other_ref=paired.get(r.ref)) for r in examples}
    for side in ("base", "tuned"):
        started = time.monotonic()
        if baseline:
            model.set_adapter("previous" if side == "base" else "default")
        ctx = model.disable_adapter() if side == "base" and not baseline else nullcontext()
        with ctx:
            torch.cuda.empty_cache()
            done = 0
            for i, refs in enumerate(chunks(prompts, max_new)):
                path = out / f"{side}-generation-{i:04}.json"
                if not path.exists():
                    values = safe_decode(model, tok, [prompts[r] for r in refs], max_new)
                    store(path, dict(zip(refs, values, strict=True)))
                batch = read(path)
                if list(batch) != refs:
                    raise ValueError("生成缓存与测试顺序不同")
                for ref in refs:
                    results[ref][side] = batch[ref]
                done += len(refs)
                print(side, "generate", done, len(prompts), round(time.monotonic() - started), flush=True)

            # References enter only here, never during free generation.
            for start in range(0, len(examples), 25):
                rows = examples[start:start + 25]
                path = out / f"{side}-scores-{start:04}.json"
                if not path.exists():
                    scores = {r.ref: score_row(model, r, prompts, paired) for r in rows}
                    store(path, scores)
                scores = read(path)
                if list(scores) != [r.ref for r in rows]:
                    raise ValueError("评分缓存与测试顺序不同")
                for r in rows:
                    reply = results[r.ref][side]
                    reply.update(scores[r.ref], overlap=overlap(reply["text"], r.text))
                print(side, "score", start + len(rows), len(prompts),
                      round(time.monotonic() - started), flush=True)
    return list(results.values())


def options():
    parser = argparse.ArgumentParser(description="仅用留出集对比本地基座与已保存的适配器")
    for option in ("model", "adapter", "review", "samples", "out", "wechat", "chatgpt"):
        parser.add_argument("--" + option, type=Path, required=option not in {"wechat", "chatgpt"})
    parser.add_argument("--history", action="append", default=[], type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--baseline-adapter", type=Path, help="显式指定有权重的对照模型")
    parser.add_argument("--limit", type=int, default=2048)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probe", action="store_true", help="额外做合成的远距离条件选择检查")
    modes.add_argument("--validation-only", action="store_true", help="只计算验证集原话和错配前文损失")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import set_seed

    args = options()
    dest = args.out.resolve()
    if dest.exists() or dest.is_relative_to(REPO):
        raise FileExistsError("需要仓库外的新目录")
    tok = tokenizer(args.model)
    split = "validation" if args.validation_only else "test"
    examples, trained = resolve(args, tok, split=split)
    if not args.validation_only and (args.max_new_tokens < 1 or max(len(r.prompt) for r in examples)
            + max(args.max_new_tokens, max(len(r.response) for r in examples)) > args.limit):
        raise ValueError("生成长度或上下文不足")
    identity = dict(manifest=trained["manifest"], adapter=trained["adapter"],
                    tokenizer=trained["tokenizer"], base=digest(trained["base"]),
                    split=split, greedy=not args.validation_only, thinking=False,
                    max_new_tokens=0 if args.validation_only else args.max_new_tokens,
                    code=_digest(Path(__file__)), metrics=_digest(Path(__file__).with_name("heldout.py")),
                    seed=42)
    if args.context:
        identity["context_sha256"] = trained["context_sha256"]
    if args.baseline_adapter:
        baseline = read(args.baseline_adapter / "run.json")
        if (baseline["base"] != trained["base"] or baseline["manifest"] != trained["manifest"]
                or baseline["tokenizer"] != trained["tokenizer"]
                or baseline["adapter"] != _digest(args.baseline_adapter / "adapter_model.safetensors")
                or baseline["adapter_config"] != _digest(args.baseline_adapter / "adapter_config.json")):
            raise ValueError("对照适配器或训练快照不匹配")
        identity["baseline_adapter"] = baseline["adapter"]
    scratch = dest.parent / (dest.name + "-pending")
    scratch.mkdir(parents=True, exist_ok=True)
    marker = scratch / "identity.json"
    if marker.exists():
        if read(marker) != identity:
            raise ValueError("未完成的评测来自其他版本")
    elif any(scratch.iterdir()):
        raise ValueError("未知临时目录")
    else:
        store(marker, identity)
    set_seed(42)
    model = load_pair(args.model, args.adapter)
    if args.baseline_adapter:
        model.load_adapter(args.baseline_adapter, adapter_name="previous", is_trainable=False,
                           local_files_only=True)
        model.eval()
    dtype = torch.bfloat16 if trained["settings"]["bf16"] else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        if args.validation_only:
            rows = validate(model, examples)
            metrics = validation_metrics(rows)
            store(scratch / "scores.json", rows)
            store(scratch / "summary.json", dict(metrics=metrics, evaluation=identity,
                                                scores_sha256=_digest(scratch / "scores.json")))
            scratch.rename(dest)
            print(json.dumps(metrics), flush=True)
            return
        results = compare(model, tok, examples, scratch, args.max_new_tokens,
                          baseline=bool(args.baseline_adapter))
    stats = summary(results)
    store(scratch / "pairs.json", results)
    store(scratch / "summary.json", dict(metrics=stats, evaluation=identity, training=False,
                                         pairs_sha256=_digest(scratch / "pairs.json")))
    scratch.rename(dest)
    print(json.dumps(stats["all"], ensure_ascii=False), flush=True)
    if args.probe:
        from .context_probe import run
        run(model, tok, dest, dtype)


if __name__ == "__main__":
    main()
