"""Rebuild the sample plan and prove that only the final reply plus EOS is supervised."""

import json
from pathlib import Path

from mini_me.clean.pipeline import _digest
from .samples import SCHEMA, SPLITS, digest, example, plan
from .sources import read_checked
from .multiturn import fitted_prompt, read_context


def tokenizer(path):
    from transformers import AutoTokenizer
    path = Path(path).resolve(strict=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if not tok.chat_template or tok.eos_token_id is None or tok.pad_token_id is None:
        raise ValueError("分词器缺少聊天模板或必要标记")
    return tok


def tokenizer_id(path):
    files = ["tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
             "special_tokens_map.json", "added_tokens.json"]
    return digest({name: _digest(path / name) for name in files if (path / name).is_file()})


def _render(tok, messages, generate):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate,
                                   enable_thinking=False)


def _decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def encode(tok, prompt, answer, limit):
    if not answer.strip() or not prompt or prompt[-1]["role"] != "user":
        raise ValueError("训练目标为空或前文身份错误")
    prefix = _render(tok, prompt, True)
    complete = _render(tok, prompt + [dict(role="assistant", content=answer)], False)
    expected = prefix + answer + tok.eos_token
    if complete not in (expected, expected + "\n"):
        raise ValueError("模板改写了原话或前后缀无法对齐")
    before = tok.encode(prefix, add_special_tokens=False)
    ids = tok.encode(expected, add_special_tokens=False)
    target = ids[len(before):]
    if len(ids) > min(limit, tok.model_max_length):
        raise ValueError("超出上下文长度，拒绝截断")
    if (not before or ids[:len(before)] != before or len(target) < 2
            or target[-1] != tok.eos_token_id or tok.eos_token_id in target[:-1]
            or _decode(tok, target) != answer + tok.eos_token):
        raise ValueError("监督区域未精确覆盖最终回复和结束标记")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(before) + target}


def measure(pool, tok, limit):
    """Lengths only. Never export, approve, split or label pending data."""
    if limit < 1:
        raise ValueError("长度预算无效")
    stats = {}
    for row in pool.records.values():
        source = row.ref.split(":", 1)[0]
        stat = stats.setdefault(source, dict(rows=0, too_long=0, max_tokens=0))
        turns = [dict(role=k, content=v) for k, v in row.prompt]
        text = _render(tok, turns, True) + row.answer + tok.eos_token
        count = len(tok.encode(text, add_special_tokens=False))
        stat["rows"] += 1
        stat["too_long"] += int(count > min(limit, tok.model_max_length))
        stat["max_tokens"] = max(count, stat["max_tokens"])
    return dict(lengths=stats, limit=limit, training=False)


def check(pool, review, folder, tok, limit, *, context=None):
    """Re-check the live review and original inputs, even if cached files hash correctly."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    if (manifest["schema"] != SCHEMA or manifest["sources"] != pool.sources
            or manifest["review"] != digest(review) or manifest["training"] is not False):
        raise ValueError("样本来源、审核状态或构造版本已变化")
    rows, approved = plan(pool, review, manifest["seed"])
    if manifest["duplicates"] != approved - len(rows):
        raise ValueError("重复样本计数不符")

    def read(name):
        return read_checked(folder / name, manifest["checksums"][name])

    index = read("index.jsonl")
    checksum, prefixes = read_context(context, index) if context else (None, {})
    if len(index) != len(rows):
        raise ValueError("索引数量不符")
    cursor = iter(index)
    stats, datasets, groups = {}, {}, {}
    for split in SPLITS:
        samples = read(f"{split}.jsonl")
        if not samples or len(samples) != manifest["counts"][split]:
            raise ValueError("分区为空或计数不符")
        expected = [(g, r) for name, g, r in rows if name == split]
        if len(samples) != len(expected):
            raise ValueError("分区分配有误")
        lengths, supervised, extended = [], 0, 0
        if split != "test":
            datasets[split] = []
        for position, (payload, (group, row)) in enumerate(zip(samples, expected, strict=True), 1):
            if groups.setdefault(group, split) != split:
                raise ValueError("同一事件跨分区")
            if payload != example(row) or next(cursor) != dict(
                    ref=row.ref, split=split, group=group, ordinal=position, event=row.event,
                    sha256=digest(payload)):
                raise ValueError("样本内容与审核来源或索引不一致")
            prompt = fitted_prompt(tok, prefixes.get(row.ref), payload["prompt"], limit)
            extended += int(len(prompt) > len(payload["prompt"]))
            batch = encode(tok, prompt, row.answer, limit)
            lengths.append(len(batch["input_ids"]))
            supervised += sum(v != -100 for v in batch["labels"])
            if split != "test":
                datasets[split].append(batch)
        stats[split] = dict(rows=len(samples), max_tokens=max(lengths),
                            tokens=sum(lengths), supervised_tokens=supervised)
        if context:
            stats[split]["extended"] = extended
    if manifest["groups"] != len(groups):
        raise ValueError("独立事件组数量不符")
    report = dict(manifest=digest(manifest), splits=stats, max_length=limit, training=False)
    if context:
        report["context_sha256"] = checksum
    return report, datasets
