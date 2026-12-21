"""Rebuild the V7 mix from a frozen personal split, with separate synthetic controls."""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest, _line
from .curate import audit
from .exercises import exercises
from .overlap import key
from .preflight import check, encode, tokenizer, tokenizer_id
from .samples import SPLITS, digest
from .sources import load, read_checked


def select(rows):
    """Anchor on history. Round quotas without repeating a personal reply."""
    chat, history = [], []
    for row in rows:
        source = row["ref"].split(":")[0]
        if source not in {"wechat", "chatgpt", "codex"}:
            raise ValueError("未知个人来源")
        answer = row["completion"][0]["content"]
        if "[User attached " in answer or "[链接/文件]" in answer:
            continue
        (chat if source == "wechat" else history).append(row)
    n = len(history)
    thinking, boundary = round(n * .8), round(n * .4)
    wanted = 3*n - thinking - boundary
    if n < 3 or len(chat) < wanted:
        raise ValueError("个人数据不足，禁止重复抽取")
    chat.sort(key=lambda r: (len(r["prompt"]) == 1, digest(["wechat", r["ref"]])))
    chosen = chat[:wanted] + history
    chosen.extend(exercises("thinking", thinking))
    chosen.extend(exercises("boundary", boundary))
    return sorted(chosen, key=lambda r: digest(["v7", r["ref"]]))


def validate_splits(parts):
    """Include the restored turns when searching for held-out replies."""
    seen, corpus, repeats = {}, {}, Counter()
    for split, rows in parts.items():
        texts = []
        for row in rows:
            question = tuple(key(m["content"]) for m in row["prompt"])
            if question in seen:
                if split == "train" or seen[question] != split:
                    raise ValueError("训练输入重复或跨分区")
                repeats[split] += 1
            seen[question] = split
            texts.extend(question)
            texts.append(key(row["completion"][0]["content"]))
        corpus[split] = "|".join(texts)
    for split, rows in parts.items():
        for row in rows:
            answer = key(row["completion"][0]["content"])
            if len(answer) >= 8 and any(answer in text for s, text in corpus.items() if s != split):
                raise ValueError("其他分区包含完整目标")
    return dict(repeats)


def prepare(pool, policy, samples, context, tok, limit, tok_id):
    if not context:
        raise ValueError("V7 需要已核验的多轮前文")
    parts = {split: [] for split in SPLITS}
    report, data = check(pool, policy, samples, tok, limit, context=context, examples=parts)
    audit(pool, policy, policy["seed"])
    original = report["splits"]["train"]
    personal = {r["ref"]: b for r, b in zip(parts["train"], data["train"], strict=True)}
    parts["train"] = select(parts["train"])
    repeats = validate_splits(parts)
    stats, sources = defaultdict(Counter), Counter()
    batches = []
    for row in parts["train"]:
        source, suffix = row["ref"].split(":", 1)
        sources[source] += 1
        if source == "synthetic":
            kind = suffix.split(":")[0]
            final, = row["completion"]
            batch = encode(tok, row["prompt"], final["content"], limit,
                           reasoning=final.get("reasoning_content"))
        else:
            kind = "wechat" if source == "wechat" else "history"
            batch = personal[row["ref"]]
        labels = [x for x in batch["labels"] if x != -100]
        for marker in ("<think>", "</think>"):
            if labels.count(tok.convert_tokens_to_ids(marker)) != int(kind == "thinking"):
                raise ValueError("样本模式与监督标记不一致")
        size = len(batch["input_ids"])
        stats[kind].update(rows=1, tokens=size, supervised_tokens=len(labels),
                           multiturn=int(len(row["prompt"]) > 1))
        batches.append(batch)
    data["train"] = batches
    totals = sum(stats.values(), Counter())
    report["splits"]["train"] = dict(totals, max_tokens=max(len(b["input_ids"]) for b in batches))
    report["recipe"] = dict(schema="mini-me.sft.v7", original=original, categories=dict(stats),
                            heldout_repeats=repeats, sources=dict(sources), tokenizer=tok_id,
                            labels_sha256=digest(batches),
                            splits_sha256={s: digest(rows) for s, rows in parts.items()})
    return report, data, parts


def verify(folder, pool, policy, samples, context, tok, limit, tok_id, *, source_model=None):
    """Recompute from live approvals. Do not trust labels or targets from disk."""
    source = tokenizer(source_model) if source_model else tok
    source_id = tokenizer_id(source_model) if source_model else tok_id
    report, data, parts = prepare(pool, policy, samples, context, source, limit, source_id)
    saved = json.loads((folder / "manifest.json").read_text("utf8"))
    checksums = saved.pop("checksums")
    if saved != report:
        raise ValueError("V7 清单或输入已变化")
    for split, rows in parts.items():
        if read_checked(folder / f"{split}.jsonl", checksums[split]) != rows:
            raise ValueError("V7 样本与来源不符")
    if source_model:
        data = reencode(parts, report, tok, limit, tok_id)
    return report, data


def reencode(parts, report, tok, limit, tok_id):
    """Retokenize verified rows without reselecting, shortening or resplitting them."""
    data = {}
    categories = defaultdict(Counter)
    for split, rows in parts.items():
        batches = []
        for row in rows:
            final, = row["completion"]
            source, suffix = row["ref"].split(":", 1)
            kind = (suffix.split(":")[0] if source == "synthetic" else
                    "wechat" if source == "wechat" else "history")
            reason = final.get("reasoning_content")
            if (reason is not None) != (kind == "thinking"):
                raise ValueError("思考标签与样本类型不一致")
            batch = encode(tok, row["prompt"], final["content"], limit, reasoning=reason)
            batches.append(batch)
            if split == "train":
                categories[kind].update(rows=1, tokens=len(batch["input_ids"]),
                                        supervised_tokens=sum(x != -100 for x in batch["labels"]),
                                        multiturn=int(len(row["prompt"]) > 1))
        sizes = [len(b["input_ids"]) for b in batches]
        report["splits"][split].update(tokens=sum(sizes), max_tokens=max(sizes),
                                      supervised_tokens=sum(x != -100 for b in batches for x in b["labels"]))
        if split != "test":
            data[split] = batches
    recipe = report["recipe"]
    recipe.update(source_tokenizer=recipe["tokenizer"], source_labels_sha256=recipe["labels_sha256"],
                  tokenizer=tok_id, labels_sha256=digest(data["train"]), categories=dict(categories))
    return data


def build(args):
    out = args.out.resolve()
    if out.is_relative_to(REPO) or out.exists():
        raise FileExistsError("仅在新的仓库外目录构造 V7")
    baseline = json.loads(args.baseline.read_text("utf8"))
    pool = load(args.wechat, history=args.history)
    policy = json.loads(args.review.read_text("utf-8-sig"))
    tok = tokenizer(args.model)
    report, _, parts = prepare(pool, policy, args.samples, args.context, tok, args.limit,
                               tokenizer_id(args.model))
    if (baseline["training"] is not True or baseline["tokenizer"] != report["recipe"]["tokenizer"]
            or any(baseline[k] != report[k] for k in ("manifest", "context_sha256", "max_length"))):
        raise ValueError("来源、前文、分词器或长度与冻结基线不符")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        report["checksums"] = {}
        for split, rows in parts.items():
            path = stage / f"{split}.jsonl"
            with path.open("x", encoding="utf8", newline="\n") as stream:
                for row in rows:
                    _line(stream, row)
            report["checksums"][split] = _digest(path)
        (stage / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description="构造混合模板 V7 数据，无训练入口")
    for arg in ("wechat", "samples", "review", "model", "context", "baseline", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--limit", type=int, default=2048)
    print(json.dumps(build(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
