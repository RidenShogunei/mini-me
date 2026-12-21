"""Use upstream WeClone scoring, with an in-process batch transport to a local GPU."""

import json
import hashlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from mini_me.clean.pipeline import _digest
from .classify import (
    CATEGORIES, LABELS, TASK, TASK_SUFFIX, VERIFY, VERIFY_OPTIONS, VERIFY_SUFFIX, classify_prompt,
)


def _write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def _batch(cache, name, prompts, suffix, options, ids, gpu):
    if not (len(prompts) == len(suffix) == len(ids) == len(set(ids))):
        raise ValueError("批次不完整或编号重复")
    key = hashlib.sha256(json.dumps([prompts, suffix, options, ids],
                                    ensure_ascii=False).encode()).hexdigest()
    file = cache / f"{name}-{key}.json"
    if not file.exists():
        outputs = gpu.ask(prompts, suffix, options)
        rows = [[i, letter, weight] for i, (letter, weight) in zip(ids, outputs, strict=True)]
        _write(file, rows)
    rows = json.loads(file.read_text("utf8"))
    if ([r[0] for r in rows] != ids
            or any(label not in options or not 0 <= p <= 1 for _, label, p in rows)):
        raise ValueError("评分缓存不完整")
    return rows


@contextmanager
def local_transport(gpu, cache, expected, progress):
    """Inject the local batch client only for this single-process WeClone run.

    WeClone still formats every prompt, maps IDs, validates scores and filters.
    No HTTP client is initialized and no server is listening.
    """
    from weclone.core.inference import LLMResponse
    from weclone.data.clean import strategies

    old = strategies.OpenAICompatibleClient
    scores = {}

    class BatchClient:
        def __init__(self, **settings):
            if settings.get("base_url") != "http://127.0.0.1:1/v1":
                raise ValueError("仅允许本机推理")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def chat_batch(self, prompts, *, temperature, response_model):
            start = len(scores)
            ids = list(range(start, start + len(prompts)))
            if temperature != 0 or not all(prompt == expected[i] for i, prompt in zip(ids, prompts)):
                raise ValueError("WeClone 提示词或编号与输入不符")
            # Constrain the response to the known identifier and a 1..5 integer.
            suffixes = ['{"id": "' + str(i) + '","score": ' for i in ids]
            rows = _batch(cache, "weclone", prompts, suffixes, "12345", ids, gpu)
            output = []
            for i, text, weight in rows:
                parsed = response_model(id=i, score=int(text))
                scores[i] = [parsed.score, weight]
                output.append(LLMResponse(ok=True, parsed_model=parsed, provider="offline"))
            progress("weclone", len(scores), len(expected), dict(Counter(v[0] for v in scores.values())))
            return output

    strategies.OpenAICompatibleClient = BatchClient
    try:
        yield scores
    finally:
        strategies.OpenAICompatibleClient = old


def quality(proc, items, gpu, cache, progress):
    from weclone.data.models import QaPair, Message
    from weclone.prompts.clean_data import CLEAN_PROMPT

    folder = Path(proc.c.dataset_dir)
    folder.mkdir(exist_ok=True, parents=True)
    tag = proc.c.dataset
    _write(folder / "dataset_info.json", {tag: {"file_name": "ratings.json"},
                                         tag + "-cleaned": {"file_name": "accepted.json"}})
    pairs, prompts = [], []
    for i, item in enumerate(items):
        q, a = "\n".join(item["context"]), "\n".join(item["target"])
        if item["id"] != i + 1 or not q or not a or "<begin_chat>" in q:
            raise ValueError("非真实问答或缺少来源编号")
        pairs.append(QaPair(id=i, time=None, score=0, messages=[Message("user", q),
                            Message("assistant", a)], images=[], system=""))
        prompts.append(CLEAN_PROMPT.format(id=i, messages=f"Q: {q}\nA: {a}".strip()))
    with local_transport(gpu, cache, prompts, progress) as scores:
        proc.clean_strategy.judge(pairs)
    if len(scores) != len(pairs) or any(p.score != scores[p.id][0] for p in pairs):
        raise ValueError("存在未评分的问答，不能发布")
    proc.save_result(pairs)
    accepted = {i for i, (s, _) in scores.items() if s >= proc.c.clean_dataset.llm.accept_score}
    if not accepted or proc.clean_strategy.clean() != tag + "-cleaned":
        raise ValueError("上游清洗未产生有效结果，禁止静默回退")
    native = json.loads((folder / "accepted.json").read_text("utf8"))
    if len(native) != len(accepted) or {int(x["id"]) for x in native} != accepted:
        raise ValueError("WeClone 过滤结果与阈值不一致")
    return [dict(item, score=scores[i][0], score_weight=scores[i][1], passed=i in accepted)
            for i, item in enumerate(items)]


def categorize(items, gpu, cache, progress, *, verify=False):
    if verify:
        stage, task, options, suffix = "verify", VERIFY, VERIFY_OPTIONS, VERIFY_SUFFIX
    else:
        stage, task, options, suffix = "semantic", TASK, CATEGORIES, TASK_SUFFIX
    labels = Counter()
    output = []
    for start in range(0, len(items), 512):
        batch = items[start:start + 512]
        ids = [r["id"] for r in batch]
        prompts = [classify_prompt(row, task) for row in batch]
        pred = _batch(cache, stage, prompts, [suffix] * len(batch), options, ids, gpu)
        for row, (i, label, weight) in zip(batch, pred, strict=True):
            if row["id"] != i:
                raise ValueError("上下文编号错位")
            if verify:
                evidence = {"普通": "无", "分析": "有", "无关": "无关"}[label]
                labels[evidence] += 1
                output.append(dict(row, verification=evidence, verification_weight=weight))
            else:
                code = tuple(LABELS)[CATEGORIES.index(label)]
                labels[code] += 1
                output.append(dict(row, category=code, label=LABELS[code], label_weight=weight))
        progress(stage, len(output), len(items), dict(labels))
    return output


def load_pairs(root):
    path = root / "prepared" / "pairs.jsonl"
    report = json.loads((path.parent / "report.json").read_text("utf8"))
    if _digest(path) != report["sha256"]:
        raise ValueError("输入校验失败")
    rows = list(map(json.loads, path.read_text("utf8").splitlines()))
    if len(rows) != report["counts"]["submitted"]:
        raise ValueError("输入条数不符")
    return rows
