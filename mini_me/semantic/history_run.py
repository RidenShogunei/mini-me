"""Build a separate, local review snapshot. No trainer formats or approvals."""

import json
import tempfile
from collections import Counter
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .classify import LocalGPU
from .history import review
from .history_input import assemble
from .run import _save, model_id
from .score import _write


def external(path):
    root = Path(path).resolve()
    if root.is_relative_to(REPO) or root.exists():
        raise FileExistsError("输出必须是仓库外的新目录")
    root.parent.mkdir(parents=True, exist_ok=True)
    return root


def prepare(paths, destination, entities=None):
    root = external(destination)
    inputs = [Path(p).resolve(strict=True) for p in paths]
    if any(p.is_relative_to(REPO) for p in inputs):
        raise ValueError("会话数据须置于仓库外")

    def records():
        for path in inputs:
            with path.open(encoding="utf-8-sig") as file:
                for line in file:
                    yield json.loads(line)

    rows, counts = assemble(records(), entities)
    if not rows:
        raise ValueError("无可读发言")
    data = dict(counts=counts, source=rows[0]["source"], training=False,
                inputs=[_digest(p) for p in inputs], entity_masking=entities is not None)
    with tempfile.TemporaryDirectory(dir=root.parent) as folder:
        stage = Path(folder) / "prepared"
        stage.mkdir()
        data["sha256"] = _save(stage / "messages.jsonl", rows)
        _write(stage / "report.json", data)
        stage.rename(root)
    return data


def summarize(rows):
    labels = Counter(r["disposition"] for r in rows)
    focus = [r for r in rows if r["disposition"] == "supported"]
    return dict(submitted=len(rows), windows=sum(len(r["windows"]) for r in rows),
                disposition=dict(labels), candidates=labels["supported"] + labels["candidate"],
                priority=len(focus), priority_origins=dict(Counter(r["origin"] for r in focus)),
                priority_labels=dict(Counter(r["label"] for r in focus)),
                priority_threads=len({r["thread"] for r in focus}),
                priority_texts=len({"".join(r["target"].split()) for r in focus}),
                training=False)


def run(source, destination, python, model, progress):
    root = external(destination)
    source = Path(source).resolve(strict=True)
    if source.is_relative_to(REPO):
        raise ValueError("会话数据须置于仓库外")
    data = json.loads((source / "report.json").read_text("utf8"))
    path = source / "messages.jsonl"
    if _digest(path) != data["sha256"] or data["training"] is not False:
        raise ValueError("输入与清洗快照不符")
    with path.open(encoding="utf8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != data["counts"]["submitted"] or any(r["source"] != data["source"] for r in rows):
        raise ValueError("来源或数量不一致")
    digest = model_id(model)
    cache = root.parent / "cache" / digest
    cache.mkdir(parents=True, exist_ok=True)
    with LocalGPU(python, model) as gpu:
        results = review(rows, gpu, cache, progress)
    metrics = summarize(results)
    metrics.update(model=model.name, model_sha256=digest, input_sha256=data["sha256"],
                   source=data["source"], counts=data["counts"])
    with tempfile.TemporaryDirectory(dir=root.parent) as folder:
        stage = Path(folder) / "results"
        stage.mkdir()
        metrics["sha256"] = _save(stage / "assessment.jsonl", results)
        _write(stage / "report.json", metrics)
        stage.rename(root)
    return metrics


def _people(paths):
    import spacy

    from .history_input import extract

    texts = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                turn = json.loads(line)
                if not turn.get("head"):
                    texts[turn["prior"].strip()] = []
                    for post in turn["posts"]:
                        texts[extract(post["text"])] = []
    texts.pop("", None)
    nlp = spacy.load("zh_core_web_sm", enable=["ner"])
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=24), strict=True):
        texts[text] = [("人名", e.text) for e in doc.ents
                       if e.label_ == "PERSON" and 2 <= len(e.text) <= 12]
    return lambda text: texts[text] if text else ()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="本地历史对话语义筛选，不启动训练")
    parser.add_argument("input", type=Path, help="单一来源的会话分片目录")
    parser.add_argument("destination", type=Path, help="仓库外的空目录，失败可重试")
    parser.add_argument("--source", choices=["chatgpt", "codex"], required=True)
    parser.add_argument("--python", type=Path, required=True, help="已有的推理环境")
    parser.add_argument("--model", type=Path, required=True, help="本地模型目录")
    args = parser.parse_args()
    paths = sorted(args.input.glob(args.source + "-*.jsonl"))
    root = args.destination.resolve()
    if not paths or root.is_relative_to(REPO) or any(p.resolve().is_relative_to(REPO) for p in paths):
        parser.error("需指定仓库外的有效来源和输出路径")
    prepared, results = root / "prepared", root / "results"
    if results.exists():
        parser.error("已有完整结果，请使用新的快照目录")
    if prepared.exists():
        data = json.loads((prepared / "report.json").read_text("utf8"))
        if not data["entity_masking"] or data["inputs"] != [_digest(p) for p in paths]:
            parser.error("来源或脱敏方式变化，请使用新的快照目录")
    else:
        data = prepare(paths, prepared, _people(paths))
    if data["source"] != args.source:
        parser.error("来源不符")
    print(data["counts"], flush=True)
    print(run(prepared, results, args.python, args.model, print))


if __name__ == "__main__":
    main()
