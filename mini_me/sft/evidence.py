"""Reconcile the scored snapshots, the evidence checks and the pre-scoring inputs."""

import json
import re

from mini_me.clean import fingerprint
from mini_me.clean.pipeline import _digest
from mini_me.semantic.history import combine
from mini_me.semantic.history_input import extract
from .sources import read_checked


MASK = re.compile(r"\[[^\d\[\]\s]{1,8}\d+\]")


def _matches(saved, text):
    """Each placeholder must cover a nonempty span, with all other characters exact."""
    parts = MASK.split(saved)
    if len(parts) == 1:
        return saved == text
    if not text.startswith(parts[0]) or not text.endswith(parts[-1]):
        return False
    pos = len(parts[0])
    for chunk in parts[1:-1]:
        offset = text.find(chunk, pos + 1)
        if offset < 0:
            return False
        pos = offset + len(chunk)
    return pos < len(text) - len(parts[-1])


def _meta(path):
    report = json.loads((path / "report.json").read_text("utf8"))
    if report["training"] is not False:
        raise ValueError("来源必须是未训练的清洗结果")
    return report


def wechat_scores(root, pool):
    results, focus = root / "results", root / "focus"
    meta, review = _meta(results), _meta(focus)
    if not (meta["sha256"] == pool.sources["wechat"] == review["source_sha256"]):
        raise ValueError("微信证据与来源不匹配")
    rows = read_checked(results / "assessment.jsonl", meta["sha256"])
    original = read_checked(root / "prepared" / "pairs.jsonl", meta["input_sha256"])
    proofs = read_checked(focus / "evidence.jsonl", review["sha256"])
    evidence = {p["id"]: p for p in proofs}
    if (len(evidence) != len(proofs) or len(proofs) != review["checked"]
            or any(p["training_approved"] is not False for p in proofs)):
        raise ValueError("微信复核编号或状态异常")

    scores = {}
    for r, pair in zip(rows, original, strict=True):
        if r["training_approved"] is not False or any(r[k] != v for k, v in pair.items()):
            raise ValueError("微信评分改变了原始配对")
        kind = r["disposition"]
        if kind in {"judgment", "rescue"}:
            proof = evidence.pop(r["id"], None)
            if not proof or proof["source"] != kind:
                raise ValueError("缺少对应的本人证据")
            if kind == "rescue" or proof["supported"] is not True:
                continue
            if r["verification"] != "有" or r["category"] in ("A", "H"):
                raise ValueError("判断标签不一致")
        elif kind == "style":
            if r["verification"] != "无" or r["category"] != "A":
                raise ValueError("风格标签不一致")
        else:
            continue
        if r["passed"] is not True or not 1 <= r["score"] <= 5:
            raise ValueError("微信评分不符")
        scores["wechat:" + str(r["id"])] = r["score"]
    if evidence or len(scores) != review["priority"] + meta["disposition"].get("style", 0):
        raise ValueError("证据未逐条对应")
    return scores, review["sha256"]


def verify_history(results, staging, pool, join):
    """Join forks even where their shared prefix never became a selected example."""
    meta = _meta(results)
    source = meta["source"]
    prepared = results.parent / "prepared"
    if not prepared.exists():
        prepared = results.parent / ("masked-" + results.name)
    data = _meta(prepared)
    files = sorted(staging.glob(source + "-*.jsonl"))
    if (not files or data["source"] != source or not data["entity_masking"]
            or meta["sha256"] != pool.sources[source] or data["sha256"] != meta["input_sha256"]
            or data["inputs"] != [_digest(p) for p in files]):
        raise ValueError("历史来源、脱敏或分片摘要不符")
    original = read_checked(prepared / "messages.jsonl", data["sha256"])
    scored = read_checked(results / "assessment.jsonl", meta["sha256"])
    for raw, rated in zip(original, scored, strict=True):
        if combine(raw, rated["windows"]) != rated:
            raise ValueError("评分与原始发言不符")

    pending = {r["id"]: r for r in original if source + ":" + r["id"] in pool.records}
    parents = {}
    for path in files:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                if item["src"] != source or (item.get("head") and not item["done"]):
                    raise ValueError("分片来源或状态异常")
                if item.get("head"):
                    continue
                thread = fingerprint(source, item["id"])
                turn = fingerprint(source, item["tid"])
                event = source + ":" + thread
                join(event, parents.setdefault(turn, event))
                for pos, post in enumerate(item["posts"]):
                    key = fingerprint(source, item["tid"], post["id"])
                    r = pending.pop(key, None)
                    if not r:
                        continue
                    if (pos or item["first"] or not item["prior"] or item["excerpt"]
                            or item["extra"] or item["cut"] or r["turn"] != turn
                            or r["thread"] != thread or r["ordinal"] != item["ord"]):
                        raise ValueError("历史上下文不是完整的紧邻回复")
                    if (not _matches(r["target"], extract(post["text"]))
                            or not _matches(r["context"], item["prior"].strip())):
                        raise ValueError("本人原话或上文不符")
    if pending:
        raise ValueError("缺少历史来源消息")
    return data["inputs"]
