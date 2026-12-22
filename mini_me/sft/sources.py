"""Read immutable cleaning snapshots. Never infer training permission from scores."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from mini_me.clean.privacy import CREDENTIAL, _normalized


@dataclass(frozen=True)
class Record:
    ref: str
    event: str
    ids: tuple
    prompt: tuple
    answer: str
    kind: str
    tier: str


@dataclass
class Pool:
    sources: dict
    records: dict
    skipped: Counter


def read_checked(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("源数据校验失败")
    return [json.loads(line) for line in data.decode("utf8").splitlines()]


def _read_wechat(path, pool):
    path = path / "results"
    meta = json.loads((path / "report.json").read_text("utf8"))
    rows = read_checked(path / "assessment.jsonl", meta["sha256"])
    if meta["training"] is not False or len(rows) != meta["submitted"]:
        raise ValueError("微信清洗快照不完整")
    pool.sources["wechat"] = meta["sha256"]
    seen = set()
    for row in rows:
        if type(row["id"]) is not int or row["id"] <= 0 or row["id"] in seen:
            raise ValueError("异常编号")
        seen.add(row["id"])
        if row["disposition"] not in {"style", "judgment"} or row["passed"] is not True:
            pool.skipped["wechat.outside_candidates"] += 1
            continue
        qids, aids = row["context_ids"], row["target_ids"]
        ids = qids + aids
        if (not qids or not aids or any(type(j) is not int or j <= 0 for j in ids)
                or any(b != a + 1 for a, b in zip(ids, ids[1:]))
                or len(qids) != len(row["context"]) or len(aids) != len(row["target"])
                or row["tier"] not in ("B", "C")):
            raise ValueError("微信身份、顺序或隐私分级无效")
        # A previous pair can be unapproved. Consume only this reviewed pair.
        yield Record(f"wechat:{row['id']}", "wechat:" + row["event"],
                     tuple(f"w:{row['chat']}:{j}" for j in ids),
                     (("user", "\n".join(row["context"])),), "\n".join(row["target"]),
                     row["disposition"], row["tier"])


def _read_chatgpt(path, pool):
    meta = json.loads((path / "report.json").read_text("utf8"))
    if meta["spec"]["schema"] not in {"mini-me.clean.v1", "mini-me.clean.v2"}:
        raise ValueError("不支持的对话快照版本")
    digest = meta["checksums"]["review.jsonl"]
    rows = read_checked(path / "review.jsonl", digest)
    pool.sources["chatgpt"] = digest
    for row in rows:
        if row["source"] != "chatgpt":
            continue  # Older combined snapshots also contain a different WeChat export.
        if row.get("context_origin") != "conversation" or row.get("status") != "pending_review":
            pool.skipped["chatgpt.outside_candidates"] += 1
            continue
        turns, target = row["context"], row["target"]
        if (len(target) != 1 or target[0]["role"] != "self" or not turns
                or turns[-1]["role"] != "ai" or any(m["role"] not in ("ai", "self") for m in turns)):
            raise ValueError("ChatGPT 原始角色不符")
        ids = tuple(f"g:{row['conversation_id']}:{m['id']}" for m in turns + target)
        if len(ids) != len(set(ids)):
            raise ValueError("目标消息与历史编号重叠")
        # A history window can start in the middle of the user's previous reply.
        prompt = []
        for m in turns:
            role = "user" if m["role"] == "ai" else "assistant"
            if not prompt and role == "assistant":
                continue
            if prompt and prompt[-1][0] == role:
                prompt[-1] = role, prompt[-1][1] + "\n" + m["text"]
            else:
                prompt.append((role, m["text"]))
        yield Record("chatgpt:" + row["id"], "chatgpt:" + row["event_id"], ids,
                     tuple(prompt), target[0]["text"], "conversation", "review")


def _read_history(path, pool):
    """Only the last real AI reply and the person's complete, supported response."""
    report = json.loads((path / "report.json").read_text("utf8"))
    source = report["source"]
    if source not in ("chatgpt", "codex") or source in pool.sources:
        raise ValueError("未知或重复的历史来源")
    rows = read_checked(path / "assessment.jsonl", report["sha256"])
    if (report["training"] is not False or len(rows) != report["submitted"]
            or len({r["id"] for r in rows}) != len(rows)
            or sum(r["disposition"] == "supported" for r in rows) != report["priority"]):
        raise ValueError("历史评分快照不完整")
    pool.sources[source] = report["sha256"]
    for r in rows:
        if r["source"] != source or r["training_approved"] is not False:
            raise ValueError("历史消息归属或状态异常")
        if r["disposition"] != "supported":
            pool.skipped[source + ".not_supported"] += 1
            continue
        if r["origin"] != "reply" or r["flags"] or r["position"] != 0 or r["ordinal"] < 1:
            pool.skipped[source + ".context_or_flags"] += 1
            continue
        if (not r["thread"] or not r["turn"] or not r["id"]
                or len(r["windows"]) != 1 or r["windows"][0]["start"] != 0
                or r["windows"][0]["end"] != len(r["target"])):
            raise ValueError("原话窗口、会话或回合标识异常")
        ref = source + ":" + r["id"]
        yield Record(ref, source + ":" + r["thread"], (ref, source + ":turn:" + r["turn"]),
                     (("user", r["context"]),), r["target"], "judgment", "review")


def _validate(row):
    parts = [t for _, t in row.prompt] + [row.answer]
    if not all(isinstance(t, str) and t.strip() for t in parts):
        return "empty"
    if any(marker in t for t in parts for marker in
           ("<|", "<begin_chat>", "<think>", "</think>", "<tool_call>", "<tool_response>")):
        return "control_token"
    if any(CREDENTIAL.search(_normalized(t.replace("\n", ""))[0].strip()) for t in parts):
        return "credential"
    if any(row.answer.strip() == text.strip() for _, text in row.prompt):
        return "echo"
    return ""


def _read_journal(path, pool):
    """Resolve opted-in originals locally. Freeze the selection in the review checksum."""
    from mini_me.memory.hindsight import Hindsight, fingerprint

    bank = path.stem
    api = Hindsight(os.environ.get("MINIME_HS_URL", "http://127.0.0.1:8894"), bank)
    state = json.loads(path.read_text(encoding="utf8"))
    items = {key: info for key, info in state.get("journal", {}).items()
             if info.get("candidate") is True and state["sources"].get(key)}
    snapshot = json.dumps([bank, items], sort_keys=True).encode()
    pool.sources["journal"] = hashlib.sha256(snapshot).hexdigest()
    for key, info in items.items():
        original = api.original(key)
        if fingerprint({"text": original}) != info["digest"]:
            raise ValueError("训练候选原文已变更")
        ref = f"journal:{bank}:{key}"
        day = info["at"][:10]
        yield Record(ref, "journal:" + day, (ref,), (("user", day + " 今天想记住什么？"),),
                     original, "journal", "review")


def load(wechat=None, chatgpt=None, history=(), journal=None):
    if not (wechat or chatgpt or history or journal):
        raise ValueError("需要至少一个清洗快照")
    pool = Pool({}, {}, Counter())
    inputs = [(wechat, _read_wechat), (chatgpt, _read_chatgpt), (journal, _read_journal)]
    inputs.extend((folder, _read_history) for folder in history)
    for folder, reader in inputs:
        if folder:
            for row in reader(Path(folder), pool):
                if row.ref in pool.records:
                    raise ValueError("重复来源编号")
                reason = _validate(row)
                if reason:
                    pool.skipped[reason] += 1
                else:
                    pool.records[row.ref] = row
    return pool


def inventory(pool):
    return dict(sources=pool.sources, available=len(pool.records),
                kinds=dict(Counter(r.kind for r in pool.records.values())),
                privacy=dict(Counter(r.tier for r in pool.records.values())),
                excluded=dict(pool.skipped), approved=0, training=False)
