"""Read immutable cleaning snapshots. Never infer training permission from scores."""

import hashlib
import json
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


def load(wechat=None, chatgpt=None):
    if not (wechat or chatgpt):
        raise ValueError("需要至少一个清洗快照")
    pool = Pool({}, {}, Counter())
    for folder, reader in [(wechat, _read_wechat), (chatgpt, _read_chatgpt)]:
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
