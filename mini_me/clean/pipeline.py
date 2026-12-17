"""Filter before scoring. Keep text only in the local review queue."""

import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from . import Candidate, fingerprint
from .chatgpt import read_chatgpt
from .privacy import WeChatPrivacy
from .wechat import read_wechat

REPO = Path(__file__).resolve().parents[2]
EXCLUDED = {"group", "service", "no_reply", "duplicate", "nontext"}
# Conservative rules, not a guarantee that prose is anonymous.
PRIVATE = re.compile(
    r"(?P<contact_pattern>https?://|www\.|@|wxid[_-])|"
    r"(?P<credential_pattern>sk-[a-z0-9_-]{8,}|-----BEGIN|bearer\s|password\s*[:=])|"
    r"(?P<number_pattern>(?:\d[\s-]*){6})|(?P<local_path>[a-z]:[\\/]|/(?:home|Users)/)|"
    r"(?P<personal_keyword>电话|银行卡|身份证|住址|收件人|微信号)|"
    r"(?P<credential_keyword>验证码|校验码|密码|口令|密钥|私钥|access[_ -]?token|api[_ -]?key)",
    re.I,
)
UNATTRIBUTED = re.compile(
    r"[「」『』]|转发|聊天记录|引用|分享了名片|撤回了一条消息|拍了拍|"
    r"\[(?:链接|转账|红包|图片|文件|语音|视频|位置|名片)|<\?xml|<msg\b|"
    r"(?:^|\n)\s*(?:>|\x60{3}|#{1,4}\s|(?:user|assistant|system|ChatGPT|原文|对方)[:：])|"
    r"以下是.{0,15}(?:代码|报告|内容|总结)|\[User attached|<\|(?:im_start|im_end)",
    re.I,
)


def _privacy_hits(sides):
    """One count per rule and side per pair. Never return the matched value."""
    hits = set()
    for name, text in zip(("context", "target"), sides):
        text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
        hits.update(f"{name}.{m.lastgroup}" for m in PRIVATE.finditer(text))
    return hits


def decide(row: Candidate, seen, judge=None, accept_score=2, *, privacy_counts=None):
    def skip(reason, score=None):
        return ("exclude" if reason in EXCLUDED else "quarantine", reason, score)

    if row.issue:
        return skip(row.issue)
    if not row.target or not row.context:
        return skip("missing_context")
    if any(m.role != "self" for m in row.target) or row.context[-1].role not in ("peer", "ai"):
        return skip("invalid_role")
    parts = [unicodedata.normalize("NFKC", m.text).strip() for m in row.context + row.target]
    if not all(parts):
        return skip("empty_message")
    if any(len(p) > 12000 for p in parts):
        return skip("long_message")
    # Check across bubbles too, in case a number or link spans several messages.
    boundary = len(row.context)
    sides = ["".join(parts[:boundary]), "".join(parts[boundary:])]
    tiered = row.source == "wechat" and row.privacy_tier in ("B", "C")
    hits = set() if tiered else _privacy_hits(sides)
    if hits:
        if privacy_counts is not None:
            privacy_counts.update(sorted(hits))
        return skip("privacy_risk")
    # AI Markdown is already attributed and can never become a target.
    if any(m.role != "ai" and UNATTRIBUTED.search(p)
           for m, p in zip(row.context + row.target, parts)):
        return skip("unclear_attribution")
    if not all(re.search(r"\w", p) for p in sides):
        return skip("nontext")
    key = fingerprint(*(re.sub(r"\s+", " ", side).casefold() for side in sides))
    if key in seen:
        return skip("duplicate")
    seen.add(key)
    score = None
    if judge is not None:
        score = judge(row)
        if type(score) is not int or not 1 <= score <= 5:
            return skip("score_failed")
        if score < accept_score:
            return skip("low_quality", score)
    return "review", "pending_review", score


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _line(stream, payload):
    stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def _process(inputs, work, settings, judge):
    counts = Counter(review=0, quarantine=0, exclude=0)
    sources = defaultdict(Counter)
    reasons, origins, privacy, seen = Counter(), Counter(), Counter(), set()
    policy = WeChatPrivacy() if settings["wechat_privacy"] == "tiered" else None
    tiers = Counter()
    with ((work / "audit.jsonl").open("w", encoding="utf8", newline="\n") as audit,
          (work / "review.jsonl").open("w", encoding="utf8", newline="\n") as review):
        for source_no, (kind, path) in enumerate(inputs, 1):
            rows = (read_wechat(path, settings["merge_minutes"], settings["reply_minutes"],
                                privacy=policy)
                    if kind == "wechat" else read_chatgpt(path, settings["history"]))
            row_no = 0
            for row_no, row in enumerate(rows, 1):
                status, reason, score = decide(row, seen, judge, settings["accept_score"],
                                               privacy_counts=privacy)
                counts[status] += 1
                sources[kind][status] += 1
                origins[row.origin] += 1
                reasons[reason] += 1
                if row.privacy_tier:
                    tiers[row.privacy_tier] += 1
                entry = dict(id=row.key, source=kind, input=source_no, ordinal=row_no,
                             origin=row.origin, disposition=status, reason=reason, score=score,
                             privacy_tier=row.privacy_tier)
                _line(audit, entry)
                if status == "review":
                    _line(review, dict(id=row.key, source=kind, conversation_id=row.chat,
                                       event_id=row.event, context_origin=row.origin,
                                       context=[asdict(m) for m in row.context],
                                       target=[asdict(m) for m in row.target],
                                       reply_gap_min=row.gap_minutes, flags=row.flags,
                                       privacy_tier=row.privacy_tier, privacy_tags=row.privacy_tags,
                                       status="pending_review", score=score))
            if not row_no:
                raise ValueError(f"输入 {source_no} 没有可识别记录")
    return dict(total=sum(counts.values()), counts=dict(counts), sources=dict(sources),
                reasons=dict(reasons), origins=dict(origins), privacy_hits=dict(privacy),
                wechat_privacy=dict(tiers))


def run(inputs, out, *, merge_minutes=2, reply_minutes=5, history=6, judge=None, accept_score=2,
        wechat_privacy="tiered"):
    """One immutable output directory per snapshot, with a safe repeat path."""
    out = Path(out).resolve()
    if out.is_relative_to(REPO):
        raise ValueError("清洗结果必须存放在本项目仓库外")
    if not inputs or any(kind not in ("wechat", "chatgpt") for kind, _ in inputs):
        raise ValueError("请指定微信或 ChatGPT 数据源")
    if min(merge_minutes, reply_minutes) < 0 or history < 1 or not 1 <= accept_score <= 5:
        raise ValueError("无效的时间窗口、历史长度或评分阈值")
    if wechat_privacy not in ("tiered", "strict"):
        raise ValueError("微信隐私策略必须为 tiered 或 strict")
    settings = dict(merge_minutes=merge_minutes, reply_minutes=reply_minutes, history=history,
                    wechat_privacy=wechat_privacy,
                    scorer=judge.version if judge is not None else "off", accept_score=accept_score)
    inputs = [(kind, Path(p).resolve()) for kind, p in inputs]
    versions = [dict(source=kind, sha256=_digest(p)) for kind, p in inputs]
    implementation = fingerprint(*(_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))))
    spec = dict(schema="mini-me.clean.v2", implementation=implementation, inputs=versions,
                settings=settings)
    products = ("audit.jsonl", "review.jsonl")
    if out.exists():
        path = out / "report.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf8"))
            if (report.get("spec") == spec and all(
                    (out / f).is_file() and _digest(out / f) == report["checksums"][f]
                    for f in products)):
                return report
        raise FileExistsError("输出位置已存在且与本次不一致，请使用新的快照目录")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clean-", dir=out.parent) as tmp:
        work = Path(tmp) / "snapshot"
        work.mkdir()
        report = _process(inputs, work, settings, judge)
        if any(_digest(p) != v["sha256"] for (_, p), v in zip(inputs, versions)):
            raise ValueError("清洗过程中输入已变化，本次结果未发布")
        report.update(spec=spec, checksums={f: _digest(work / f) for f in products})
        (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf8", newline="\n")
        work.rename(out)
    return report
