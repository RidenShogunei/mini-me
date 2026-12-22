"""Read either WeChat text layout or the existing Cursor candidate archive in place."""

import json
import re
import zipfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from . import Candidate, Message, fingerprint

HEADER = re.compile(r"^(私聊|群聊|功能)\s*·\s*(\d+)\s*条\s*·")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SPEAKER = re.compile(r"^(.*?) {2,}(\d{2}:\d{2})\s*$")
INLINE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\]\s*(.*?)：(.*)$")
SYSTEM = {"系统", "系统消息", "系统通知", "服务通知", "微信团队", "未知", "未知用户", "system"}
MEDIA = re.compile(r"^\[(?:图片|语音|视频|文件|动画表情|链接|名片|位置|红包|转账|表情包).*?\]$")


def _parse(text, inline):
    """A message can have embedded newlines. Never infer self from the title."""
    day = None
    pending = None
    body = []
    seq = 0
    for line in text.split("\n") + [None]:
        if line is not None:
            date = not inline and DATE.fullmatch(line)
            match = (INLINE if inline else SPEAKER).fullmatch(line)
            if not date and not match:
                if pending:
                    body.append(line)
                continue
        if pending:
            seq += 1
            stamp, author = pending
            yield seq, datetime.strptime(stamp, "%Y-%m-%d %H:%M"), author.strip(), "\n".join(body).strip()
            pending = None
        if line is None:
            break
        if date:
            day = line
        elif inline:
            stamp, name, first = match.groups()
            pending, body = (stamp, name), [first]
        else:
            name, clock = match.groups()
            pending, body = (f"{day} {clock}", name), []


def _turns(messages, merge_minutes):
    # An excluded message is a barrier. Never pair a reply with an earlier valid turn across it.
    turn = []
    start = prior = None
    event = 0
    for seq, when, name, text in messages:
        role = "self" if name == "我" else "peer"
        if not text or name in SYSTEM or MEDIA.fullmatch(text):
            role = "barrier"
        elapsed = (when - prior).total_seconds() if prior else None
        if turn and (turn[-1].role != role or elapsed > merge_minutes * 60):
            yield event, start, prior, tuple(turn)
            turn = []
        if not turn:
            start = when
        if elapsed is None or elapsed > 1800:
            event += 1
        turn.append(Message(seq, role, text))
        prior = when
    if turn:
        yield event, start, prior, tuple(turn)


def _text_rows(raw, merge_minutes, reply_minutes, privacy):
    chat = fingerprint("wechat", sha256(raw).hexdigest())

    def problem(reason):
        return Candidate("wechat", chat, chat, "text_export", issue=reason)

    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        yield problem("encoding")
        return
    headings = text.split("\n", 2)
    header = HEADER.match(headings[1]) if len(headings) > 1 else None
    inline = header is None
    if header:
        if header[1] != "私聊":
            yield problem("group" if header[1] == "群聊" else "service")
            return
        count = int(header[2])
    else:
        declared = re.search(r"消息(?:条?数)?[：:]\s*(\d+)", text[:512])
        if not declared or not any(INLINE.match(line) for line in text.split("\n", 10)[:10]):
            yield problem("unrecognized_export")
            return
        count = int(declared[1])
    try:
        messages = list(_parse(text, inline))
    except ValueError:
        yield problem("timestamp")
        return
    if len(messages) != count:
        yield problem("count_mismatch")
        return
    names = {m[2] for m in messages} - SYSTEM - {"我"}
    if len(names) != 1 or "" in names or names.intersection({"未知发言人", "对方未知"}):
        yield problem("ambiguous_speaker")
        return
    if any(a[1] > b[1] for a, b in zip(messages, messages[1:])):
        yield problem("message_order")
        return
    peer = next(iter(names))
    previous = ()
    end = None
    found = False
    for group, start, last, turn in _turns(messages, merge_minutes):
        if turn[0].role == "self":
            found = True
            gap = int((start - end).total_seconds() // 60) if previous else None
            issue = None
            if gap is None:
                issue = "missing_context"
            elif gap > reply_minutes:
                issue = "reply_window"
            elif privacy is None and len(peer) > 1 and any(peer in m.text for m in previous + turn):
                issue = "contact_in_text"
            row = Candidate("wechat", chat, fingerprint(chat, str(group)), "text_export",
                            previous, turn, issue, gap)
            yield privacy.apply(row, peer) if privacy else row
        previous = turn if turn[0].role == "peer" else ()
        end = last
    if not found:
        yield problem("no_reply")


def _paired(lines, reply_minutes, privacy):
    """The upstream exporter identified speakers. Original per-bubble times are unavailable."""
    for line_no, raw in enumerate(lines, 1):
        try:
            row = json.loads(raw)
            if (row["source"] != "wechat" or row["context_origin"] != "preceding_peer_bubbles"
                    or not row["conversation_id"] or not row["event_id"]):
                raise ValueError
            chat = fingerprint("wechat", row["conversation_id"])
            event = fingerprint(chat, row["event_id"])
            gap = row["reply_gap_min"]
            context = tuple(Message(m["id"], m.get("role", "peer"), m["text"]) for m in row["context"])
            target = tuple(Message(m["id"], m.get("role", "self"), m["text"]) for m in row["target"])
            if not context or not target or type(gap) is not int or gap < 0:
                raise ValueError
            items = context + target
            if any(type(m.id) is not int or m.id < 1 or not isinstance(m.text, str) for m in items):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            key = fingerprint("invalid", str(line_no), sha256(raw).hexdigest())
            yield Candidate("wechat", key, key, "paired", issue="invalid_pair")
            continue
        issue = None
        if any(m.role != "peer" for m in context) or any(m.role != "self" for m in target):
            issue = "invalid_role"
        elif any(a.id + 1 != b.id for a, b in zip(items, items[1:])):
            issue = "message_order"
        elif gap > reply_minutes:
            issue = "reply_window"
        candidate = Candidate("wechat", chat, event, "paired", context, target, issue, gap,
                              ("upstream_pairing",))
        yield privacy.apply(candidate) if privacy else candidate


def read_wechat(path: Path, merge_minutes=2, reply_minutes=5, *, privacy=None):
    if merge_minutes < 0 or reply_minutes < 0:
        raise ValueError("时间窗口不能为负数")
    if path.suffix.lower() == ".txt":
        yield from _text_rows(path.read_bytes(), merge_minutes, reply_minutes, privacy)
        return
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as lines:
            yield from _paired(lines, reply_minutes, privacy)
        return
    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if "candidates.jsonl" in archive.namelist():
            if archive.namelist().count("candidates.jsonl") != 1:
                raise ValueError("候选包有多个同名入口")
            with archive.open("candidates.jsonl") as lines:
                yield from _paired(lines, reply_minutes, privacy)
            return
        for member in members:
            if member.filename.lower().endswith(".txt"):
                yield from _text_rows(archive.read(member), merge_minutes, reply_minutes, privacy)
