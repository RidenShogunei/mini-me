"""Extract visible human messages from local, chronological assistant chat snapshots."""

import re
import unicodedata
from collections import Counter

from mini_me.clean import fingerprint
from mini_me.clean.privacy import ANSWER, CREDENTIAL, PROMPT, WeChatPrivacy
from .prepare import _mask, _normalized

REQUEST = re.compile(r"^## My request(?: for Codex)?:\s*", re.M)
AUTO = re.compile(
    r"^<(?:send_user_message_question_reply|environment_context|turn_aborted|heartbeat|"
    r"permissions instructions|app-context|user_instructions|subagent_notification)\b"
)
EMBEDDED = re.compile(r"(?m)^(\s*\x60{3}|>\s|diff --git |Traceback \(most recent|@@ |<[\w-]+>)")
ADDRESS = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")


def extract(text):
    text = text.strip()
    if text.startswith(("# Files mentioned by the user:", "# Context from my IDE:",
                        "# Selected text:", "## Referenced ChatGPT",
                        "<in-app-browser-context", "## My request")):
        marker = REQUEST.search(text)
        if not marker:
            return ""
        text = text[marker.end():].strip()
    return "" if AUTO.match(text) else text


def plain(text):
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def sensitive(text):
    message = _normalized(text)
    return CREDENTIAL.search(message) or CREDENTIAL.search(message.replace("\n", ""))


def mask(text, privacy, table):
    spans = list(privacy._spans(text, ""))
    spans.extend((m.start(), m.end(), "地址") for m in ADDRESS.finditer(text))
    return _mask(text, spans, table)


def assemble(records, entities=None):
    """Input is ordered within each conversation. No current or future AI answer is read."""
    counts = Counter()
    known, rows = {}, []
    privacy = WeChatPrivacy(entities=entities)
    conversations = set()
    previous = None
    ordinal = total = 0
    source = None
    for turn in records:
        if turn["src"] not in {"codex", "chatgpt"} or source not in (None, turn["src"]):
            raise ValueError("必须逐一处理每个来源")
        source = turn["src"]
        if turn.get("head"):
            if ordinal != total:
                raise ValueError("缺少回合")
            if not turn["done"] or not turn["id"] or turn["id"] in conversations:
                raise ValueError("会话没有完整读回或分片重复")
            conversations.add(turn["id"])
            previous, ordinal, total = turn["id"], 0, turn["turns"]
            counts["threads"] += 1
            counts["complete"] += int(turn["done"])
            counts["archived"] += int(turn["archived"])
            counts["pages"] += turn["pages"]
            continue
        if not turn["tid"] or turn["id"] != previous or turn["ord"] != ordinal:
            raise ValueError("会话标识或回合顺序不符")
        ordinal += 1
        counts["turns"] += 1
        counts["turns_no_post"] += int(not turn["posts"])
        chat = fingerprint(source, turn["id"])
        for pos, post in enumerate(turn["posts"]):
            counts["posts"] += 1
            body = post["text"]
            if not post["id"]:
                raise ValueError("消息缺少来源标识")
            key = fingerprint(source, turn["tid"], post["id"])
            if key in known:
                if known[key] != fingerprint(body):
                    raise ValueError("消息 ID 对应了不同的正文")
                counts["branch_copies"] += 1
                continue
            known[key] = fingerprint(body)
            counts["distinct"] += 1
            if not body.strip():
                counts["empty"] += 1
                continue
            text = extract(body)
            if not text:
                counts["interface"] += 1
                continue
            counts["authored"] += 1
            # Messages sent while the assistant was working cannot borrow the
            # preceding turn's reply. A missing answer never skips back a turn.
            prior = "" if pos or turn["first"] else turn["prior"].strip()
            if sensitive(text) or (PROMPT.search(prior) and ANSWER.fullmatch(_normalized(text))):
                counts["sensitive"] += 1
                continue
            if sensitive(prior):
                prior = ""
                counts["hidden_prior"] += 1
            flags = []
            if turn["cut"]:
                flags.append("partial_text")
            if turn["extra"]:
                flags.append("attachment")
            if EMBEDDED.search(text):
                flags.append("embedded")
            if prior and len(plain(text)) >= 6 and plain(text) in plain(prior):
                flags.append("echo")
            if pos:
                origin = "steering"
            elif turn["first"]:
                origin = "opening"
            elif not prior:
                origin = "no_context"
            else:
                origin = "excerpt" if turn["excerpt"] else "reply"
            table = {}
            target = mask(text, privacy, table)
            context = mask(prior, privacy, table)
            if table:
                counts["masked"] += 1
            if table and not re.sub(r"\[[^\]\d]+\d+\]", "", target).strip():
                counts["masked_only"] += 1
                continue
            counts[origin] += 1
            rows.append(dict(id=key, source=source, thread=chat, ordinal=turn["ord"],
                             turn=fingerprint(source, turn["tid"]), position=pos,
                             context=context, target=target, origin=origin, flags=flags,
                             masked=bool(table), training_approved=False))
    if ordinal != total or not counts["threads"]:
        raise ValueError("输入快照不完整")
    counts["submitted"] = len(rows)
    if counts["distinct"] != (len(rows) + counts["empty"] + counts["interface"]
                              + counts["sensitive"] + counts["masked_only"]):
        raise ValueError("消息去向不一致")
    return rows, counts
