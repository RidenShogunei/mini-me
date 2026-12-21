"""Walk the selected branch of a ChatGPT export, never the flat mapping order."""

import json
import re
from collections import deque
from pathlib import Path

from . import Candidate, Message, fingerprint


def _branch(conversation):
    nodes = conversation["mapping"]
    cursor = conversation["current_node"]
    if not cursor or not isinstance(nodes, dict):
        raise ValueError
    path, visited = [], set()
    while cursor is not None:
        if cursor in visited:
            raise ValueError
        visited.add(cursor)
        node = nodes[cursor]
        if not isinstance(cursor, str) or not cursor:
            raise ValueError
        path.append((cursor, node["message"]))
        cursor = node["parent"]
    return reversed(path)


def _text(message):
    content = message.get("content") or {}
    metadata = message.get("metadata") or {}
    if not isinstance(content, dict) or not isinstance(metadata, dict):
        return None
    if metadata.get("attachments") or metadata.get("is_visually_hidden_from_conversation"):
        return None
    if message.get("recipient", "all") != "all" or content.get("content_type") != "text":
        return None
    parts = content.get("parts")
    if not isinstance(parts, list) or not all(isinstance(p, str) for p in parts):
        return None
    text = "\n".join(parts)
    return text if text.strip() else None


def _phrases(text):
    # A review hint only. Semantic paraphrases can share no literal substrings.
    text = re.sub(r"[\W_]", "", text.casefold())
    return {text[i:i+7] for i in range(len(text)-6)}


def _conversation(data, index, history):
    try:
        path = _branch(data)
        key = data.get("conversation_id") or data.get("id") or data["current_node"]
        chat = fingerprint("chatgpt", key)
        selected = data.get("mini_me_current_only", False)
        if type(selected) is not bool:
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        chat = fingerprint("invalid_chat", str(index))
        yield Candidate("chatgpt", chat, chat, "conversation", issue="invalid_branch")
        return
    prior = deque(maxlen=history)
    found = False
    for node_id, raw in path:
        # The same turn can appear at different offsets in two excerpts.
        seq = fingerprint(chat, node_id)
        author = raw.get("author") if isinstance(raw, dict) else None
        role = author.get("role") if isinstance(author, dict) else None
        text = _text(raw) if role in ("user", "assistant") else None
        if role == "user" and (not selected or node_id == data["current_node"]):
            found = True
            target = Message(seq, "self", text or "")
            flags = ["selected_history"] if selected else []
            issue = None
            if not text:
                issue = "incomplete_message"
            elif not prior or prior[-1].role != "ai":
                issue = "missing_context"
            else:
                flags.append("check_ai_influence")
                phrases = _phrases(text)
                if any(phrases.intersection(_phrases(m.text)) for m in prior if m.role == "ai"):
                    flags.append("prior_ai_overlap")
            yield Candidate("chatgpt", chat, chat, "conversation", tuple(prior), (target,),
                            issue, flags=tuple(flags))
        if text:
            prior.append(Message(seq, "self" if role == "user" else "ai", text))
        else:
            # Do not connect a target to the wrong prompt across unsupported inputs.
            prior.clear()
    if not found:
        issue = "missing_selected_user" if selected else "no_reply"
        yield Candidate("chatgpt", chat, chat, "conversation", issue=issue)


def _summaries(lines):
    # The early review pack has paraphrased context only. Keep a reference, never train on it.
    for index, line in enumerate(lines, 1):
        chat = fingerprint("chatgpt_summary", str(index))
        try:
            row = json.loads(line)
            if (row["source"] != "chatgpt" or row["trace"]["source_role"] != "userMessage"
                    or row["context_origin"] != "summary_of_earlier_turns"):
                raise ValueError
            chat = fingerprint("chatgpt", row["conversation_id"])
            key = fingerprint(chat, row["event_id"], str(index))
        except (AttributeError, KeyError, ValueError, TypeError):
            yield Candidate("chatgpt", chat, chat, "summary", issue="invalid_pair")
            continue
        yield Candidate("chatgpt", chat, key, "summary", issue="summary_needs_source")


def read_chatgpt(path: Path, history=6):
    if history < 1:
        raise ValueError("至少保留一条上文")
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as lines:
            yield from _summaries(lines)
        return
    with path.open(encoding="utf-8-sig") as f:
        conversations = json.load(f)
    if isinstance(conversations, dict):
        conversations = [conversations]
    if not isinstance(conversations, list):
        raise ValueError("需要 ChatGPT 会话对象或数组")
    for index, data in enumerate(conversations):
        yield from _conversation(data, index, history)
