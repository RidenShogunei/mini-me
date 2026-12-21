"""WeChat TXT/ZIP -> anonymous WeClone chats -> traceable, real Q/A turns."""

import json
import re
import tempfile
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from mini_me.clean import Candidate, Message, fingerprint
from mini_me.clean.pipeline import REPO, _digest
from mini_me.clean.privacy import CREDENTIAL, WeChatPrivacy
from mini_me.clean.wechat import HEADER, SYSTEM, MEDIA, _parse


def _exports(paths):
    for path in paths:
        if path.suffix.lower() == ".txt":
            yield path.read_bytes()
        else:
            with zipfile.ZipFile(path) as z:
                for member in sorted(z.infolist(), key=lambda x: x.filename):
                    if not member.filename.lower().endswith(".txt"):
                        continue
                    with z.open(member) as f:
                        first = f.readline() + f.readline()
                        if "群聊 · ".encode() in first:
                            yield first
                        else:
                            yield first + f.read()


def read_private(paths):
    counts = Counter()
    chats = []
    for raw in _exports(paths):
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        headings = text.split("\n", 2)
        header = HEADER.match(headings[1]) if len(headings) > 1 else None
        if header and header[1] != "私聊":
            counts["groups_skipped" if header[1] == "群聊" else "services_skipped"] += 1
            continue
        declared = re.search(r"消息(?:条?数)?[：:]\s*(\d+)", text[:512])
        if header is None and not declared:
            counts["unrecognized_files"] += 1
            continue
        total = int(header[2] if header else declared[1])
        messages = list(_parse(text, header is None))
        if len(messages) != total or any(a[1] > b[1] for a, b in zip(messages, messages[1:])):
            raise ValueError("导出数量或时间顺序不符")
        counts["private_files"] += 1
        counts["raw"] += total
        counts["raw_self"] += sum(m[2] == "我" for m in messages)
        peers = {m[2] for m in messages} - SYSTEM - {"我"}
        if len(peers) != 1 or not next(iter(peers)):
            counts["ambiguous_files"] += 1
            counts["ambiguous_messages"] += total
            continue
        chats.append((fingerprint("wechat", _digest_bytes(raw)), next(iter(peers)), messages))
        counts["identified"] += total
    return chats, counts


def _digest_bytes(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()


BARRIER = re.compile(
    r"^(?:\[(?:表情|Emoji|语音通话|视频通话|合并转发|小程序|聊天记录|分享|引用).*?\]|"
    r"图片|视频|语音|表情包|位置|名片|文件|动画表情)$|"
    r"<\?xml|<msg\b|</msg>|<\|(?:im_start|im_end)|<begin_chat>|"
    r"引用消息|撤回了一条消息|加入群聊|拍了拍|^「|^『|^转发的聊天记录|^> |^&lt;msg",
    re.I,
)


def _normalized(text):
    return re.sub(r"[\u200b-\u200f\ufeff]", "", unicodedata.normalize("NFKC", text)).strip()


def eligible(text):
    return bool(text.strip() and not MEDIA.fullmatch(text) and not BARRIER.search(text)
                and not CREDENTIAL.search(_normalized(text)))


def genuine_pairs(messages):
    """WeClone can echo proactive replies in <begin_chat>. Exclude those pairs entirely."""
    if len(messages) % 2:
        raise ValueError("问答不完整")
    for i in range(0, len(messages), 2):
        (qr, question), (ar, answer) = messages[i:i + 2]
        if (qr, ar) != ("user", "assistant"):
            raise ValueError("问答角色顺序不符")
        if not question.startswith("<begin_chat>"):
            yield question, answer


def configure(root, source, model):
    """Use the upstream template, disabling external calls and isolating private outputs."""
    import os
    import pyjson5

    root = Path(root).resolve()
    if root.is_relative_to(REPO):
        raise ValueError("清洗数据须放在仓库之外")
    root.mkdir(exist_ok=True, parents=True)
    os.environ.update(WECLONE_HOME=str(root), WECLONE_CONFIG_PATH=str(root / "settings.jsonc"),
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", HF_HUB_OFFLINE="1")
    config = pyjson5.loads((source / "settings.template.jsonc").read_text("utf8"))
    config["security_args"]["storage_mode"] = "plaintext"
    config["common_args"].update(trust_remote_code=False, model_name_or_path=model)
    config["train_sft_args"].update(dataset_dir=str(root / "native"))
    ds = config["make_dataset_args"]
    ds.update(blocked_words=[], online_llm_clear=True, base_url="http://127.0.0.1:1/v1",
              model_name=model, llm_api_key="local-only", clean_batch_size=512)
    ds["clean_dataset"]["enable_clean"] = True
    ds["clean_dataset"]["llm"]["enable_thinking"] = False
    payload = json.dumps(config, ensure_ascii=False, indent=2)
    path = root / "settings.jsonc"
    if path.exists() and path.read_text("utf8") != payload:
        raise FileExistsError("参数变化，请使用新的运行目录")
    if not path.exists():
        path.write_text(payload, encoding="utf8")
    from weclone.utils.log import logger
    import logging
    logging.disable(logging.CRITICAL)
    logger.remove()
    from weclone.data.qa_generator import DataProcessor
    proc = DataProcessor()
    # Windows spawn would create 24 separate spaCy models in the upstream default.
    analyzer = proc.pii_detector.batch_analyzer
    original = analyzer.analyze_iterator

    def serial(*args, **kwargs):
        kwargs.update(n_process=1, batch_size=192)
        return original(*args, **kwargs)

    analyzer.analyze_iterator = serial
    return proc


def _mask(text, spans, table):
    ranges = []
    for start, end, label in sorted(spans, key=lambda s: (s[0], -s[1])):
        if ranges and start < ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end, label])
    parts, last = [], 0
    for start, end, label in ranges:
        key = text[start:end]
        slot = table.setdefault(key, f"[{label}{len(table)+1}]")
        parts += [text[last:start], slot]
        last = end
    return "".join(parts) + text[last:]


def _entities(proc, texts, progress):
    """Run the actual ChinesePIIDetector before replacing B-level fields."""
    detector = proc.pii_detector
    original = list(detector.filtered_entities)
    if "PERSON" in detector.get_supported_entities() and "PERSON" not in original:
        detector.filtered_entities.append("PERSON")
    lookup = {}
    labels = {"PERSON": "人名", "ORGANIZATION": "机构", "LOCATION": "地点",
              "AGE": "年龄", "PHONE_NUMBER": "电话", "EMAIL": "邮箱"}
    try:
        for offset in range(0, len(texts), 4096):
            batch = texts[offset:offset + 4096]
            hits = detector.batch_detect_pii(batch)
            for text, spans in zip(batch, hits, strict=True):
                lookup[text] = [(r.start, r.end, labels.get(r.entity_type, "标识")) for r in spans]
            progress("presidio", len(lookup), len(texts))
    finally:
        detector.filtered_entities = original
    return lookup


class _Trace(str):
    """Preserve source bubble IDs through WeClone's unmodified message matcher."""


def _joined_privacy(policy, chat, event, q, a):
    def messages(group, role):
        return tuple(Message(i, role, text) for i, text in zip(group.ids, group.bubbles, strict=True))

    pair = Candidate("wechat", chat, event, "text_export", messages(q, "peer"), messages(a, "self"))
    return policy.apply(pair)


def _trace_groups(groups, original, counts):
    from weclone.data.models import CutMessage
    from weclone.data.models import ChatMessage
    output = []
    for msg in groups:
        if isinstance(msg, ChatMessage):
            pieces = []
            end = msg.id - 1
            while end < len(original):
                m = original[end]
                if m.type_name != "文本" or m.is_sender != msg.is_sender:
                    break
                pieces.append(m.msg)
                end += 1
                if len("\n".join(pieces)) >= len(msg.msg):
                    break
            merged = "\n".join(pieces)
            if not pieces or merged != msg.msg:
                counts["truncated_turns"] += 1
                msg = CutMessage(msg.is_sender, "cut", msg.CreateTime)
            else:
                msg.msg = _Trace(msg.msg)
                msg.msg.ids = list(range(msg.id, end + 1))
                msg.msg.bubbles = pieces
                counts["merged_turns"] += 1
        output.append(msg)
    return output


def _load_chat(proc, path, messages, counts):
    from weclone.data.chat_csv import Chat, write_chats
    folder, = write_chats([Chat(name=path.name, messages=messages)], path.parent, "chat.csv")
    loaded = proc.load_file(str(folder / "chat.csv"))
    # If Presidio filters a residual field, never match a reply across the missing message.
    by_id = {m.id: m for m in loaded}
    for m in messages:
        if m.id not in by_id:
            m.type_name, m.msg = "cut", ""
            counts["residual_pii"] += 1
            by_id[m.id] = m
    safe = [by_id[m.id] for m in messages]
    counts["text_after_privacy"] += sum(m.type_name == "文本" for m in safe)
    return _trace_groups(proc.group_consecutive_messages(safe), safe, counts)


def prepare(proc, paths, out, progress):
    from pandas import Timestamp
    from weclone.data.models import ChatMessage
    out = Path(out).resolve()
    if out.is_relative_to(REPO) or out.exists():
        raise FileExistsError("输出目录不可用")
    hashes = [_digest(p) for p in paths]
    chats, counts = read_private(paths)
    if not chats:
        raise ValueError("没有可处理的私聊")
    names = {peer for _, peer, _ in chats}
    names |= {w for name in names for w in re.findall(r"[\u4e00-\u9fff]{2,}", name)}
    policy = WeChatPrivacy(names)
    texts = list(dict.fromkeys(t for _, _, lines in chats for _, _, s, t in lines
                               if s not in SYSTEM and eligible(t)))
    progress("parsed", counts["raw"], counts["identified"])
    lookup = _entities(proc, texts, progress)
    seen = set()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        stage = work / "prepared"
        stage.mkdir()
        with (stage / "pairs.jsonl").open("w", encoding="utf8", newline="\n") as stream:
            for index, (chat, peer, lines) in enumerate(chats, 1):
                messages, table, changed = [], {}, set()
                for seq, when, speaker, raw in lines:
                    if speaker in SYSTEM or not eligible(raw):
                        counts["secret_bubbles" if CREDENTIAL.search(_normalized(raw))
                               else "other_barriers"] += 1
                        kind, text = "cut", ""
                    else:
                        spans = lookup[raw] + list(policy._spans(raw, peer))
                        text = _mask(raw, spans, table)
                        if text != raw:
                            changed.add(seq)
                            counts["redacted_bubbles"] += 1
                        kind = "文本"
                    owner = int(speaker == "我")
                    messages.append(ChatMessage(seq, str(seq), kind, owner, "self" if owner else chat,
                                                text, "", Timestamp(when)))
                grouped = _load_chat(proc, work / chat, messages, counts)
                sessions = proc.match_qa(grouped)
                counts["weclone_sessions"] += len(sessions)
                for session in sessions:
                    raw_pairs = [(m.role, m.content) for m in session.messages]
                    pairs = list(genuine_pairs(raw_pairs))
                    counts["proactive_pairs"] += len(raw_pairs)//2 - len(pairs)
                    history = []
                    last = None
                    event = fingerprint(chat, str(session.id))
                    for q, a in pairs:
                        counts["real_pairs"] += 1
                        if q.ids[-1] + 1 != a.ids[0]:
                            counts["nonadjacent"] += 1
                            history = []
                            continue
                        if last != q.ids[0] - 1:
                            history = []
                        last = a.ids[-1]
                        checked = _joined_privacy(policy, chat, event, q, a)
                        if checked.issue or checked.privacy_tier == "A":
                            counts["sensitive_pairs"] += 1
                            history = []
                            continue
                        if checked.privacy_tier == "B":
                            counts["redacted_after_merge"] += 1
                        context = [m.text for m in checked.context]
                        target = [m.text for m in checked.target]
                        turns = ["\n".join(x) for x in (context, target)]
                        sides = [_normalized(s).replace("\n", "") for s in turns]
                        if any(not re.search(r"\w", re.sub(r"\[[^\]]+\]", "", s)) for s in sides):
                            counts["unusable_pairs"] += 1
                            history = []
                            continue
                        token = fingerprint(*(re.sub(r"\s+", " ", s).casefold() for s in sides))
                        if token not in seen:
                            seen.add(token)
                            counts["submitted"] += 1
                            tier = "B" if changed.intersection(q.ids + a.ids) else checked.privacy_tier
                            row = dict(id=len(seen), chat=chat, event=event, context_ids=q.ids,
                                       target_ids=a.ids, context=context, target=target,
                                       history=history[-2:], tier=tier)
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        else:
                            counts["duplicates"] += 1
                        history.append(turns)
                if index % 8 == 0 or index == len(chats):
                    progress("match", index, len(chats), dict(counts))
        if hashes != [_digest(p) for p in paths] or not counts["submitted"]:
            raise ValueError("输入已改变或无可用问答")
        report = dict(counts=counts, inputs=hashes, sha256=_digest(stage / "pairs.jsonl"),
                      combine_minutes=proc.c.single_combine_time_window,
                      reply_minutes=proc.c.qa_match_time_window, max_chars=proc.c.messages_max_length)
        (stage / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(out)
    return report
