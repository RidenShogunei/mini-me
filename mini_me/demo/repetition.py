"""Retry looping chat replies without penalizing vocabulary from the user's prompt."""

import re
from difflib import SequenceMatcher

from mini_me.demo.qwen35 import brief_decode
from mini_me.sft.compare import decode


def loop_boundary(text):
    """Return the start of the first duplicate cycle, in original character offsets."""
    clauses = list(re.finditer(r"[^，,。！？!?；;\n]+", text))
    words = [c.group().strip().casefold() for c in clauses]
    for start in range(len(words)):
        for size in (1, 2, 3):
            unit = words[start:start + size]
            length = sum(map(len, unit))
            if not unit or length < 5:
                continue
            repeats = 2 if length >= 20 else 3
            end = start + size * repeats
            if end <= len(words) and words[start:end] == unit * repeats:
                return clauses[start + size].start()
    # Also catch concatenated loops without punctuation boundaries.
    match = re.search(r"(.{6,80}?)(?:\1){2,}", text)
    return match.end(1) if match else None


class StopLoop:
    """Check the generated suffix of a single chat every eight tokens."""

    def __init__(self, tok, prefix_length, *, thinking=False):
        self.tok = tok
        self.prefix_length = prefix_length
        self.thinking = thinking
        self.stopped = False

    def __call__(self, input_ids, scores, **kwargs):
        if (input_ids.shape[1] - self.prefix_length) % 8:
            return False
        text = self.tok.decode(input_ids[0, self.prefix_length:].tolist(),
                               skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if self.thinking:
            text = text.partition("</think>")[2]
        self.stopped = loop_boundary(text) is not None
        return self.stopped


class ReplyPenalty:
    def __init__(self, prefix_length, previous_ids=()):
        from transformers import NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor
        self.prefix_length = prefix_length
        self.penalty = RepetitionPenaltyLogitsProcessor(1.18)
        self.block = NoRepeatNGramLogitsProcessor(6)
        self.past_phrases = {}
        for pos in range(5, len(previous_ids)):
            key = tuple(previous_ids[pos - 5:pos])
            self.past_phrases.setdefault(key, set()).add(previous_ids[pos])

    def __call__(self, input_ids, scores):
        reply = input_ids[:, self.prefix_length:]
        if not reply.shape[1]:
            return scores
        scores = self.block(reply, self.penalty(reply, scores))
        if self.past_phrases and reply.shape[1] >= 5:
            for row, suffix in enumerate(reply[:, -5:].tolist()):
                blocked = self.past_phrases.get(tuple(suffix))
                if blocked:
                    scores[row, list(blocked)] = -float("inf")
        return scores


def repair_history(messages):
    """Keep the first cycle of a looping model turn when rebuilding the prompt."""
    cleaned = []
    for turn in messages:
        cut = loop_boundary(turn["content"]) if turn["role"] == "assistant" else None
        if cut is not None:
            turn = dict(turn, content=turn["content"][:cut].rstrip("，,；; \n"))
        cleaned.append(turn)
    if cleaned != messages:
        cleaned.insert(0, dict(role="system", content="用第一人称接着聊天，回应对方最新一句。已经说过的事不必重复，可以简短回应。"))
    return cleaned


def copied_reply(text, previous):
    if not previous:
        return False
    text, previous = ("".join(s.casefold().split()) for s in (text, previous))
    match = SequenceMatcher(None, text, previous, autojunk=False).find_longest_match()
    return match.size >= 16 and match.size >= len(text) * 0.7


def repeated_ending(text):
    """Catch recurring long clause endings without blocking parallel openings."""
    clauses = re.split(r"[，,。！？!?；;\n]+", text)
    endings = [re.search(r"[\u4e00-\u9fff]{8}$", part.strip().removesuffix("了"))
               for part in clauses]
    tails = [match.group() if match else None for match in endings]
    return any(tail and tails[max(0, i - 5):i].count(tail) >= 2
               for i, tail in enumerate(tails))


def chat_reply(model, tok, ids, max_new, update, previous="", *, sample=False,
               thinking=False, protection=True):
    def generate(**options):
        if protection:
            options["stopping_criteria"] = [StopLoop(tok, len(ids), thinking=thinking)]
        if thinking:
            result = brief_decode(model, tok, ids, **options)
            if not result["text"]:
                raise ValueError("思考未正常结束，消息已保留。请重发或关闭 Thinking 后重试。")
            return result
        result = decode(model, tok, [ids], max_new, sample=sample, **options)[0]
        if any(tag in result["text"] for tag in ("<think>", "</think>")):
            raise ValueError("回复格式异常，消息已保留，请重新发送。")
        return result

    answer = generate()
    if not protection or (loop_boundary(answer["text"]) is None
                          and not copied_reply(answer["text"], previous)
                          and not repeated_ending(answer["text"])):
        return answer
    update(stage="检测到重复，重新生成")
    previous_ids = tok.encode(previous, add_special_tokens=False) if previous else ()
    revised = generate(logits_processor=[ReplyPenalty(len(ids), previous_ids)])
    boundary = loop_boundary(revised["text"])
    if boundary is not None:
        revised["text"] = revised["text"][:boundary].rstrip("，,；; \n")
        revised.update(stop_reason="repetition", ended=False)
    if (not revised["text"].strip() or copied_reply(revised["text"], previous)
            or loop_boundary(revised["text"]) is not None or repeated_ending(revised["text"])):
        raise ValueError("模型仍在重复，已停止。消息已保留，可以重新发送。")
    return dict(revised, retried=True)
