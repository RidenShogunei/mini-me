"""Paired held-out diagnostics. Only the completion and EOS contribute to likelihood."""

import math
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass

from mini_me.clean import fingerprint
from .preflight import encode


@dataclass(frozen=True)
class Case:
    ref: str
    kind: str
    group: str
    prompt: tuple
    response: tuple
    text: str

    @property
    def source(self):
        return self.ref.partition(":")[0]


def cases(tok, pool, test_index, limit):
    examples = []
    for entry in test_index:
        if entry["split"] != "test":
            continue
        row = pool.records[entry["ref"]]
        messages = [dict(role=k, content=t) for k, t in row.prompt]
        tokens = encode(tok, messages, row.answer, limit)
        first = next(i for i, v in enumerate(tokens["labels"]) if v != -100)
        # Build generation inputs separately. Labels cannot affect the prefix.
        prompt = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False)
        if prompt != tokens["input_ids"][:first]:
            raise ValueError("生成前缀与监督边界不一致")
        examples.append(Case(row.ref, row.kind, entry["group"], tuple(prompt),
                             tuple(tokens["labels"][first:]), row.answer))
    if not examples or len({x.ref for x in examples}) != len(examples):
        raise ValueError("测试集为空或存在重复项")
    return examples


def distractors(examples):
    """Match a question from a different event. Reuse is allowed in small strata."""
    result = {}
    for row in examples:
        options = [x for x in examples if x.source == row.source and x.kind == row.kind
                   and x.group != row.group and x.prompt != row.prompt]
        if options:
            result[row.ref] = min(
                options, key=lambda x: (abs(len(x.prompt) - len(row.prompt)),
                                        fingerprint(row.ref, x.ref))
            ).ref
    return result


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def overlap(answer, reference):
    """Character-level LCS F1. A lexical metric only, insensitive to whitespace."""
    a, b = normalized(answer), normalized(reference)
    if not a or not b:
        return 0.0
    last = [0] * (len(b) + 1)
    for char in a:
        current = [0]
        for j, other in enumerate(b):
            current.append(last[j] + 1 if char == other else max(last[j + 1], current[j]))
        last = current
    return 2 * last[-1] / (len(a) + len(b))


def describe(items):
    if not items:
        raise ValueError("空测试子集")
    result = dict(n=len(items), groups=len({r["group"] for r in items}),
                  reference_median=statistics.median(len(r["reference"]) for r in items))
    for side in ("base", "tuned"):
        outputs = [r[side] for r in items]
        tokens = sum(r["target_tokens"] for r in items)
        nll = sum(o["nll"] for o in outputs) / tokens
        conditional = [o for o in outputs if o["other_body"] is not None]
        common = Counter(normalized(o["text"]) for o in outputs)
        result[side] = dict(
            nll=nll, ppl=math.exp(nll),
            body_ppl=math.exp(sum(o["body"] for o in outputs) / (tokens - len(items))),
            overlap=statistics.mean(o["overlap"] for o in outputs),
            exact=sum(normalized(r[side]["text"]) == normalized(r["reference"]) for r in items),
            median_chars=statistics.median(len(o["text"]) for o in outputs),
            truncated=sum(not o["ended"] for o in outputs),
            empty=sum(not o["text"].strip() for o in outputs),
            distinct=len(common), most_common_count=max(common.values()),
            paired_context=len(conditional),
            preferred_context=sum(o["body"] < o["other_body"] for o in conditional))
    result["lower_nll"] = sum(r["tuned"]["nll"] < r["base"]["nll"] for r in items)
    result["higher_overlap"] = sum(r["tuned"]["overlap"] > r["base"]["overlap"] for r in items)
    result["lower_overlap"] = sum(r["tuned"]["overlap"] < r["base"]["overlap"] for r in items)
    return result


def summary(rows):
    result = {"all": describe(rows)}
    for key in ("source", "kind"):
        for label in sorted({row[key] for row in rows}):
            result[label] = describe([r for r in rows if r[key] == label])
    return result
