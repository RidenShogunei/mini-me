"""Deterministic comparisons on normalized copies. Never rewrite the SFT text."""

import unicodedata
from collections import Counter, defaultdict

from .evidence import MASK


def key(text):
    normalized = unicodedata.normalize("NFKC", MASK.sub("", text)).casefold()
    return "".join(c for c in normalized if c.isalnum() or c in "+−=<>%")


def prompt(row):
    return key("\n".join(text for _, text in row.prompt))


class Groups:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parent[max(a, b)] = min(a, b)


def similar(texts):
    """Exact Dice threshold of 0.90 on distinct character trigrams, lengths >= 12."""
    seen, sizes = defaultdict(list), {}
    for ref, text in texts.items():
        if len(text) < 12:
            continue
        grams = {text[i:i + 3] for i in range(len(text) - 2)}
        if len(grams) < 6:
            continue
        sizes[ref] = len(grams)
        overlap = Counter()
        for g in grams:
            overlap.update(seen[g])
            seen[g].append(ref)
        for other, common in overlap.items():
            if 20 * common >= 9 * (len(grams) + sizes[other]):
                yield ref, other


def links(rows):
    """References might be from different sources or later discarded during sampling."""
    questions = {r.ref: prompt(r) for r in rows}
    answers = {r.ref: key(r.answer) for r in rows}
    for name, texts in [("question", questions), ("answer", answers)]:
        first = {}
        for ref, text in texts.items():
            if text in first:
                yield name, ref, first[text]
            else:
                first[text] = ref
        for a, b in similar({r: t for t, r in first.items()}):
            yield "near_" + name, a, b

    # Keep an answer with other questions that quote it, including across sources.
    starts = defaultdict(list)
    for ref, text in answers.items():
        if len(text) >= 12:
            starts[text[:12]].append(ref)
    for ref, text in questions.items():
        for prefix in {text[i:i + 12] for i in range(len(text) - 11)}:
            for other in starts.get(prefix, ()):
                if other != ref and answers[other] in text:
                    yield "quoted", ref, other


def deduplicate(rows, groups, counts):
    """Input order represents preference. Retain one answer per duplicate cluster."""
    matches = Groups()
    by_ref = {r.ref: r for r in rows}
    for edge, a, b in links(rows):
        if edge in ("answer", "near_answer"):
            matches.join(a, b)
            # Repeated interjections alone are not evidence of the same event.
            if edge == "answer" and len(key(by_ref[a].answer)) < 8:
                continue
        groups.join(by_ref[a].event, by_ref[b].event)
    retained, seen, pairs, answers = {}, set(), set(), set()
    for r in rows:
        a = key(r.answer)
        pair = (prompt(r), a)
        cluster = matches.root(r.ref)
        if cluster not in seen:
            retained[r.ref] = r
            seen.add(cluster)
        else:
            if pair in pairs:
                counts["duplicate_pair"] += 1
            elif a in answers:
                counts["repeated_answer"] += 1
            else:
                counts["near_answer"] += 1
        pairs.add(pair)
        answers.add(a)
    return list(retained.values())
