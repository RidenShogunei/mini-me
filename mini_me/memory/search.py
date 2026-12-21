"""Rank only the current authorized snapshot. No cloud embedding fallback."""

import hashlib
import re
import sqlite3
from collections import Counter

from .store import Evidence


class Encoder:
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        with (path / "model.safetensors").open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != (
                    "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"):
                raise ValueError("expected BAAI/bge-small-zh-v1.5")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                               use_safetensors=True).cpu().eval()
        self.torch = torch

    def encode(self, texts, query=False):
        import numpy as np

        if query:
            texts = ["为这个句子生成表示以用于检索相关文章：" + q for q in texts]
        blocks = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 64):
                tokens = self.tokenizer(texts[start:start+64], padding=True, truncation=True,
                                        max_length=512, return_tensors="pt")
                vec = self.model(**tokens).last_hidden_state[:, 0]
                blocks.append(self.torch.nn.functional.normalize(vec).numpy())
        return np.vstack(blocks)


def resolve(question, aliases):
    # Caller supplies the authorized directory. Unknown people must not fall back to self.
    people = {owner for alias, owner in aliases.items() if alias in question}
    if len(people) == 1:
        return next(iter(people))
    if not people and re.match(r"你(?!的?(?:朋友|同事|同学|家人|邻居))|明天说好|第\d+天你", question):
        return "本人"
    return None


_AT = re.compile(r"^(?:我|你|本人)?在")


def personal_question(question, cards):
    """The workbench has one owner, no directory of authorized third parties."""
    q = question.strip().rstrip("？?。 ")
    if not q or re.search(r"朋友|同事|同学|家人|邻居|同伴|父母|爸爸|妈妈|室友|"
                          r"同桌|同僚|队友|领导|上司|老板|别人|(?<!吉)他|她|你们|我们|谁的|知道|觉得", q):
        return False
    if any(q == c.key for c in cards):
        return True
    if _AT.match(q):
        return bool(mentioned_values(q, (c.value for c in cards if "/" in c.key)))
    q = re.sub(r"^(?:我|本人)", "你", q)
    return resolve(q, {}) == "本人"


def mentioned_values(question, values):
    """Prefer the longest name at each position and keep separate mentions."""
    names = {v for v in values if len(v) >= 2 and v in question}
    if not names:
        return set()
    if at := _AT.match(question):
        # Parse the location independently of the index. A withdrawn or unknown
        # 青石湖 must never turn into a query about the shorter name 青石.
        place = re.split(r"(?:需要|应该|要|该)?(?:带|用|穿|准备|拿|选)|的|[，,：:]",
                         question[at.end():], maxsplit=1)[0].strip()
        if place in names:
            return {place}
        requested = {s.strip() for s in re.split(r"和|与|、|以及", place)}
        return requested if requested <= names else set()
    pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
    return set(re.findall(pattern, question))


def terms(text):
    import jieba
    return [word.lower() for word in jieba.cut_for_search(text)
            if re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{2,}", word)
            and word not in {"本人", "现在", "什么", "哪个", "怎么", "你们", "哪种",
                             "哪里", "后来", "为什么", "最近", "这个", "主要", "已经"}]


class Search:
    def __init__(self, store, encoder=None):
        self.store = store
        self.encoder = encoder
        self.snapshot = None
        self.vectors = {}
        self.cache = {}

    def prepare(self, scope, subject, day):
        version = self.store.version()
        stamp = version, scope, subject, day
        if self.snapshot == stamp:
            return
        if not self.snapshot or self.snapshot[0] != version:
            self.close()
        if stamp in self.cache:
            self.index, self.cards, self.conflicts, self.matrix = self.cache[stamp]
            self.snapshot = stamp
            return
        self.snapshot = None
        self.index = sqlite3.connect(":memory:")
        self.index.execute("CREATE VIRTUAL TABLE docs USING fts5(words)")
        self.matrix = None
        cards, self.conflicts = self.store.visible_slots(scope, subject, day)
        self.cards = {i: c for i, c in enumerate(cards, 1)}
        with self.index:
            self.index.execute("DELETE FROM docs")
            self.index.executemany("INSERT INTO docs(rowid,words) VALUES(?,?)",
                                   ((i, " ".join(terms(c.text()))) for i, c in self.cards.items()))
        if self.encoder and cards:
            import numpy as np
            missing = [c for c in cards if c.id not in self.vectors]
            if missing:
                matrix = self.encoder.encode([c.text() for c in missing])
                self.vectors.update((c.id, row) for c, row in zip(missing, matrix, strict=True))
            self.matrix = np.stack([self.vectors[c.id] for c in cards])
        if len(self.cache) >= 3:
            self.cache.pop(next(iter(self.cache)))[0].close()
        self.cache[stamp] = self.index, self.cards, self.conflicts, self.matrix
        self.snapshot = stamp

    def lookup(self, question, *, scope, subject, day, dense=False, threshold=0.64,
               graph_ids=(), limit=3):
        if not subject or not scope:
            return Evidence()
        self.prepare(scope, subject, day)
        words = terms(question)
        exact = [i for i, c in self.cards.items() if c.key == question]
        if not exact:
            exact = [i for i, c in self.cards.items() if c.key in question]
        lexical = [r[0] for r in self.index.execute(
            "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank,rowid LIMIT 20",
            (" OR ".join('"' + w + '"' for w in words),))] if words else []
        # Named values constrain sibling attributes to their own explicit topics.
        # If an attribute was revoked, never substitute the same key from another event.
        scoped = [c for c in self.cards.values() if "/" in c.key]
        names = mentioned_values(question, (c.value for c in scoped))
        if scoped and _AT.match(question) and not names:
            return Evidence()
        topics = {(c.event_id, c.entity_id, c.key.partition("/")[0])
                  for c in scoped if c.value in names}
        attrs = {c.key.partition("/")[2] for c in self.cards.values()
                 if "/" in c.key and c.key.partition("/")[2] in question}
        explicit_topic = any("/" in self.cards[i].key for i in exact)
        constrained = topics and not explicit_topic and (attrs or _AT.match(question))
        for event, entity, key in self.conflicts:
            if constrained and (event, entity, key.partition("/")[0]) not in topics:
                continue
            if key in question or set(terms(key)).intersection(words):
                return Evidence(conflict=True)
        if not self.cards:
            return Evidence()
        if constrained:
            if len(topics) != 1:
                return Evidence(conflict=True)
            exact = [i for i, c in self.cards.items()
                     if (c.event_id, c.entity_id, c.key.partition("/")[0]) in topics
                     and c.key.partition("/")[2] in attrs]
            if graph_ids:
                exact = [i for i in exact if self.cards[i].id in graph_ids]
            if not exact:
                return Evidence()
        ranks = [exact[:20], lexical]
        if graph_ids and not exact:
            # Never pass graph text into prompts. Resolve against this visible snapshot.
            visible = {c.id: i for i, c in self.cards.items()}
            ranks.append(list(dict.fromkeys(visible[cid] for cid in graph_ids
                                            if cid in visible))[:20])
        if dense:
            import numpy as np
            scores = self.matrix @ self.encoder.encode([question], query=True)[0]
            ranks.append([int(i + 1) for i in np.argsort(-scores, kind="stable")[:20]
                          if scores[i] >= threshold])
        votes = Counter()
        for route in ranks:
            for n, rid in enumerate(route, 1):
                votes[rid] += 1 / (60 + n)
        # visible() already resolves duplicates by attribute. One source may
        # establish several distinct attributes in the same sentence.
        chosen = []
        for rid, _ in votes.most_common(20):
            card = self.cards[rid]
            if exact and rid not in exact:
                continue
            chosen.append(card)
            if len(chosen) >= max(1, min(limit, 12)):
                break
        if self.snapshot[0] != self.store.version():
            return Evidence()
        return Evidence(tuple(chosen))

    def close(self):
        for index, *_ in self.cache.values():
            index.close()
        self.cache.clear()
        self.vectors.clear()
        self.snapshot = None
