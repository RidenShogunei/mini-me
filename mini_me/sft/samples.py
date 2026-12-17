"""Approved turns -> grouped TRL prompt/completion data and a separate provenance index."""

import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from mini_me.clean import fingerprint
from mini_me.clean.pipeline import REPO, _digest, _line

SPLITS = ("train", "validation", "test")
SCHEMA = "mini-me.sft.v1"


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def decisions(pool, review):
    if review.get("schema") != "mini-me.review.v1" or review["sources"] != pool.sources:
        raise ValueError("审核清单与清洗快照不匹配")
    seen, selected = set(), {}
    for item in review["decisions"]:
        ref = item["ref"]
        if ref in seen or ref not in pool.records:
            raise ValueError("审核项重复、缺失或不可用")
        seen.add(ref)
        if item["status"] in {"pending", "rejected", "revoked"}:
            continue
        if item["status"] != "approved" or not isinstance(item.get("group"), str) or not item["group"].strip():
            raise ValueError("需要有效审核状态和跨来源事件组")
        selected[ref] = item["group"].strip()
    if not selected:
        raise ValueError("没有通过审核的样本")
    return selected


def _key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def _partition(rows, selected, seed):
    # Union even if a duplicate will be removed. It can connect two different groups.
    parent, owners, unique = {}, {}, {}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        parent[r.ref] = r.ref
        prompt = digest([(role, _key(text)) for role, text in r.prompt])
        keys = [("event", r.event), ("group", selected[r.ref]), ("prompt", prompt)]
        keys.extend(("message", x) for x in r.ids)
        for key in keys:
            prior = owners.setdefault(key, r.ref)
            left, right = root(prior), root(r.ref)
            parent[max(left, right)] = min(left, right)
        unique.setdefault((prompt, _key(r.answer)), r)

    members = defaultdict(list)
    for row in rows:
        members[root(row.ref)].append(row.ref)
    groups = {k: fingerprint(*sorted(v)) for k, v in members.items()}
    ordered = sorted(groups.values(), key=lambda g: fingerprint(str(seed), g))
    if len(ordered) < 3:
        raise ValueError("至少需要三个独立事件组才能同时隔离训练、验证和测试")
    n = max(1, round(len(ordered) / 10))
    split = {g: "test" if i < n else "validation" if i < 2 * n else "train"
             for i, g in enumerate(ordered)}
    for row in unique.values():
        group = groups[root(row.ref)]
        yield split[group], group, row


def example(row):
    return {"prompt": [dict(role=role, content=text) for role, text in row.prompt],
            "completion": [dict(role="assistant", content=row.answer)]}


def plan(pool, review, seed):
    if review.get("seed", seed) != seed:
        raise ValueError("分区种子与审核清单不符")
    selected = decisions(pool, review)
    rows = [pool.records[ref] for ref in sorted(selected)]
    return list(_partition(rows, selected, seed)), len(rows)


def build(pool, review, out, seed=None):
    if seed is None:
        seed = review.get("seed", 42)
    out = Path(out).resolve()
    if out.is_relative_to(REPO) or out.exists():
        raise FileExistsError("仅允许新的仓库外输出目录")
    grouped, approved = plan(pool, review, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        with (stage / "index.jsonl").open("x", encoding="utf8", newline="\n") as index:
            for split in SPLITS:
                with (stage / f"{split}.jsonl").open("x", encoding="utf8", newline="\n") as stream:
                    for name, group, row in grouped:
                        if name != split:
                            continue
                        counts[name] += 1
                        payload = example(row)
                        _line(stream, payload)
                        _line(index, dict(ref=row.ref, split=name, group=group, ordinal=counts[name],
                                          event=row.event, sha256=digest(payload)))
        report = dict(schema=SCHEMA, sources=pool.sources, review=digest(review),
                      seed=seed, groups=len({g for _, g, _ in grouped}), counts=dict(counts),
                      duplicates=approved-len(grouped), training=False,
                      checksums={p.name: _digest(p) for p in sorted(stage.iterdir())})
        (stage / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(out)
    return report
