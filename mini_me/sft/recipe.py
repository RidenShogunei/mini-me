"""Reweight a verified training partition without modifying the shared snapshot."""

from collections import Counter, defaultdict

from mini_me.clean import fingerprint
from .samples import digest


def draw(kinds, percent, seed=42):
    """Replace only the minimum number of positions. Use each row at most twice."""
    bins = defaultdict(list)
    for i, kind in enumerate(kinds):
        bins[kind].append(i)
    if not 0 < percent < 100 or set(bins) != {"judgment", "style"}:
        raise ValueError("配比需包含判断和风格两类")
    count = len(kinds)
    desired = round(count * percent / 100)
    if desired == 0 or desired == count:
        raise ValueError("抽样数量不足以保留两类样本")
    delta = desired - len(bins["judgment"])
    add, remove = ("judgment", "style") if delta > 0 else ("style", "judgment")

    def key(i):
        return fingerprint(str(seed), "mix", str(i))

    fill = sorted(bins[add], key=key)
    if abs(delta) > len(fill):
        raise ValueError("指定配比需要将同一条记录使用两次以上")
    indices = list(range(count))
    for j, slot in enumerate(sorted(bins[remove], key=key)[:abs(delta)]):
        indices[slot] = fill[j]
    return indices


def resample(data, records, percent):
    if set(data) != {"train", "validation"} or len(records) != len(data["train"]):
        raise ValueError("数据分区与抽样索引不一致")
    indices = draw([r.kind for r in records], percent)
    sources = Counter(records[i].ref.partition(":")[0] for i in indices)
    kinds = Counter(records[i].kind for i in indices)
    tokens = Counter()
    for i in indices:
        tokens[records[i].kind] += sum(x != -100 for x in data["train"][i]["labels"])
    info = dict(target_percent=percent, unique=len(set(indices)), draws=len(indices),
                selection_sha256=digest(indices), kinds=kinds, sources=sources,
                supervised_tokens=tokens)
    return dict(data, train=[data["train"][i] for i in indices]), info
