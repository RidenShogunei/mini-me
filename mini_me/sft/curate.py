"""Explicit, local batch review for the first mixed SFT snapshot. No trainer imports."""

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from mini_me.clean import fingerprint
from mini_me.clean.pipeline import REPO
from .evidence import MASK, verify_history, wechat_scores
from .overlap import Groups, deduplicate, key, links, prompt
from .samples import SPLITS, build, plan
from .sources import load

RESIDUAL = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|(?:https?|file|plugin)://|[a-z]:[\\/]|"
    r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)|\d{7,}|[a-z0-9_-]{32,}", re.I)
PASTE = re.compile(r"(?m)^\s*(?:[>#]\s|\x60{3}|\|.*\|$|diff --git |Traceback \()")


def reason(row):
    if MASK.search(row.answer):
        return "masked_target"
    if RESIDUAL.search(row.answer) or any(RESIDUAL.search(t) for _, t in row.prompt):
        return "possible_identifier"
    if PASTE.search(row.answer):
        return "possible_excerpt"
    q, a = prompt(row), key(row.answer)
    if not q or not a:
        return "no_text"
    if a in q:
        return "echo"
    return None


def mix(rows, counts):
    """Keep judgments. Sample style proportionally by length without replacement."""
    chosen, bins = [], defaultdict(list)
    for r in rows:
        if r.kind == "judgment":
            chosen.append(r)
        elif r.kind == "style":
            n = len(key(r.answer))
            bins[0 if n <= 4 else 1 if n <= 12 else 2].append(r)
        else:
            raise ValueError("缺少可用的语义标签")
    total = len(rows) - len(chosen)
    want = round(len(chosen) * 2 / 3)
    if not want or total < want:
        raise ValueError("无法在不重复样本的前提下满足思维与风格配比")
    # Largest remainders allocate the final slots without oversampling short replies.
    quota = {k: len(v) * want // total for k, v in bins.items()}
    order = sorted(bins, key=lambda k: (-(len(bins[k]) * want % total), k))
    for k in order[:want - sum(quota.values())]:
        quota[k] += 1
    for k, size in quota.items():
        chosen.extend(bins[k][:size])
    counts["style_reserve"] = total - want
    return chosen


def review_candidates(pool, scores, groups):
    counts = Counter(pool.skipped)
    targets = []
    for r in pool.records.values():
        if r.ref.startswith("wechat:") and r.ref not in scores:
            counts["wechat.no_independent_evidence"] += 1
            continue
        issue = reason(r)
        if issue:
            counts[issue] += 1
        else:
            targets.append(r)
    targets.sort(key=lambda r: (r.kind != "judgment", -scores.get(r.ref, 0),
                                fingerprint("mix-v1", r.ref)))
    unique = deduplicate(targets, groups, counts)
    chosen = mix(unique, counts)
    decisions = [dict(ref=r.ref, group=fingerprint(groups.root(r.event)), kind=r.kind,
                      status="approved")
                 for r in chosen]
    return dict(schema="mini-me.review.v1", sources=pool.sources, decisions=decisions,
                method="local-batch-v1", purpose="dataset_and_preflight", training=False,
                after_quality=len(targets), after_dedup=len(unique), excluded=dict(counts))


def stratum(row):
    return row.ref.partition(":")[0] + "." + row.kind


def balanced_seed(pool, review):
    """Choose using source and kind counts only. No losses, predictions or test inspection."""
    grouped, _ = plan(pool, review, 42)
    buckets = defaultdict(Counter)
    totals = Counter()
    for _, group, row in grouped:
        for name in ("all", row.kind, stratum(row)):
            buckets[group][name] += 1
            totals[name] += 1
    n = max(1, round(len(buckets) / 10))

    def cost(seed):
        order = sorted(buckets, key=lambda g: fingerprint(str(seed), g))
        error = 0
        for part in (order[:n], order[n:2 * n]):
            actual = Counter()
            for group in part:
                actual.update(buckets[group])
            for name, size in totals.items():
                error += (10 * actual[name] - size) ** 2 / size
        return error

    return min(range(256), key=cost)


def audit(pool, review, seed):
    grouped, approved = plan(pool, review, seed)
    if len(grouped) != approved:
        raise ValueError("去重后仍有重复问答")
    splits, mix_counts = {}, {k: Counter() for k in SPLITS}
    owners = {}
    for split, group, row in grouped:
        splits[row.ref] = split
        mix_counts[split][stratum(row)] += 1
        for item in (group, row.event, *row.ids):
            if owners.setdefault(item, split) != split:
                raise ValueError("同一事件或消息跨分区")
    for edge, a, b in links([r for _, _, r in grouped]):
        if edge in {"answer", "near_answer"} or splits[a] != splits[b]:
            raise ValueError("答案重复或关联内容跨分区")
    return mix_counts


def make(wechat, history, staging, out):
    out = out.resolve()
    if out.is_relative_to(REPO) or out.exists():
        raise FileExistsError("仅在仓库外的新目录保存数据")
    pool = load(wechat, history=history)
    groups = Groups()
    scores, proof = wechat_scores(wechat, pool)
    inputs = [verify_history(path, staging, pool, groups.join) for path in history]
    review = review_candidates(pool, scores, groups)
    seed = balanced_seed(pool, review)
    mix_counts = audit(pool, review, seed)
    review.update(split_counts=mix_counts, seed=seed, evidence_sha256=proof,
                  history_inputs=inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        (stage / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2),
                                           encoding="utf8")
        report = build(pool, review, stage / "samples", seed)
        stage.rename(out)
    return dict(after_quality=review["after_quality"], after_dedup=review["after_dedup"],
                excluded=review["excluded"], seed=seed, groups=report["groups"],
                counts=report["counts"], composition=mix_counts, training=False)


def main():
    parser = argparse.ArgumentParser(description="构造本地首版混合数据，保留审核依据，不启动训练")
    parser.add_argument("--wechat", type=Path, required=True)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make(args.wechat, args.history, args.staging, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
