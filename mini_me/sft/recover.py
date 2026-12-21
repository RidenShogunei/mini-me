"""Reconstruct contiguous prior turns from verified local, masked source snapshots."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_me.clean import fingerprint
from mini_me.clean.pipeline import REPO, _digest
from mini_me.semantic.history_input import extract
from .evidence import _matches
from .heldout import normalized
from .samples import digest
from .sources import read_checked


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prior_wechat(rows):
    ends = {(r["chat"], r["event"], r["target_ids"][-1]): r for r in rows}
    by_ref = {}
    for row in rows:
        end = row["context_ids"][0] - 1
        pairs = []
        for texts in reversed(row["history"][-2:]):
            earlier = ends.get((row["chat"], row["event"], end))
            if not earlier:
                break
            ids = earlier["context_ids"] + earlier["target_ids"]
            pair = ["\n".join(earlier["context"]), "\n".join(earlier["target"])]
            if (pair != texts or ids != list(range(ids[0], end + 1))
                    or earlier["tier"] not in ("B", "C")):
                break
            prior_ref = f"wechat:{earlier['id']}"
            pairs.append((prior_ref, *pair, {"ref": prior_ref, "end": end, "start": ids[0]}))
            end = ids[0] - 1
        by_ref[f"wechat:{row['id']}"] = pairs[::-1]
    return by_ref


def prior_history(results, staging):
    rated = read(results / "report.json")
    source = rated["source"]
    prepared = results.parent / ("masked-" + results.name)
    meta = read(prepared / "report.json")
    shards = sorted(staging.glob(source + "-*.jsonl"))
    if (not meta["entity_masking"] or meta["sha256"] != rated["input_sha256"]
            or not shards or meta["inputs"] != [_digest(p) for p in shards]):
        raise ValueError("历史脱敏来源与分片不符")
    masked = {r["id"]: r for r in read_checked(prepared / "messages.jsonl", meta["sha256"])}
    history = {}
    for shard in shards:
        previous = []
        with shard.open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                if item.get("head"):
                    if not item["done"] or item["src"] != source:
                        raise ValueError("历史会话不完整")
                    previous = []
                    thread = fingerprint(source, item["id"])
                    ordinal = 0
                    continue
                if fingerprint(source, item["id"]) != thread or item["ord"] != ordinal:
                    raise ValueError("会话时间顺序异常")
                ordinal += 1
                posts = item["posts"]
                if not posts:
                    previous = []
                    continue
                key = fingerprint(source, item["tid"], posts[0]["id"])
                r = masked.get(key)
                ref = source + ":" + key
                if not r or r["thread"] != thread or r["ordinal"] != item["ord"]:
                    previous = []
                    continue
                # A first post sees only the earlier branch. Further steering in
                # its own turn prevents the pair from becoming future context.
                history[ref] = list(previous)
                if (len(posts) != 1 or r["position"] or r["flags"] or r["origin"] != "reply"
                        or item["excerpt"] or item["extra"] or item["cut"] or not item["done"]
                        or r["turn"] != fingerprint(source, item["tid"])
                        or not _matches(r["target"], extract(posts[0]["text"]))
                        or not _matches(r["context"], item["prior"].strip())):
                    previous = []
                    continue
                previous = (previous + [(ref, r["context"], r["target"],
                                        {"ref": ref, "thread": thread, "ordinal": item["ord"]})])[-3:]
    return history


def eligible_suffix(candidates, entry, target, assignments, text_splits, withheld):
    prefix, evidence = [], []
    for ref, question, answer, proof in reversed(candidates):
        split = entry["split"]
        texts = [normalized(x) for x in (question, answer)]
        if (ref in withheld or assignments.get(ref, split) != split or normalized(target) in texts
                or any(text_splits.get(t, set()) - {split} for t in texts)
                or any(any(mark in x for mark in ("<|", "<think>", "</think>", "<tool_", "<begin_chat>"))
                       for x in (question, answer))):
            break
        prefix[:0] = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        evidence.insert(0, proof)
    return dict(ref=entry["ref"], split=entry["split"], prefix=prefix, evidence=evidence)


def build(samples, review, wechat, history, staging, out):
    manifest = read(samples / "manifest.json")
    review_data = read(review)
    if out.exists() or out.resolve().is_relative_to(REPO) or digest(review_data) != manifest["review"]:
        raise ValueError("请检查新输出目录与审核清单")
    index = read_checked(samples / "index.jsonl", manifest["checksums"]["index.jsonl"])
    withheld = {d["ref"] for d in review_data["decisions"] if d["status"] != "approved"}
    assignments = {r["ref"]: r["split"] for r in index}
    answers, text_splits = {}, defaultdict(set)
    for split in ("train", "validation", "test"):
        file = split + ".jsonl"
        payloads = read_checked(samples / file, manifest["checksums"][file])
        for row, p in zip((r for r in index if r["split"] == split), payloads, strict=True):
            if digest(p) != row["sha256"]:
                raise ValueError("末轮样本不符")
            answers[row["ref"]] = p["completion"][0]["content"]
            for m in p["prompt"] + p["completion"]:
                t = normalized(m["content"])
                if len(t) >= 8:
                    text_splits[t].add(split)
    meta = read(wechat / "results/report.json")
    if meta["sha256"] != manifest["sources"]["wechat"]:
        raise ValueError("微信评分版本不符")
    candidates = prior_wechat(read_checked(wechat / "prepared/pairs.jsonl", meta["input_sha256"]))
    for folder in history:
        score = read(folder / "report.json")
        if score["sha256"] != manifest["sources"][score["source"]]:
            raise ValueError("历史评分版本不符")
        candidates.update(prior_history(folder, staging))
    # A shared historical message (even an unselected earlier turn) may have
    # copies on different branches. Exclude it and all history before that gap.
    owners = defaultdict(set)
    for entry in index:
        for ref, *_ in candidates.get(entry["ref"], []):
            owners[ref].add(entry["split"])
    withheld.update(k for k, splits in owners.items() if len(splits) > 1)
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "prefix.jsonl"
        with path.open("w", encoding="utf8", newline="\n") as stream:
            for row in index:
                item = eligible_suffix(candidates.get(row["ref"], ()), row, answers[row["ref"]],
                                       assignments, text_splits, withheld)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                if item["prefix"]:
                    counts[(row["split"], row["ref"].partition(":")[0])] += 1
        from .multiturn import read_context
        read_context(path, index)
        path.rename(out)
    return {"/".join(k): v for k, v in sorted(counts.items())}


def main():
    p = argparse.ArgumentParser()
    for name in ("samples", "review", "wechat", "staging", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--history", type=Path, action="append", required=True)
    args = p.parse_args()
    print(json.dumps(build(**vars(args)), ensure_ascii=False))


if __name__ == "__main__":
    main()
