"""Export local comparison cards and aggregate paired outcomes for two prompt conditions."""

import argparse
import json
import statistics
from difflib import SequenceMatcher
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .results import read, store
from .heldout import normalized
from .multiturn import fitted_prompt, read_context
from .preflight import tokenizer
from .sources import read_checked


def history_echo(examples):
    counts = dict(v5=0, v6=0, reference=0)
    with_history = 0
    for case in examples:
        earlier = [normalized(m["content"]) for m in case["messages"] if m["role"] == "assistant"]
        if not earlier:
            continue
        with_history += 1
        for side in counts:
            answer = normalized(case[side])
            copied = max(SequenceMatcher(None, answer, previous, autojunk=False)
                         .find_longest_match().size for previous in earlier)
            if copied >= 20 and copied * 2 >= len(answer):
                counts[side] += 1
    return dict(with_history=with_history, **counts)


def metrics(rows):
    result = {"n": len(rows)}
    if not rows:
        return result
    for side in ("base", "tuned"):
        values = [r[side] for r in rows]
        result[side] = dict(body_nll=statistics.mean(r[side]["body"] / (r["target_tokens"]-1) for r in rows),
                            overlap=statistics.mean(v["overlap"] for v in values),
                            ended=sum(v["ended"] for v in values),
                            preferred=sum(v["other_body"] is not None and v["body"] < v["other_body"]
                                          for v in values),
                            paired=sum(v["other_body"] is not None for v in values),
                            median_chars=statistics.median(len(v["text"]) for v in values))
    result["improved"] = sum(r["tuned"]["body"] < r["base"]["body"] for r in rows)
    return result


def export(samples, context, multi, single, model, out, picks):
    manifest = read(samples / "manifest.json")
    index = read_checked(samples / "index.jsonl", manifest["checksums"]["index.jsonl"])
    checksum, prefixes = read_context(context, index)
    held = [r for r in index if r["split"] == "test"]
    prompts = read_checked(samples / "test.jsonl", manifest["checksums"]["test.jsonl"])
    def checked(folder, enriched):
        info = read(folder / "summary.json")
        spec = info["evaluation"]
        if (spec.get("context_sha256") != (checksum if enriched else None)
                or info["pairs_sha256"] != _digest(folder / "pairs.json")):
            raise ValueError("对照条件或结果摘要不符")
        return read(folder / "pairs.json"), spec
    longer, spec = checked(multi, True)
    shorter, previous = checked(single, False)
    for key in ("adapter", "baseline_adapter", "manifest", "base", "tokenizer", "max_new_tokens",
                "seed", "greedy", "thinking", "code", "metrics", "split"):
        if previous[key] != spec[key]:
            raise ValueError("两种前文条件的设置不同")
    tok = tokenizer(model)
    extended, examples = [], []
    for entry, payload, row, old in zip(held, prompts, longer, shorter, strict=True):
        ref = entry["ref"]
        if (ref != row["ref"] or ref != old["ref"] or row["reference"] != old["reference"]
                or row["reference"] != payload["completion"][0]["content"]):
            raise ValueError("对照问题或目标不一致")
        prompt = fitted_prompt(tok, prefixes[ref], payload["prompt"], 2048)
        extended.append(len(prompt)>1)
        i = entry["ordinal"]
        examples.append(dict(title=f"{i:03d} · {row['source']} · "
                             + ("判断" if row["kind"] == "judgment" else "风格")
                             + f" · {len(prompt)//2} 轮历史",
                             messages=prompt, reference=row["reference"], v5=row["base"]["text"],
                             v6=row["tuned"]["text"], single_v5=old["base"]["text"],
                             single_v6=old["tuned"]["text"]))
    positions = list(dict.fromkeys(picks + list(range(1,len(held)+1))))
    if not all(1 <= i <= len(held) for i in positions):
        raise ValueError("样本编号超出范围")
    result = {}
    for label, rows in (("single",shorter),("multi",longer)):
        result[label] = {"all": metrics(rows), "extended": metrics([r for r,yes in zip(rows,extended) if yes]),
                         "unchanged": metrics([r for r,yes in zip(rows,extended) if not yes])}
        for kind in ("judgment","style"):
            result[label][kind] = metrics([r for r in rows if r["kind"]==kind])
            result[label]["extended_"+kind] = metrics([r for r,yes in zip(rows,extended) if yes and r["kind"]==kind])
    result["history_echo"] = history_echo(examples)
    if out.resolve().is_relative_to(REPO):
        raise ValueError("展示数据必须存放在仓库外")
    out.mkdir(exist_ok=True,parents=True)
    store(out / "examples.json", [examples[i-1] for i in positions])
    store(out / "conditions.json",result)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="核对两种前文评测并导出本地展示数据")
    for name in ("samples","context","multi","single","model","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--picks",type=int,nargs="*",default=[],help="优先显示的测试编号，从 1 开始")
    result=export(**vars(parser.parse_args()))
    print(json.dumps(result,ensure_ascii=False))
