"""Measure retrieval in fresh processes. These inputs are synthetic only."""

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .runtime import offline, write
from .fixtures import development, scenarios
from .search import Encoder, Search, resolve
from .store import Card, Store

ALIASES = {"阿禾": "阿禾", "小禾": "阿禾"}


def lookup(engine, case, dense, threshold):
    return engine.lookup(case.question, scope="sandbox", day=case.day,
                         subject=resolve(case.question, ALIASES), dense=dense, threshold=threshold)


def tune(encoder):
    results = []
    for cards, case in development():
        store = Store(":memory:")
        store.put(cards)
        engine = Search(store, encoder)
        engine.prepare("sandbox", "本人", case.day)
        result = dict(case=case.group)
        for threshold in (0.55, 0.60, 0.64, 0.68, 0.72):
            ev = lookup(engine, case, True, threshold)
            result[str(threshold)] = (tuple(c.id for c in ev.cards) == case.need
                                      and ev.conflict == case.conflict)
        results.append(result)
        engine.close()
        store.close()
    return {k: sum(r[k] for r in results) for k in results[0] if k != "case"}


def noise(count):
    for i in range(count):
        key = ("书架整理", "相册归档", "花盆养护", "茶叶批次", "纸张库存",
               "拼图进度", "抽屉标签", "快递包装", "手工笔记", "菜谱记录")[i % 10]
        yield Card(f"n{i}", f"s{i}", "sandbox", f"{key}第{i}项", f"标记为{i % 47}组",
                   kind="event")


def timing(engine, cases, dense, threshold, tok):
    samples = []
    for i in range(210):
        case = cases[(i * 17) % len(cases)]
        start = time.perf_counter()
        lookup(engine, case, dense, threshold).limited(tok)
        if i >= 10:
            samples.append((time.perf_counter() - start) * 1000)
    return dict(p50=median(samples), p95=sorted(samples)[189], max=max(samples), ms=samples)


def run(root, out, arm, threshold):
    attempts = offline()
    import psutil

    proc = psutil.Process()
    before = proc.memory_info().rss
    start = time.perf_counter()
    from mini_me.sft.preflight import tokenizer
    tok = tokenizer(root / "base-check/models/Qwen3.5-4B")
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("output belongs outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    dense = arm != "C"
    encoder = Encoder(root / "memory-v1/bge") if dense else None
    if arm == "dev":
        print(tune(encoder))
        return
    store = Store(out / f"{arm}.sqlite")
    cards, cases = scenarios()
    store.put(cards)
    engine = Search(store, encoder)
    lookup(engine, cases[0], dense, threshold).limited(tok)
    cold = time.perf_counter() - start
    hits = []
    for case in cases:
        packet = lookup(engine, case, dense, threshold).limited(tok)
        hits.append(dict(question=case.question, **asdict(packet)))
    write(out / f"{arm}-hits.json", hits)
    print("hits ready", arm, cold, flush=True)
    begin = time.perf_counter()
    store.put(noise(10000 - len(cards)))
    engine.prepare("sandbox", "本人", 30)
    build = time.perf_counter() - begin
    metrics = timing(engine, cases, dense, threshold, tok)
    memory = proc.memory_info()
    metrics.update(attempts=attempts, build=build, cold=cold, rss=memory.rss,
                   rss_delta=memory.rss - before, peak=getattr(memory, "peak_wset", None),
                   threshold=threshold, count=store.db.execute("SELECT count(*) FROM cards").fetchone()[0])
    write(out / f"{arm}-perf.json", metrics)
    print({k: v for k, v in metrics.items() if k != "ms"})
    engine.close()
    store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=["C", "D", "dev"])
    parser.add_argument("--threshold", type=float, default=0.64)
    args = parser.parse_args()
    run(args.root, args.out, args.arm, args.threshold)
