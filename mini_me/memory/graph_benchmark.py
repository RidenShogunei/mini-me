"""Offline lexical vs graph retrieval on synthetic scenarios. JSON on stdout."""

import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ALIASES = {"阿禾": "阿禾", "小禾": "阿禾"}


def grade(case, evidence):
    ids = tuple(card.id for card in evidence.cards)
    need = tuple(case.need)
    return {
        "ids": ids,
        "complete": bool(need) and set(need) <= set(ids),
        "hits": len(ids),
        "conflict_ok": bool(evidence.conflict) is bool(case.conflict),
    }


def quality(case, arm):
    ids = arm["ids"]
    if case.conflict:
        return 1 if arm["conflict_ok"] and not ids else 0
    if case.need:
        extra = sum(1 for i in ids if i not in case.need)
        return (100 if arm["complete"] and arm["conflict_ok"] else 0) - extra
    return 1 if arm["hits"] == 0 and arm["conflict_ok"] else 0


def _pct(samples, p):
    ordered = sorted(samples)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))]


def aggregate(rows):
    need = [r for r in rows if r["need"]]
    blank = [r for r in rows if not r["need"]]
    conf = [r for r in rows if r["conflict"]]
    signs = []
    for row in rows:
        delta = quality(row["case"], row["graph"]) - quality(row["case"], row["base"])
        signs.append((delta > 0) - (delta < 0))

    def arm_time(key):
        samples = [r[key] for r in rows]
        return {"p50": statistics.median(samples) if samples else None,
                "p95": _pct(samples, 0.95), "max": max(samples) if samples else None}

    def accuracy(key):
        if not conf:
            return None
        return sum(r[key]["conflict_ok"] for r in conf) / len(conf)

    return {
        "cases": len(rows),
        "need": {
            "n": len(need),
            "baseline_complete": sum(r["base"]["complete"] for r in need),
            "graph_complete": sum(r["graph"]["complete"] for r in need),
        },
        "no_need": {
            "n": len(blank),
            "baseline_hits": sum(bool(r["base"]["hits"]) for r in blank),
            "graph_hits": sum(bool(r["graph"]["hits"]) for r in blank),
        },
        "conflict": {
            "n": len(conf),
            "baseline_accuracy": accuracy("base"),
            "graph_accuracy": accuracy("graph"),
        },
        "paired": {
            "wins": sum(s > 0 for s in signs),
            "losses": sum(s < 0 for s in signs),
            "ties": sum(s == 0 for s in signs),
        },
        "timings_ms": {"baseline": arm_time("base_ms"), "graph": arm_time("graph_ms")},
    }


async def collect():
    from .fixtures import scenarios
    from .graphiti_index import GraphitiIndex
    from .local_graph import LocalGraph
    from .manager import MemoryManager
    from .search import Search, resolve
    from .store import Store

    cards, cases = scenarios()
    store = Store(":memory:")
    rows = []
    search = Search(store)
    try:
        store.put(cards)
        groups = {}
        for case in cases:
            groups.setdefault((resolve(case.question, ALIASES), case.day), []).append(case)
        with tempfile.TemporaryDirectory(prefix="graph-bench-") as tmp:
            root = Path(tmp)
            ordered = sorted(groups.items(), key=lambda item: (str(item[0][0]), item[0][1]))
            for n, ((subject, day), batch) in enumerate(ordered, 1):
                local = LocalGraph(root / f"part-{n}.graph")
                try:
                    manager = None
                    if subject:
                        manager = MemoryManager(search, graph=GraphitiIndex(local, f"sandbox:{subject}:{day}"))
                        await manager.project(scope="sandbox", subject=subject, day=day)
                        search.prepare("sandbox", subject, day)
                    for case in batch:
                        started = time.perf_counter()
                        base_ev = search.lookup(case.question, scope="sandbox", subject=subject, day=day, dense=False)
                        base_ms = (time.perf_counter() - started) * 1000
                        started = time.perf_counter()
                        graph_ev = await manager.lookup(case.question, scope="sandbox", subject=subject, day=day) if manager else base_ev
                        graph_ms = (time.perf_counter() - started) * 1000
                        if manager and manager.graph_failed:
                            raise RuntimeError("graph benchmark cannot use fallback results")
                        rows.append({
                            "case": case,
                            "need": tuple(case.need),
                            "conflict": bool(case.conflict),
                            "base": grade(case, base_ev),
                            "graph": grade(case, graph_ev),
                            "base_ms": base_ms,
                            "graph_ms": graph_ms,
                        })
                finally:
                    local.close()
    finally:
        search.close()
        store.close()
    return aggregate(rows)


def main():
    json.dump(asyncio.run(collect()), sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
