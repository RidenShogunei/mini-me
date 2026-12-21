"""Offline execution and publication. Run in a dedicated Python process per snapshot."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .classify import LABELS, LocalGPU
from .score import categorize, load_pairs, quality, _write


def model_id(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix in {".json", ".safetensors", ".txt"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("缺少离线模型")
    record = [(p.name, _digest(p)) for p in files]
    record.append(("worker", _digest(Path(__file__).with_name("inference.py"))))
    return hashlib.sha256(json.dumps(record).encode()).hexdigest()


def _save(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return _digest(path)


def run(proc, root, python, model, progress, *, quality_only=False):
    root = Path(root).resolve(strict=True)
    if root.is_relative_to(REPO) or (root / "results").exists():
        raise FileExistsError("输出必须在仓库外，且不能覆盖完成的快照")
    if Path(proc.c.dataset_dir).resolve() != root / "native":
        raise ValueError("WeClone 输出路径不符")
    items = load_pairs(root)
    digest = model_id(model)
    cache = root / "cache" / digest
    cache.mkdir(parents=True, exist_ok=True)
    with LocalGPU(python, model) as gpu:
        scored = quality(proc, items, gpu, cache, progress)
        passed = [r for r in scored if r["passed"]]
        if quality_only:
            progress("quality_complete", len(scored), len(passed))
            return
        labeled = categorize(scored, gpu, cache, progress)
        reviewed = categorize(labeled, gpu, cache, progress, verify=True)
    final = resolve(scored, reviewed)
    report = metrics(final)
    report.update(model=model.name, model_sha256=digest, input_sha256=_digest(root / "prepared" / "pairs.jsonl"),
                  threshold=proc.c.clean_dataset.llm.accept_score, training=False)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "results"
        output.mkdir()
        report["sha256"] = _save(output / "assessment.jsonl", final)
        _write(output / "report.json", report)
        output.rename(root / "results")
    progress("complete", report["disposition"])
    return report


def resolve(scored, reviewed):
    """Include low scores in both checks. Keep disagreements separate and reversible."""
    ids = [r["id"] for r in scored]
    if ids != [r["id"] for r in reviewed] or len(set(ids)) != len(ids):
        raise ValueError("分类与复核未逐条覆盖")
    output = []
    for source, row in zip(scored, reviewed, strict=True):
        if (any(row[k] != v for k, v in source.items()) or row["category"] not in LABELS
                or row["verification"] not in {"有", "无", "无关"}):
            raise ValueError("复核改变了输入或结果无效")
        attached = row["category"] != "H" and row["verification"] != "无关"
        has_evidence = row["verification"] == "有"
        judgment = attached and row["category"] != "A" and has_evidence
        if not row["passed"]:
            disposition = "rescue" if judgment else "low_quality"
        elif not attached:
            disposition = "off_topic"
        elif judgment:
            disposition = "judgment"
        elif row["category"] == "A" and not has_evidence:
            disposition = "style"
        else:
            disposition = "uncertain"
        output.append(dict(row, disposition=disposition, training_approved=False))
    return output


def metrics(rows):
    kept = [r for r in rows if r["disposition"] in {"style", "judgment"}]
    passed = [r for r in rows if r["passed"]]
    return {
        "submitted": len(rows),
        "scored": dict(Counter(r["score"] for r in rows)),
        "passed": len(passed),
        "categories": dict(Counter(r["label"] for r in rows)),
        "passed_categories": dict(Counter(r["label"] for r in passed)),
        "verification": dict(Counter(r["verification"] for r in rows)),
        "disposition": dict(Counter(r["disposition"] for r in rows)),
        "judgment": dict(Counter(r["label"] for r in kept if r["disposition"] == "judgment")),
        "retained": len(kept),
        "privacy": dict(Counter(r["tier"] for r in kept)),
        "chats": len({r["chat"] for r in kept}),
        "events": len({r["event"] for r in kept}),
        "short": sum(len("".join(r["target"])) <= 2 for r in kept),
    }
