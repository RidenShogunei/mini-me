"""Run the pinned WeClone text pipeline on local exports, without a training command."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from mini_me.clean.pipeline import REPO, _digest
from .prepare import configure, prepare
from .run import run

UPSTREAM = "ccd32377db5142d039406e79ef4c871569d8574b"


def progress(*values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


def verify_source(folder):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(folder), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain"):
        raise ValueError("WeClone 版本不符或有未提交改动")
    if not (folder / "weclone" / "data" / "qa_generator.py").is_file():
        raise ValueError("缺少 WeClone 源码")


def main():
    parser = argparse.ArgumentParser(description="对原始微信私聊运行 WeClone 和本地语义筛选")
    parser.add_argument("--source", type=Path, required=True, help="指定版本的 WeClone Git 工作目录")
    parser.add_argument("--out", type=Path, required=True, help="仓库外的本地运行目录")
    parser.add_argument("--wechat", type=Path, action="append", required=True, help="原始 ZIP 或 TXT，可重复")
    parser.add_argument("--model", type=Path, required=True, help="本地 Qwen2.5 Instruct 模型目录")
    parser.add_argument("--gpu-python", type=Path, required=True, help="带 CUDA 推理依赖的解释器")
    parser.add_argument("--stage", choices=["prepare", "score", "focus", "all"], default="all")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(REPO) or out.is_relative_to(source):
        parser.error("请将输出放在两个代码仓库以外")
    if any(p.suffix.lower() not in {".zip", ".txt"} for p in args.wechat):
        parser.error("只接受原始 ZIP 和 TXT")
    verify_source(source)
    sys.path.insert(0, str(source))
    os.environ.update(USE_TORCH="0", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    proc = configure(out, source, args.model.name)
    prepared = out / "prepared"
    if not prepared.exists():
        prepare(proc, args.wechat, prepared, progress)
    meta = json.loads((prepared / "report.json").read_text("utf8"))
    if (meta["inputs"] != [_digest(p) for p in args.wechat]
            or _digest(prepared / "pairs.jsonl") != meta["sha256"]):
        raise ValueError("输入快照不符")
    progress("prepared", meta["counts"])
    if args.stage in ("score", "all"):
        run(proc, out, args.gpu_python.resolve(strict=True), args.model.resolve(strict=True),
            progress, quality_only=args.stage == "score")
    if args.stage in ("focus", "all"):
        from .evidence import focus
        focus(out, args.gpu_python.resolve(strict=True), args.model.resolve(strict=True), progress)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not put raw utterances, local filenames or environment values in CLI logs.
        progress("failed", type(exc).__name__)
        raise SystemExit(1) from None
