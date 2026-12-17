"""Local SFT data commands. No training imports."""

import argparse
import json
from pathlib import Path

from .samples import build
from .sources import inventory, load


def main():
    parser = argparse.ArgumentParser(description="Mini-Me SFT 数据准备")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "build"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--wechat", type=Path, help="WeClone 运行目录")
        cmd.add_argument("--chatgpt", type=Path, help="通用清洗快照，只读 ChatGPT 记录")
        if name == "build":
            cmd.add_argument("--review", required=True, type=Path)
            cmd.add_argument("--out", required=True, type=Path)
            cmd.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pool = load(args.wechat, args.chatgpt)
    if args.command == "audit":
        report = inventory(pool)
    else:
        review = json.loads(args.review.read_text("utf-8-sig"))
        report = build(pool, review, args.out, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # An exception can include raw content, local paths or token IDs.
        raise SystemExit("SFT 数据准备失败，已停止输出。错误类型 " + type(exc).__name__) from None
