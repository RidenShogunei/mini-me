"""Local SFT data commands. No training imports."""

import argparse
import json
from pathlib import Path

from .samples import build
from .sources import inventory, load


def main():
    parser = argparse.ArgumentParser(description="Mini-Me SFT 数据准备")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "build", "measure", "preflight"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--journal", type=Path, help="口述候选的本机审核文件，需启动 Hindsight")
        cmd.add_argument("--wechat", type=Path, help="WeClone 运行目录")
        cmd.add_argument("--chatgpt", type=Path, help="通用清洗快照，只读 ChatGPT 记录")
        cmd.add_argument("--history", type=Path, action="append", default=[],
                         help="一份 ChatGPT 或 Codex 历史语义评分目录，可重复指定")
        if name in {"build", "preflight"}:
            cmd.add_argument("--review", required=True, type=Path)
        if name == "build":
            cmd.add_argument("--out", required=True, type=Path)
            cmd.add_argument("--seed", type=int, help="默认使用审核清单的种子，缺省为 42")
        if name in {"measure", "preflight"}:
            cmd.add_argument("--tokenizer", required=True, type=Path)
            cmd.add_argument("--limit", type=int, default=2048)
        if name == "preflight":
            cmd.add_argument("--samples", type=Path, required=True)
    args = parser.parse_args()
    pool = load(args.wechat, args.chatgpt, args.history, args.journal)
    if args.command == "audit":
        report = inventory(pool)
    elif args.command == "build":
        review = json.loads(args.review.read_text("utf-8-sig"))
        report = build(pool, review, args.out, args.seed)
    else:
        from .preflight import check, measure, tokenizer, tokenizer_id
        tok = tokenizer(args.tokenizer)
        if args.command == "measure":
            report = measure(pool, tok, args.limit)
        else:
            review = json.loads(args.review.read_text("utf-8-sig"))
            report, _ = check(pool, review, args.samples, tok, args.limit)
        report.update(tokenizer=tokenizer_id(args.tokenizer))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # An exception can include raw content, local paths or token IDs.
        raise SystemExit("SFT 数据准备失败，已停止输出。错误类型 " + type(exc).__name__) from None
