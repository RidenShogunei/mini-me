"""Local command line. Print aggregate values only, including on errors."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mini_me.clean",
                                     description="清洗本地对话，生成待审快照。")
    parser.add_argument("--wechat", type=Path, action="append", default=[], help="微信 TXT、ZIP 或候选 JSONL")
    parser.add_argument("--chatgpt", type=Path, action="append", default=[], help="会话 JSON 或旧版摘要 JSONL")
    parser.add_argument("--out", type=Path, required=True, help="仓库外的新目录")
    parser.add_argument("--merge-minutes", type=int, default=2, help="微信同侧相邻气泡间隔上限，默认 2")
    parser.add_argument("--reply-minutes", type=int, default=5, help="微信回复间隔上限，默认 5")
    parser.add_argument("--history", type=int, default=6, help="ChatGPT 最多保留的前文消息数，默认 6")
    parser.add_argument("--wechat-privacy", choices=("tiered", "strict"), default="tiered",
                        help="微信默认使用三级处理，strict 复用旧版统一隔离规则")
    args = parser.parse_args(argv)
    inputs = [("wechat", p) for p in args.wechat] + [("chatgpt", p) for p in args.chatgpt]
    if not inputs:
        parser.error("需要 --wechat 或 --chatgpt")
    if min(args.merge_minutes, args.reply_minutes) < 0 or args.history < 1:
        parser.error("时间窗口不能为负数，历史消息数必须为正数")
    try:
        report = run(inputs, args.out, merge_minutes=args.merge_minutes,
                     reply_minutes=args.reply_minutes, history=args.history,
                     wechat_privacy=args.wechat_privacy)
    except FileExistsError:
        parser.error("已有快照与本次不一致，请换一个仓库外的新目录")
    except (OSError, ValueError, BadZipFile, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        print(f"清洗失败（{type(exc).__name__}），请检查输入格式、访问权限及仓库外的输出目录。",
              file=sys.stderr)
        return 1
    keys = ("total", "counts", "sources", "origins", "reasons", "privacy_hits", "wechat_privacy")
    print(json.dumps({k: report[k] for k in keys}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
