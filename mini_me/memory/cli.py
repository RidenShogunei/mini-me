"""Trusted local owner CLI. Personal directories must sit outside this repo."""

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("bad")


def _parser():
    parser = _Parser(prog="mini_me.memory.cli")
    parser.add_argument("--memory-dir", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--agent-model", help="本机 Ollama 自主提取及检索")
    sub = parser.add_subparsers(dest="action", required=True)
    query = sub.add_parser("query")
    query.add_argument("question")
    query.add_argument("--day", type=int)
    sub.add_parser("list")
    timeline = sub.add_parser("timeline")
    timeline.add_argument("--key", required=True)
    sub.add_parser("conflicts")
    sub.add_parser("pending")
    propose = sub.add_parser("propose")
    propose.add_argument("--from-file", type=Path, required=True)
    propose.add_argument("--extract-model")
    propose.add_argument("--confirm", action="store_true", required=True)
    review = sub.add_parser("review")
    review.add_argument("--confirm", action="store_true", required=True)
    review.add_argument("id")
    mode = review.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approve", action="store_true")
    mode.add_argument("--reject", action="store_true")
    review.add_argument("--replaces")
    revoke = sub.add_parser("revoke")
    revoke.add_argument("source")
    revoke.add_argument("--confirm", action="store_true", required=True)
    return parser


def _outside(folder):
    folder = folder.resolve()
    if folder == _ROOT or _ROOT in folder.parents or (folder / "personal.sqlite").is_symlink():
        raise ValueError("bad")
    return folder


def _statement(path, multiline=False):
    if not path.is_file() or path.stat().st_size > 8000:
        raise ValueError("bad")
    text = path.read_text(encoding="utf-8").strip()
    if not text or (not multiline and len(text.splitlines()) != 1):
        raise ValueError("bad")
    return text


def _payload(args, text):
    body = {"action": args.action}
    if args.action == "query":
        body["question"] = args.question
        if args.day is not None:
            body["day"] = args.day
    elif args.action == "timeline":
        body["key"] = args.key
    elif args.action == "propose":
        body["text"] = text
    elif args.action == "review":
        body["id"] = args.id
        body["approve"] = bool(args.approve)
        if args.replaces is not None:
            body["replaces"] = args.replaces
    elif args.action == "revoke":
        body["source"] = args.source
    return body


def main(argv=None, workspace=None):
    tool = None
    try:
        args = _parser().parse_args(argv)
        folder = _outside(args.memory_dir)
        text = _statement(args.from_file, bool(args.agent_model)) if args.action == "propose" else None
        model = args.extract_model if args.action == "propose" else None
        if args.action == "propose" and bool(model) == bool(args.agent_model):
            raise ValueError("choose one extraction model")
        if workspace is None:
            from .workspace import Workspace
            workspace = Workspace
        options = dict(agent_model=args.agent_model) if args.agent_model else {}
        tool = workspace(folder, graph=bool(args.graph), extract_model=model, **options)
        result = tool.request(_payload(args, text))
        json.dump(result, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 0
    except Exception:
        sys.stdout.write('{"error":"failed"}\n')
        return 1
    finally:
        if tool is not None:
            try:
                tool.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
