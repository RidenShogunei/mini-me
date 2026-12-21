"""Local synthetic memory sandbox. Never persist prompts or model output."""

import argparse
from pathlib import Path

from .runtime import load_v8, offline
from .fixtures import scenarios
from .search import Encoder, Search
from .store import Evidence, Store


def answer(engine, model, tok, question, *, scope, subject, day, key=None):
    from mini_me.demo.__main__ import prompt_ids
    from mini_me.demo.repetition import chat_reply

    revision = engine.store.version()
    packet = engine.lookup(key or question, scope=scope, subject=subject, day=day,
                           dense=engine.encoder is not None)
    packet = packet.for_attribute(key).limited(tok, changes=True)
    if not packet.cards:
        return packet.guard(""), []
    messages = [dict(role="system", content=packet.context(changes=True)),
                dict(role="user", content=question)]
    ids = prompt_ids(tok, messages, v8=True, thinking=True, protection=True)
    if len(ids) + 768 > 4096:
        raise ValueError("context overflow")
    reply = chat_reply(model, tok, ids, 768, lambda **kw: None, sample=True,
                       thinking=True, protection=True)
    if revision != engine.store.version():
        return Evidence().guard(""), []
    return packet.guard(reply["text"]), list(dict.fromkeys(c.source for c in packet.cards))


def main():
    parser = argparse.ArgumentParser(description="合成记忆沙盒，只查询，不学习")
    parser.add_argument("root", type=Path)
    parser.add_argument("question")
    parser.add_argument("--subject", choices=["本人", "阿禾"], required=True)
    parser.add_argument("--day", type=int, default=30)
    parser.add_argument("--key", help="只允许指定的单个属性")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    blocked = offline()
    store = Store(":memory:")
    store.put(scenarios()[0])
    engine = Search(store, Encoder(args.root / "memory-v1/bge") if args.dense else None)
    try:
        tok, model, _ = load_v8(args.root)
        reply, refs = answer(engine, model, tok, args.question, scope="sandbox",
                             subject=args.subject, day=args.day, key=args.key)
        print(reply)
        print("合成来源", refs, "阻止外连次数", len(blocked))
    finally:
        engine.close()
        store.close()


if __name__ == "__main__":
    main()
