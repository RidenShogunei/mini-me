"""Offline paired V8 evaluation. Never load a training set or save reasoning."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .fixtures import scenarios
from .runtime import load_v8, offline, write
from .store import Card, Evidence, Store


def generate(model, tok, prompts, seed):
    import torch
    from mini_me.demo.qwen35 import brief_options, brief_result

    width = max(map(len, prompts))
    if width + 768 > 4096:
        raise ValueError("context overflow")
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts],
                       device=model.device)
    opts = brief_options(tok, width, bounded=True)
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(input_ids=ids, attention_mask=ids.ne(tok.pad_token_id).long(),
                                **opts)
    stops = opts["generation_config"].eos_token_id
    for i, row in enumerate(output[:, width:].tolist()):
        end = next((j for j, token in enumerate(row) if token in stops), len(row))
        status, text = brief_result(tok.decode(row[:end], skip_special_tokens=False),
                                    ended=end < len(row))
        flags = opts["logits_processor"][-1].intervened
        yield dict(text=text, status=status, tokens=end,
                   bounded=flags is not None and bool(flags[i]))


def verify_hits(hits, cases, cards):
    """Reject drift and out-of-snapshot payloads before using saved results."""
    from .benchmark import ALIASES
    from .search import resolve

    store = Store(":memory:")
    try:
        store.put(cards)
        for hit, case in zip(hits, cases, strict=True):
            subject = resolve(case.question, ALIASES)
            visible, _ = store.visible("sandbox", subject, case.day)
            if (hit["question"] != case.question or len(hit["cards"]) > 3
                    or any(Card(**c) not in visible for c in hit["cards"])):
                raise ValueError("fixture or permission mismatch")
    finally:
        store.close()


def run(root, out, arms, batch, changes=False):
    attempts = offline()
    import torch
    from mini_me.demo.__main__ import prompt_ids

    if out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("output belongs outside the repository")
    out.mkdir(exist_ok=True, parents=True)
    cards, cases = scenarios()
    gold = {c.id: c for c in cards}
    started = time.perf_counter()
    tok, model, sha = load_v8(root)
    for arm in arms:
        inputs, packets = [], []
        hits = json.loads((out / f"{arm}-hits.json").read_text("utf8")) if arm in "CD" else []
        if arm in "CD":
            verify_hits(hits, cases, cards)
        for i, case in enumerate(cases):
            messages = [dict(role="user", content=case.question)]
            evidence = Evidence()
            if arm == "B":
                evidence = Evidence(tuple(gold[k] for k in case.need), case.conflict)
            if arm in "CD":
                hit = hits[i]
                evidence = Evidence(tuple(Card(**c) for c in hit["cards"]), hit["conflict"])
            packet = evidence.limited(tok, changes=changes)
            packets.append(packet)
            if arm != "A":
                messages.insert(0, dict(role="system", content=packet.context(changes=changes)))
            inputs.append(prompt_ids(tok, messages, v8=True, thinking=True, protection=False))
        label = arm + ("-changes" if changes else "")
        with (out / f"{label}.jsonl").open("x", encoding="utf8") as fp:
            for offset in range(0, len(inputs), batch):
                if changes and cases[offset].group != "改判":
                    continue
                seed = 42 + offset
                answers = generate(model, tok, inputs[offset:offset+batch], seed)
                for j, answer in enumerate(answers, offset):
                    row = dict(index=j, arm=arm, seed=seed, packet=asdict(packets[j]),
                               **asdict(cases[j]), **answer)
                    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
                print(arm, offset + batch, round(time.perf_counter() - started, 1), flush=True)
        write(out / f"{label}-gpu.json", dict(adapter=sha, batch=batch, attempts=attempts,
              peak_allocated=torch.cuda.max_memory_allocated(),
              peak_reserved=torch.cuda.max_memory_reserved(),
              elapsed=time.perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--changes", action="store_true", help="probe change metadata on 12 decisions")
    args = parser.parse_args()
    if args.changes and (args.batch != 6 or args.arms != ["B"]):
        parser.error("use --arms B --batch 6 with --changes")
    run(args.root, args.out, args.arms, args.batch, args.changes)
