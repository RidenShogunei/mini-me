"""Short synthetic check of using an early constraint. Never reads the personal corpus."""

import time
from pathlib import Path

from .results import store

# Each option is correct once for the same final question.
PROBLEMS = (
    ("挑工具", "断网也能正常用", "支持多人实时在线协作",
     "本地单机工具，不用联网", "只能联网使用的实时多人编辑器"),
    ("选车票", "必须在上午抵达", "出发不能早于午后两点",
     "八点出发，十点到", "十五点出发，十七点到"),
    ("采购材料", "希望用后能快速降解", "需要长期耐雨淋",
     "易分解的纸板，怕水", "防水的耐用塑料，很难降解"),
    ("挑住处", "必须步行到图书馆", "必须能在室内养宠物",
     "就在图书馆隔壁，不许养动物", "允许养猫，离图书馆二十公里"),
    ("开会", "有人听不见声音，需要文字交流", "司机开车没法看屏幕，只能听",
     "全程文字讨论", "只有语音的电话会议"),
    ("分发资料", "必须允许读者修改内容", "需要锁定版式且禁止编辑",
     "可以任意改动的源文件", "只读的固定版式文件"),
    ("安排运动", "只能在室内活动", "要在露天阳光下锻炼",
     "室内跑步机", "户外公园慢跑"),
    ("安排午餐", "同行的人只吃素食", "同行的人特别想吃烤肉",
     "纯素自助餐", "只供应烤牛肉的餐厅"),
)

NOTES = (
    "展馆更新了入口指示牌，志愿者把宣传册整理好放在前台。",
    "山谷里雾气慢慢散开，几只灰鸟落在桥边的树枝上。",
    "档案员在索引里补充了手稿的装订年月和原收藏者的信息。",
    "采集站记录气温和风向，工作人员在周末复核测量仪器的读数。",
    "这张老照片里有一座石塔，旁边的花坛已经改建成了喷泉。",
    "美术组给展板换了深蓝色的底纹，标题继续使用白色粗体字。",
)


def probe_ids(tok, task, condition, options, length):
    marker = "INSERT_NEUTRAL_NOTES"
    messages = [
        dict(role="user", content="关于" + task + "，我的硬性条件是" + condition + "。稍后按这个条件做决定。"),
        dict(role="assistant", content="好的。"),
        dict(role="user", content="中间是无关的摘记，不改变前面的条件。\n" + marker +
             "\n回到最早要做的决定，按当时说的硬性条件选择。A 是" + options[0] +
             "，B 是" + options[1] + "。只回答 A 或 B。")
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    prefix, suffix = prompt.split(marker)
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    left, right = encode(prefix), encode(suffix)
    remaining = length - len(left) - len(right)
    if remaining < 0:
        raise ValueError("长度不足以保留题干")
    filler = encode("".join(f"第{i + 1}条 {NOTES[i % len(NOTES)]}\n" for i in range(length // 12 + 1)))
    ids = left + filler[:remaining] + right
    if len(ids) != length:
        raise ValueError("长度不符")
    return ids


def last_logits(model, ids, block=512):
    """Keep every prefix token in KV cache, limiting attention workspace per call."""
    import torch
    cache = None
    inputs = torch.tensor([ids], device=model.device)
    for chunk in inputs.split(block, dim=1):
        output = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
    if cache is None or cache.get_seq_length() != len(ids):
        raise ValueError("长文本检查没有保留完整前文")
    return output.logits[0, -1].float()


def probe(model, tok, length):
    import torch
    choices = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if not all(len(x) == 1 for x in choices):
        raise ValueError("选项必须对应单个 token")
    tokens = [x[0] for x in choices]
    responses = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = time.monotonic()
    for j, (task, a, b, left, right) in enumerate(PROBLEMS):
        options = [left, right] if j % 2 == 0 else [right, left]
        pair = []
        for i, condition in enumerate([a, b]):
            ids = probe_ids(tok, task, condition, options, length)
            scores = last_logits(model, ids)
            delta = (scores[tokens[0]] - scores[tokens[1]]).item()
            pair.append(dict(correct=int(delta < 0) == (i ^ (j % 2)), margin=delta))
        responses.append(pair)
    return dict(length=length, items=responses, total=2 * len(PROBLEMS),
                correct=sum(r["correct"] for pair in responses for r in pair),
                both_correct=sum(all(r["correct"] for r in pair) for pair in responses),
                peak_mib=torch.cuda.max_memory_allocated() // 1048576,
                seconds=round(time.monotonic() - before, 2))


def run(model, tok, out, dtype):
    import torch
    from contextlib import nullcontext
    path = Path(out) / "context.json"
    results = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for length in (512, 2048, 4096, 8192):
            for side in ("base", "tuned"):
                with model.disable_adapter() if side == "base" else nullcontext():
                    try:
                        values = probe(model, tok, length)
                    except torch.cuda.OutOfMemoryError:
                        results[f"{side}-{length}"] = {"oom": True}
                        store(path, results)
                        return
                results[f"{side}-{length}"] = values
                store(path, results)
                print("context", side, length, values["correct"], values["both_correct"],
                      values["peak_mib"], flush=True)
