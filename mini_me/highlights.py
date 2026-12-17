"""Evidence cues for automatic local previews, separate from privacy and training."""

import re
from collections import Counter

# The patterns require related statements. A topic word or a score alone is insufficient.
CUES = {
    "验证范围": r"(?:只[是能]?|仅[仅能]?|目前|暂时).{0,15}(?:确认|确定|确保|完成|接入|实现|测试|通过).{2,65}(?:还没|尚未|没有|未验证|不确定)",
    "目标冲突": r"(?:如果|越|提高|加快|本来|原来|虽然).{3,50}(?:反而|却|但是).{2,50}(?:所以|决定|我选|改成|就没|放弃)",
    "估计依据": r"(?:大概|可能|估计|左右|差不多).{2,50}(?:不公布|没公布|我了解|考虑到|得考虑|按以前|我记得|印象里|不确定)",
    "条件选择": r"(?:如果|只要|要是|除非|假如|没有.{1,8}限制).{3,50}(?:那我|我会|就[要选能]|只能|否则|不然|改成|我就|就去|就不|我宁愿).{1,35}",
    "方案比较": r"(?:不如|宁愿|相比|比起|虽然|权衡|更看重|优先).{2,48}(?:要改|才能|考虑|因为|所以|但是|我选|我觉得|我会|也要|也不|成本|预算|更适合).{1,30}",
    "判断依据": r"(?:因为|主要是|原因|考虑到|由于|基于|可能是).{4,64}(?:所以|因此|才会|导致|以至于|那就|说明|我选择|我决定).{2,45}",
    "纠正观点": r"(?:不是|并非|不代表|不等于|问题不在|不对|恰恰相反).{2,65}(?:而是|问题在于|实际上|反而|应该|本质|真正).{2,40}",
    "执行约束": r"(?:需要|必须|如果|要把|想把|等到|取决于).{3,60}(?:才行|才能|才可以|不然|不行|没法|否则|行不通).{0,15}",
    "备选方案": r"(?:先|预计|之前|能不能|来得及|来的及|时间|可能).{3,48}(?:不行的话|实在不行|来不及就|否则就|不然就|如果不行).{2,35}",
    "行动顺序": r"(?:基于|因为|目的|首先|得先|需要先|主要).{2,60}(?:先.{2,28}(?:再|然后)|然后再).{2,35}",
}


def evidence(target):
    """Return suggestions backed by the author's own bubbles, including short follow-ups."""
    text = "，".join(target).replace("\n", "，")
    return [label for label, pattern in CUES.items() if re.search(pattern, text)]


def sample_view(items, limit=6):
    """Sample distinct signals and conversations before repeating either."""
    remaining = sorted(items, key=lambda i: (-i["score"], i["id"]))
    shown, chats, cues = [], Counter(), Counter()
    while remaining and len(shown) < limit:
        item = min(remaining, key=lambda r: (cues[r["signals"][0]], chats[r["chat"]]))
        remaining.remove(item)
        shown.append(item)
        chats[item["chat"]] += 1
        cues[item["signals"][0]] += 1
    return shown
