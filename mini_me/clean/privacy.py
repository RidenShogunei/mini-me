"""Local WeChat triage. Only B replaces text. A never returns message bodies."""

import re
import unicodedata
from collections import Counter
from dataclasses import replace

from . import Candidate

CREDENTIAL = re.compile(
    r"-----BEGIN|sk-[a-z0-9_-]{8,}|(?:gh[pousr]_|github_pat_|AKIA)[a-z0-9_]{12,}|"
    r"bearer\s+[a-z0-9._~+/-]{6,}|[?&](?:token|auth|access_token|signature|key)=[^&\s]+|"
    r"(?:密码|口令|秘钥|密钥|私钥|password|passwd|api[ _-]?key|access[ _-]?token|token)"
    r"\s*(?:(?:是|为|[:=])\s*\S|[a-z0-9_!@#$%.-]{4,})|"
    r"(?:验证码|动态码|校验码|取件码|提取码|PIN).{0,8}(?:[0-9零〇一二三四五六七八九幺]\s*){4,}|"
    r"(?:银行卡|卡号|身份证|护照号).{0,8}(?:[a-z0-9][ -]*){5,}|"
    r"(?:\d[\s-]*){13}|^[0-9]{6}$|[a-f0-9]{32,}",
    re.I,
)
PROMPT = re.compile(r"(验证码|校验码|动态码|密码|口令|秘钥|密钥|私钥|卡号|身份证|提取码|取件码|api[ _-]?key)", re.I)
ANSWER = re.compile(r"^(?:是|为)?\s*(?:[\d零〇一二三四五六七八九幺 -]{4,}|[a-z0-9_!@#$%.-]{4,})$", re.I)
REDACT = re.compile(
    r"(?P<网址>(?:https?://|www\.)[^\s，。！？<>]+)|"
    r"(?P<邮箱>[a-z0-9_.+-]+@[a-z0-9.-]+\.[a-z]{2,})|"
    r"(?P<账号>wxid[_-][a-z0-9_-]+|@[^\s，。！？]+|(?:微信号|QQ号?|账号)\s*[:=]?\s*[a-z0-9_-]{5,})|"
    r"(?P<路径>(?:[a-z]:[\\/]|/(?:home|users)/)[^\n，。！？]+)|"
    r"(?P<电话>(?:\+?86[ -]?)?1(?:[\s-]*\d){10}|0\d{2,3}[- ]\d{7,8})|"
    r"(?P<编号>(?<!\d)\d(?:[\s-]*\d){5,11}(?![\d元块万]))|"
    r"(?P<地点>[\u4e00-\u9fff]{2,10}(?:路|街|弄|巷)\d+号(?:\d+[栋楼室])*)|"
    r"(?P<称呼>[赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费薛雷贺倪汤罗郝常安于傅齐康伍余顾孟黄萧尹姚邵汪毛戴宋熊舒董杜阮蓝闵郭林钟徐邱高夏蔡田胡霍邢万卢莫房解丁邓石崔龚程陆翁丁段江易赖白侯邹谭龙叶闫肖刘梁]老师)",
    re.I,
)
TOPICS = {
    "财务": r"工资|收入|月薪|年薪|余额|借钱|还钱|欠钱|存款|银行卡|转账|红包|预算|价格|花费|\d+(?:块|元|万)",
    "职业教育": r"公司|工作|辞职|跳槽|面试|实习|学校|大学|学院|导师|考研|读博|就业",
    "健康": r"疾病|生病|医院|看病|吃药|治疗|诊断|抑郁|自杀|不想活|怀孕|心理|焦虑|失眠",
    "关系情绪": r"朋友|父母|感情|恋爱|分手|结婚|情绪|亲密|包容|讨厌|难过|害怕|担心|不愿意|不开心|生气",
    "位置": r"住址|地址|定位|小区|校区|宿舍|公寓|酒店|车站|街道",
    "账号安全": r"电话|微信号|身份证|密码|密钥|秘钥|私钥|口令|验证码|校验码|动态码|API[ _-]?key",
}


def _normalized(text):
    """Map normalized offsets back to original characters, including split numbers."""
    chars, offsets = [], []
    for i, c in enumerate(text):
        if c in "\u200b\u200c\u200d\u200e\u200f\ufeff":
            continue
        for token in unicodedata.normalize("NFKC", c):
            chars.append(token)
            offsets.append(i)
    return "".join(chars), offsets


class WeChatPrivacy:
    """Optional local entity finder yields (label, literal) pairs, never model rewrites."""

    def __init__(self, contacts=(), entities=None):
        names = sorted({n for n in contacts if len(n) > 1}, key=lambda s: (-len(s), s))
        self.names = re.compile("|".join(map(re.escape, names))) if names else None
        self.entities = entities

    def _spans(self, raw, peer):
        text, offsets = _normalized(raw)
        for match in REDACT.finditer(text):
            yield offsets[match.start()], offsets[match.end()-1]+1, match.lastgroup
        if self.names:
            for match in self.names.finditer(raw):
                yield match.start(), match.end(), "联系人"
        if len(peer) > 1:
            for match in re.finditer(re.escape(peer), raw):
                yield match.start(), match.end(), "联系人"
        if self.entities:
            for label, name in self.entities(raw):
                if label in {"人名", "地点", "机构"} and len(name) > 1:
                    for match in re.finditer(re.escape(name), raw):
                        yield match.start(), match.end(), label

    def apply(self, row: Candidate, peer=""):
        if row.source != "wechat":
            raise ValueError("仅处理微信候选")
        if row.issue or not row.context or not row.target:
            return row
        sides = (row.context, row.target)
        raw = ["\n".join(m.text for m in side) for side in sides]
        before, reply = (_normalized(p.replace("\n", ""))[0].strip() for p in raw)
        if (CREDENTIAL.search(before) or CREDENTIAL.search(reply)
                or any(CREDENTIAL.search(_normalized(m.text)[0].strip()) for side in sides for m in side)
                or (PROMPT.search(before) and ANSWER.fullmatch(reply))):
            def cleared(side):
                return tuple(replace(m, text="") for m in side)
            return replace(row, issue="sensitive_value", privacy_tier="A",
                           context=cleared(row.context), target=cleared(row.target))

        tags = [k for k, rule in TOPICS.items() if re.search(rule, before + "\n" + reply, re.I)]
        names, counters = {}, Counter()

        def masked(side, text):
            # Union overlaps so a partial match cannot expose the rest of an identifier.
            spans = []
            for left, right, label in sorted(self._spans(text, peer), key=lambda s: (s[0], -s[1])):
                if spans and left < spans[-1][1]:
                    spans[-1][1] = max(right, spans[-1][1])
                else:
                    spans.append([left, right, label])
            result, offset = [], 0
            for message in side:
                end = offset + len(message.text)
                cursor, chunks = offset, []
                for left, right, label in spans:
                    if right <= offset or left >= end:
                        continue
                    key = (label, text[left:right])
                    if key not in names:
                        counters[label] += 1
                        names[key] = f"[{label}{counters[label]}]"
                    chunks.extend((text[cursor:max(offset, left)], names[key]))
                    cursor = min(right, end)
                chunks.append(text[cursor:end])
                result.append(replace(message, text="".join(chunks)))
                offset = end + 1
            return tuple(result)

        context, target = (masked(side, text) for side, text in zip(sides, raw))
        return replace(row, context=context, target=target, privacy_tier="B" if names else "C",
                       privacy_tags=tuple(tags + list(counters)))
