"""Plan an owner query. A model can suggest an attribute, never an identity."""
import http.client
import json
import re

from .search import personal_question


def local_rewriter(model):
    def rewrite(question):
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=4)
        try:
            prompt = ('仅返回 JSON {"subject":"本人","topic_hint":"","attr_hint":"",'
                      '"needs_memory":true}。将口语改写为主题和属性。非本人问题设为 false。')
            body = dict(model=model, temperature=0, max_tokens=128,
                        messages=[dict(role="system", content=prompt),
                                  dict(role="user", content=question)])
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                return None
            data = json.loads(response.read(65536))
            return json.loads(data["choices"][0]["message"]["content"])
        finally:
            conn.close()
    return rewrite


def _hint(rewrite, question, topic, keys):
    if rewrite is None:
        return None
    try:
        plan = rewrite(question)
        if (isinstance(plan, dict) and plan.get("subject") == "本人"
                and plan.get("needs_memory") is True and plan.get("topic_hint") == topic
                and isinstance(plan.get("attr_hint"), str) and plan["attr_hint"] in keys):
            return plan["attr_hint"]
    except Exception:
        pass
    return None


def plan(question, cards, rewrite=None):
    q = question.strip().rstrip("？?。！! ")
    if not q or re.search(r"哥哥|姐姐|弟弟|妹妹|老婆|老公|儿子|女儿|爷爷|奶奶|亲戚|孩子|老师|"
                          r"同事|朋友|同学|领导|家人|队友|我们|你们|谁的|他们|她", q):
        return None
    if q.startswith("对比") and any(c.key == q[2:] and c.event_id for c in cards):
        return q[2:]
    if any(c.key == q for c in cards):
        return q
    if (re.match(r"^(?:我|你|本人)?在", q) and re.search(r"与|和|、", q)
            and personal_question(q, cards)):
        return q
    raw = re.sub(r"^(?:请问|还记得)?(?:我|你|本人)?的?(?:现在|上次|这次|第一次|最近|最后一次|最早)?", "", q)
    if re.fullmatch(r"(?:住的?|在)?(?:哪[个座儿]?|什么)?城市(?:是|叫)?(?:什么|哪|啥)?[啊呢吗]?|住哪儿?[啊呢吗]?", raw):
        return "城市" if any(c.key == "城市" for c in cards) else None

    scoped = [c for c in cards if "/" in c.key]
    topics = {c.key.split("/")[0] for c in scoped}
    # Only consume literal topic and place names from the authorized snapshot.
    # Unknown suffixes cannot silently abbreviate a longer place.
    tail = re.sub(r"^(?:去|在)", "", raw)
    place = next((c.value for c in sorted(scoped, key=lambda c: -len(c.value))
                  if c.key.endswith("/地点") and len(c.value) >= 2 and tail.startswith(c.value)), "")
    if place:
        tail = tail[len(place):]
    elif tail.startswith("湖边"):
        if not any(c.key.endswith("/地点") and c.value.endswith("湖")
                   and tail[2:].startswith(c.key.partition("/")[0]) for c in scoped):
            return None
        tail = tail[2:]
    topic = next((t for t in sorted(topics, key=len, reverse=True) if tail.startswith(t)), "")
    tail = tail[len(topic):].lstrip("的")
    if place or topic:
        matches = {c.key.partition("/")[0] for c in scoped
                   if c.key.endswith("/地点") and c.value == place}
        if place and (len(matches) != 1 or topic and topic not in matches):
            return None
        topic = topic or next(iter(matches))
        attrs = {c.key.partition("/")[2] for c in scoped if c.key.partition("/")[0] == topic}
        if re.fullmatch(r"(?:需要|应该|要|该)?(?:带|穿|拿|准备|用)?(?:什么|啥|哪些)?装备(?:是啥|是什么)?|"
                        r"(?:要|该|需要)?(?:带|穿|拿|用|准备)(?:啥|什么|哪些)", tail):
            attr = "装备"
        elif re.fullmatch(r"地点(?:是哪)?|去?哪(?:儿|里)?|在哪(?:里)?|在什么(?:湖|地方)", tail):
            attr = "地点"
        elif tail in attrs:
            attr = tail
        elif re.fullmatch(r"(?:要|该|需要)?(?:备|携带|带上|准备好|用到|选|定|订)(?:点|些)?(?:啥|什么|哪种|哪些)", tail):
            attr = _hint(rewrite, q, topic, attrs)
        else:
            return None
        if place and attr and attr != "地点":
            return f"在{place}的{attr}"
        if attr not in attrs:
            return None
        return f"{topic}/{attr}"
    if re.fullmatch(r"去哪儿?.+", raw) and raw.split("哪")[-1].removeprefix("儿") in topics:
        key = raw.split("哪")[-1].removeprefix("儿") + "/地点"
        return key if any(c.key == key for c in cards) else None
    if any(t in raw for t in topics) or "在" in raw or any(
            c.key.partition("/")[2] in raw for c in scoped):
        return None
    if personal_question(q, cards):
        if any(raw.startswith(c.key) for c in cards):
            return q
        if re.fullmatch(r"(?:以前|现在|平常)?(?:喜欢|爱|做|住|吃|喝|买|用|擅长)(?:什么|哪儿|啥|哪种)(?:呢|啊)?", raw):
            return _hint(rewrite, q, "", {c.key for c in cards if "/" not in c.key})
    return None
