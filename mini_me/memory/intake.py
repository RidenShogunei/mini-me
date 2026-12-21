"""Deliberately narrow intake for explicit, authorized self reports."""

import re

from .store import Card

# A controlled form, not an extractor for free conversation.
_FORM = re.compile(r"我的(?P<key>[\u4e00-\u9fff]{2,12})(?P<verb>确定为|已改为)"
                   r"(?P<value>[\w]{1,20})(?:，因为(?P<reason>[\w]{1,24}))?[。！]?")
_UNCERTAIN = re.compile("不|没|可能|也许|假如|如果|打算|考虑|听说|据说|暂定|应该|希望|想要|据传|似乎")


def admit(store, *, source, scope, day, speaker, text, authorized=False):
    """Caller must authenticate speaker and handle privacy before invoking."""
    if speaker != "本人" or authorized is not True:
        return "blocked"
    match = _FORM.fullmatch(text)
    if not match or _UNCERTAIN.search(text):
        return "pending"
    fields = match.groupdict()
    cards, conflicts = store.visible(scope, speaker, day)
    key = fields["key"]
    previous = next((c for c in cards if c.key == key), None)
    change = fields["verb"] == "已改为"
    if (key in conflicts or change != bool(previous)
            or (previous and (previous.kind != "decision" or previous.value == fields["value"]))):
        return "pending"
    store.put([Card(source, source, scope, key, fields["value"], kind="decision",
                    recorded=day, since=day, reason=fields["reason"] or "",
                    replaces=previous.id if previous else "")])
    return "active"
