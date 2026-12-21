"""Resolve relative time from occurrence days, never ingestion order or UUIDs."""
import re

from .store import Evidence


def events(question, key, cards):
    """Return None for ordinary queries. A missing attribute cannot select an older trip."""
    topic, sep, attr = key.partition("/")
    if not sep:
        return None
    group = [c for c in cards if c.key.startswith(topic + "/")]
    if not any(c.event_id for c in group):
        return None
    if "湖边" in question:
        lakes = {c.event_id for c in group if c.key == topic + "/地点" and c.value.endswith("湖")}
        group = [c for c in group if c.event_id in lakes]
        if not group:
            return Evidence()
    if any(not c.event_id for c in group):
        return Evidence(conflict=True)
    dates = {}
    for c in group:
        dates.setdefault(c.event_id, set())
        if c.occurred_at is not None:
            dates[c.event_id].add(c.occurred_at)
    if any(len(days) != 1 for days in dates.values()):
        return Evidence(conflict=True)
    ordered = sorted((next(iter(days)), eid) for eid, days in dates.items())
    if len({day for day, _ in ordered}) != len(ordered):
        return Evidence(conflict=True)
    if re.search(r"第一次|最早", question):
        selected = ordered[:1]
    elif re.search(r"上次|最近|最后一次", question):
        selected = ordered[-1:]
    elif question.startswith("对比"):
        if len(ordered) < 2:
            return Evidence()
        selected = ordered[-2:]
    elif len(ordered) == 1:
        selected = ordered
    else:
        return Evidence(conflict=True)
    result = []
    for _, event in selected:
        found = [c for c in group if c.key == key and c.event_id == event]
        if len(found) != 1:
            return Evidence(conflict=bool(found))
        result.extend(found)
    return Evidence(tuple(result))
