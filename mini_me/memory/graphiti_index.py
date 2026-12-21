"""Optional Graphiti triplet index. Final visibility stays with the manager."""

import hashlib
import json
import uuid
from datetime import datetime, timezone

_NS = uuid.UUID("6f1d6c3e-9a4b-5c70-8d21-0e5b7a9c1d34")


def _gid(namespace, scope, subject):
    raw = json.dumps([namespace, scope, subject]).encode()
    return hashlib.sha256(raw).hexdigest()


def _uid(group, role, name):
    return str(uuid.uuid5(_NS, f"{group}\0{role}\0{name}"))


class GraphitiIndex:
    def __init__(self, client, namespace):
        if not namespace.strip():
            raise ValueError("use a distinct namespace per owner and snapshot")
        self.client = client
        self.namespace = namespace

    def group_id(self, scope, subject):
        return _gid(self.namespace, scope, subject)

    async def index(self, card):
        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode

        group = self.group_id(card.scope, card.subject)
        source = EntityNode(
            uuid=_uid(group, "subject", card.subject),
            name=card.subject,
            group_id=group,
            labels=["Subject"],
        )
        target = EntityNode(
            uuid=_uid(group, "value", card.value),
            name=card.value,
            group_id=group,
            labels=["Value"],
        )
        edge = EntityEdge(
            created_at=datetime.now(timezone.utc),
            uuid=_uid(group, "fact", card.id),
            source_node_uuid=source.uuid,
            target_node_uuid=target.uuid,
            name=card.key,
            fact=card.text(),
            group_id=group,
            attributes={
                "card_id": card.id,
                "event_id": getattr(card, "event_id", "") or "",
                "entity_id": getattr(card, "entity_id", "") or "",
                "occurred_at": getattr(card, "occurred_at", None),
            },
        )
        result = await self.client.add_triplet(source, edge, target)
        if not any(e.group_id == group and e.attributes.get("card_id") == card.id
                   for e in result.edges):
            raise ValueError("graph resolution lost the card reference")

    async def candidates(self, question, *, scope, subject):
        group = self.group_id(scope, subject)
        hits = await self.client.search(question, group_ids=[group])
        seen, out = set(), []
        for hit in hits or []:
            gid = hit.get("group_id") if isinstance(hit, dict) else getattr(hit, "group_id", None)
            attrs = hit.get("attributes") if isinstance(hit, dict) else getattr(hit, "attributes", None)
            cid = attrs.get("card_id") if isinstance(attrs, dict) else None
            if gid != group or not isinstance(cid, str) or not cid or cid in seen:
                continue
            seen.add(cid)
            out.append(cid)
        return out
