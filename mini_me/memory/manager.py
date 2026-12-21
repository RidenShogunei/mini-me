"""Reviewed self reports. Callers authenticate the owner and provide authorized scope."""
import asyncio
import logging
from dataclasses import dataclass, replace
from uuid import uuid4

from .store import Card, Evidence


@dataclass(frozen=True)
class Claim:
    key: str
    value: str
    quote: str


class MemoryManager:
    def __init__(self, search, *, graph=None, timeout=3):
        self.search = search
        self.store = search.store
        self.graph = graph
        self.timeout = timeout
        self.graph_failed = False

    def pending(self, scope):
        return self.store.pending(scope)

    def quote(self, card_id, scope):
        return self.store.quote(card_id, scope)

    def propose(self, text, *, source, scope, speaker, day, extract, authorized=False,
                event_id="", entity_id="", occurred_at=None, privacy="private"):
        """Only trusted caller metadata controls provenance. Only approved claims can enter retrieval."""
        if speaker != "本人" or authorized is not True or self.store.withdrawn(source):
            raise PermissionError("unauthorized report")
        if not source.strip() or not scope.strip() or not text.strip() or type(day) is not int:
            raise ValueError("invalid report")
        batch = {}
        for claim in extract(text):
            if (not isinstance(claim, Claim) or not claim.key.strip() or not claim.value.strip()
                    or claim.value not in claim.quote or claim.quote not in text):
                raise ValueError("unanchored claim")
            card = Card(uuid4().hex, source, scope, claim.key, claim.value,
                        recorded=day, since=day, status="tentative", event_id=event_id,
                        entity_id=entity_id, occurred_at=occurred_at, privacy=privacy,
                        kind="event" if event_id else "fact")
            batch[card.id] = (card, claim.quote)
        if self.store.withdrawn(source):
            raise PermissionError("withdrawn during extraction")
        self.store.stage(batch.values())
        return tuple(batch.values())

    def review(self, card_id, *, approve, replaces=""):
        """A reviewer chooses an explicit predecessor for a changed attribute."""
        card = self.store.proposal(card_id)
        if approve is False:
            self.store.reject(card_id)
            return None
        if approve is not True:
            raise ValueError("explicit approval required")
        if self.store.withdrawn(card.source):
            raise PermissionError("withdrawn source")
        revision = self.store.version()
        visible, conflicts = self.store.visible_slots(card.scope, card.subject, card.since)
        prior = next((c for c in visible if c.slot == card.slot), None)
        if card.slot in conflicts or replaces != (prior.id if prior else ""):
            raise ValueError("check current attribute before approval")
        active = replace(card, status="active", replaces=replaces)
        self.store.put([active], expected_version=revision, approve_pending=True)
        return active

    def revoke(self, source):
        count = self.store.revoke(source)
        self.search.close()
        return count

    async def project(self, *, scope, subject, day):
        """Populate a fresh graph namespace from one authorized SQLite view."""
        if not self.graph or not scope or not subject:
            raise ValueError("missing graph or partition")
        version = self.store.version()
        cards, _ = self.store.visible(scope, subject, day)
        for card in cards:
            if self.store.version() != version:
                raise RuntimeError("projection changed, discard namespace")
            await self.graph.index(card)
        if self.store.version() != version:
            raise RuntimeError("projection changed, discard namespace")
        return len(cards)

    async def lookup(self, question, *, scope, subject, day):
        if not scope or not subject or not question.strip() or type(day) is not int:
            return Evidence()
        ids = ()
        self.graph_failed = False
        revision = self.store.version()
        if self.graph:
            try:
                ids = await asyncio.wait_for(
                    self.graph.candidates(question, scope=scope, subject=subject),
                    timeout=self.timeout)
            except Exception as exc:
                self.graph_failed = True
                logging.getLogger(__name__).warning("graph unavailable: %s", type(exc).__name__)
        if revision != self.store.version():
            return Evidence()
        return self.search.lookup(question, scope=scope, subject=subject, day=day,
                                  dense=self.search.encoder is not None, graph_ids=ids)
