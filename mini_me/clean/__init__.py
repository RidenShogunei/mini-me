"""Parse local dialogue exports into review candidates. Never starts training."""

import hashlib
from dataclasses import dataclass


def fingerprint(*parts: str) -> str:
    # Length-prefix each component. Filenames and contact IDs never become output paths.
    digest = hashlib.sha256()
    for part in parts:
        raw = part.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()[:24]


@dataclass(frozen=True)
class Message:
    id: int | str
    role: str
    text: str


@dataclass(frozen=True)
class Candidate:
    source: str
    chat: str
    event: str
    origin: str
    context: tuple[Message, ...] = ()
    target: tuple[Message, ...] = ()
    issue: str | None = None
    gap_minutes: int | None = None
    flags: tuple[str, ...] = ()
    privacy_tier: str | None = None
    privacy_tags: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return fingerprint(self.source, self.chat, self.event,
                           *(str(m.id) for m in self.target))
