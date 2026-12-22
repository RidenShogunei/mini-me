"""Opt-in single-owner memory for the loopback demo. No implicit message capture."""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from uuid import uuid4

from .manager import Claim, MemoryManager
from .search import Search
from .query import plan, local_rewriter
from .store import Evidence, Store
from .temporal import events


def field(payload, name, limit):
    value = payload.get(name)
    if (not isinstance(value, str) or not 0 < len(value.strip()) <= limit
            or not value.isprintable() or any(t in value for t in ("<|", "<think>", "</think>"))):
        raise ValueError("记忆字段为空、过长或包含特殊标记")
    return value.strip()


class Workspace:
    """Keep SQLite and the private graph on a single worker across HTTP requests."""

    def __init__(self, folder, *, graph=False, extract_model=None, rewrite_model=None, router=None,
                 agent_model=None, encoder=None, serial=False):
        self.agent = None
        self.trace = []
        self.encoder = encoder
        if agent_model:
            if extract_model or rewrite_model or router:
                raise ValueError("自主记忆模式不能混用其他模型路由")
            from .agent import LocalModel
            self.agent = LocalModel(agent_model, serial=serial)
        self.router = router
        self.rewrite = local_rewriter(rewrite_model) if rewrite_model else None
        self.extract = None
        self.http = None
        if self.agent:
            from .agent_extract import audited_claims
            self.extract = lambda text: audited_claims(text, self.agent)
        if extract_model:
            import httpx
            from langchain_openai import ChatOpenAI
            from .langmem_extract import langmem_extractor
            self.http = httpx.Client(trust_env=False, follow_redirects=False, timeout=45)
            self.extract = langmem_extractor(ChatOpenAI(
                model=extract_model, base_url="http://127.0.0.1:11434/v1",
                api_key="local", max_retries=0, http_client=self.http, temperature=0))
        self.organizer = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.use_graph = graph
        self.backend = self.snapshot = None
        try:
            self.pool.submit(self._open, folder).result()
        except BaseException:
            self.organizer.shutdown()
            self.pool.shutdown()
            if self.http:
                self.http.close()
            raise

    def _open(self, folder):
        # Verify optional backends before creating personal files or accepting writes.
        import jieba  # noqa: F401
        if self.use_graph:
            import real_ladybug  # noqa: F401
            from graphiti_core.edges import EntityEdge  # noqa: F401
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.store = Store(folder / "personal.sqlite")
        self.manager = MemoryManager(Search(self.store, self.encoder))

    def _discard(self):
        backend, self.backend = self.backend, None
        self.manager.graph = self.snapshot = None
        if backend is not None:
            backend.close()

    def _close(self):
        try:
            self._discard()
        finally:
            self.manager.search.close()
            self.store.close()

    def close(self):
        self.organizer.shutdown()
        try:
            self.pool.submit(self._close).result()
        finally:
            self.pool.shutdown()
            if self.http:
                self.http.close()

    def request(self, payload):
        return self.pool.submit(self._request, payload).result()

    def recall(self, question, *, consent=False):
        return self.pool.submit(self._rank, question, consent).result()

    def _rank(self, question, consent):
        version = self.store.version()
        evidence = self._recall(question, rank=self.router is not None)
        if version != self.store.version():
            return Evidence()
        if self.router and evidence.cards and not question.strip().startswith("对比"):
            evidence = self.router.summarize(question, evidence, consent=consent)
        return evidence if version == self.store.version() else Evidence()

    @staticmethod
    def _view():
        return dict(scope="personal", subject="本人", day=date.today().toordinal())

    def version(self):
        return self.pool.submit(self.store.version).result()

    def _recall(self, question, day=None, *, rank=False):
        view = self._view()
        if day is not None:
            if type(day) is not int or not 1 <= day <= view["day"]:
                raise ValueError("查询日期无效")
            view["day"] = day
        question = question.strip()
        revision = (self.store.version(), view["day"])
        cards, conflicts = self.store.visible(**view)
        self.trace = []
        raw = question
        if not self.agent:
            question = plan(question, cards, self.rewrite)
        if not question or self.store.version() != revision[0]:
            return Evidence()
        if self.use_graph and self.snapshot != revision:
            from .graphiti_index import GraphitiIndex
            from .local_graph import LocalGraph
            self._discard()
            try:
                self.backend = LocalGraph(":memory:")
                self.manager.graph = GraphitiIndex(self.backend, uuid4().hex)
                asyncio.run(self.manager.project(**view))
                self.snapshot = revision
            except Exception as exc:
                self._discard()
                logging.getLogger(__name__).warning("graph projection unavailable: %s",
                                                    type(exc).__name__)
        if self.agent:
            from .agent import retrieve
            return retrieve(self.manager, view, question, cards, conflicts, self.agent, self.trace)
        answer = events(raw, question, cards)
        if self.store.version() != revision[0]:
            return Evidence()
        if answer is None:
            return asyncio.run(self.manager.lookup(question, **view, limit=12 if rank else 3))
        if self.backend and answer.cards:
            group = self.manager.graph.group_id(view["scope"], view["subject"])
            try:
                for card in answer.cards:
                    if card.id not in self.backend.event_cards(group, card.event_id):
                        return Evidence()
            except Exception:
                self._discard()
        return answer if self.store.version() == revision[0] else Evidence()

    def _statement(self, text):
        if self.agent and isinstance(text, str):
            text = text.replace("\r\n", "\n")
            field(dict(text=text.replace("\n", " ")), "text", 1500)
            return text.strip()
        return field(dict(text=text), "text", 1500)

    def _extract_claims(self, text):
        if self.agent:
            return self.extract(text)
        from langsmith import tracing_context
        with tracing_context(enabled=False):
            claims = list(self.extract(text))
        for claim in claims:
            field(dict(key=claim.key), "key", 40)
            field(dict(value=claim.value), "value", 200)
            if len(claim.key.strip()) < 2 or claim.key.count("/") > 1:
                raise ValueError("候选属性无效")
        return claims

    def _organize(self, texts, day):
        for text in texts:
            claims = self._extract_claims(text)
            self.pool.submit(self.manager.propose, text, source=uuid4().hex,
                             scope="personal", speaker="本人", day=day,
                             authorized=True, extract=lambda _: claims).result()

    def _pending(self, view):
        cards, conflicts = self.store.visible_slots(**view)
        current = {c.slot: c for c in cards}
        claims = []
        for c, quote in self.manager.pending(view["scope"]):
            old = current.get(c.slot)
            claims.append(dict(**self._card(c), quote=quote, old=old.value if old else "",
                               replaces=old.id if old else "", conflict=c.slot in conflicts))
        busy = self.job is not None and not self.job.done()
        failed = self.job is not None and not busy and self.job.exception() is not None
        return dict(claims=claims, busy=busy, error="整理中断，已完成的候选仍可审核" if failed else "")

    def _request(self, payload):
        view = self._view()
        action = payload.get("action")
        scope = view["scope"]
        if action == "pending":
            return self._pending(view)
        if action == "organize":
            if not self.extract or self.job is not None and not self.job.done():
                raise ValueError("请先配置本地提取模型或等待上次整理完成")
            texts = payload.get("texts")
            if not isinstance(texts, list) or not 1 <= len(texts) <= 20:
                raise ValueError("请选择 1 到 20 条本人发言")
            checked = [self._statement(t) for t in texts]
            self.job = self.organizer.submit(self._organize, checked, view["day"])
            return dict(busy=True)
        if action == "conflicts":
            return dict(conflicts=sorted(self.store.visible(**view)[1]))
        if action == "timeline":
            return dict(cards=[self._card(c) for c in self.store.timeline(
                **view, key=field(payload, "key", 40))])
        if action in ("extract", "propose") and self.extract:
            text = self._statement(payload.get("text"))
            try:
                candidates = self.manager.propose(
                    text, source=uuid4().hex, scope=scope, speaker="本人",
                    day=view["day"], authorized=True, extract=self._extract_claims)
            except Exception:
                raise ValueError("提取失败，请检查本地模型是否支持工具调用和原文引用") from None
            if action == "propose":
                return dict(claims=[dict(id=c.id, key=c.key, value=c.value, quote=q)
                                    for c, q in candidates])
            # Preview only. A persistent proposal is a distinct owner action.
            for card, _ in candidates:
                self.manager.review(card.id, approve=False)
            return dict(claims=[dict(key=c.key, value=c.value, quote=q)
                                for c, q in candidates if len(c.key) <= 40 and len(c.value) <= 200])
        if action == "save":
            key = field(payload, "key", 40)
            value = field(payload, "value", 200)
            if len(key) < 2:
                raise ValueError("属性名至少需要两个字符")
            if "/" in key and (key.count("/") != 1 or any(
                    len(part.strip()) < 2 for part in key.split("/"))):
                raise ValueError("请用主题/属性格式，两部分各至少两个字符")
            quote = f"我的{key}是{value}"
            # The owner explicitly confirms this structured assertion in the UI.
            [(card, _)] = self.manager.propose(
                quote, source=uuid4().hex, scope=view["scope"], speaker="本人",
                day=view["day"], authorized=True, extract=lambda t: [Claim(key, value, t)],
                event_id=payload.get("event_id", ""), entity_id=payload.get("entity_id", ""),
                occurred_at=payload.get("occurred_at"), privacy=payload.get("privacy", "private"))
            try:
                self.manager.review(card.id, approve=True, replaces=payload.get("replaces", ""))
            except ValueError:
                self.manager.review(card.id, approve=False)
                raise ValueError("属性已存在或已更新，请刷新并选择对应记录修改") from None
            self._discard()
        elif action == "batch":
            self.manager.review_many(scope, payload.get("decisions"))
            self._discard()
        elif action == "review":
            card_id = field(payload, "id", 64)
            if not any(c.id == card_id for c, _ in self.manager.pending(scope)):
                raise ValueError("候选已失效")
            self.manager.review(card_id, approve=payload.get("approve"),
                                replaces=payload.get("replaces", ""))
            self._discard()
        elif action == "revoke":
            by_source = "source" in payload
            card_id = field(payload, "source" if by_source else "id", 128)
            if by_source:
                source = card_id if self.store.owns_source(card_id, scope, view["subject"]) else None
            else:
                cards, _ = self.store.visible(**view)
                source = next((c.source for c in cards if c.id == card_id), None)
            if not source:
                raise ValueError("记录已失效，请刷新")
            self.manager.revoke(source)
            self._discard()
        elif action not in ("list", "query"):
            raise ValueError("未知记忆操作")
        if action == "query":
            cards = self._recall(field(payload, "question", 1000), payload.get("day")).cards
        else:
            cards, _ = self.store.visible(**view)
        return dict(cards=[self._card(c) for c in cards],
                    trace=list(self.trace) if action == "query" else [],
                    graph=self.use_graph, projected=self.backend is not None and not self.manager.graph_failed)

    @staticmethod
    def _card(c):
        return dict(id=c.id, key=c.key, value=c.value, source=c.source, recorded=c.recorded,
                    event_id=c.event_id, entity_id=c.entity_id, occurred_at=c.occurred_at,
                    privacy=c.privacy)
