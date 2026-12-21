"""Opt-in single-owner memory for the loopback demo. No implicit message capture."""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from uuid import uuid4

from .manager import Claim, MemoryManager
from .search import Search, personal_question
from .store import Evidence, Store


def field(payload, name, limit):
    value = payload.get(name)
    if (not isinstance(value, str) or not 0 < len(value.strip()) <= limit
            or not value.isprintable() or any(t in value for t in ("<|", "<think>", "</think>"))):
        raise ValueError("记忆字段为空、过长或包含特殊标记")
    return value.strip()


class Workspace:
    """Keep SQLite and the private graph on a single worker across HTTP requests."""

    def __init__(self, folder, *, graph=False, extract_model=None):
        self.extract = None
        self.http = None
        if extract_model:
            import httpx
            from langchain_openai import ChatOpenAI
            from .langmem_extract import langmem_extractor
            self.http = httpx.Client(trust_env=False, follow_redirects=False, timeout=45)
            self.extract = langmem_extractor(ChatOpenAI(
                model=extract_model, base_url="http://127.0.0.1:11434/v1",
                api_key="local", max_retries=0, http_client=self.http, temperature=0))
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.use_graph = graph
        self.backend = self.snapshot = None
        try:
            self.pool.submit(self._open, folder).result()
        except BaseException:
            self.pool.shutdown()
            raise

    def _open(self, folder):
        import jieba  # Fail at opt-in, not after the first write.
        if self.use_graph:
            import real_ladybug
            from graphiti_core.edges import EntityEdge
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.store = Store(folder / "personal.sqlite")
        self.manager = MemoryManager(Search(self.store))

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
        try:
            self.pool.submit(self._close).result()
        finally:
            self.pool.shutdown()
            if self.http:
                self.http.close()

    def request(self, payload):
        return self.pool.submit(self._request, payload).result()

    def recall(self, question):
        return self.pool.submit(self._recall, question).result()

    @staticmethod
    def _view():
        return dict(scope="personal", subject="本人", day=date.today().toordinal())

    def _recall(self, question):
        view = self._view()
        question = question.strip()
        cards, _ = self.store.visible(**view)
        if not personal_question(question, cards):
            return Evidence()
        revision = (self.store.version(), view["day"])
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
        return asyncio.run(self.manager.lookup(question, **view))

    def _request(self, payload):
        view = self._view()
        action = payload.get("action")
        if action == "extract" and self.extract:
            text = field(payload, "text", 1500)
            try:
                from langsmith import tracing_context
                with tracing_context(enabled=False):
                    candidates = self.manager.propose(
                        text, source=uuid4().hex, scope=view["scope"], speaker="本人",
                        day=view["day"], authorized=True, extract=self.extract)
            except Exception:
                raise ValueError("提取失败，请检查本地模型是否支持工具调用和原文引用") from None
            # Only an explicit form submission can create an active card.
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
        elif action == "revoke":
            card_id = field(payload, "id", 64)
            cards, _ = self.store.visible(**view)
            target = next((c for c in cards if c.id == card_id), None)
            if not target:
                raise ValueError("记录已失效，请刷新")
            self.manager.revoke(target.source)
            self._discard()
        elif action not in ("list", "query"):
            raise ValueError("未知记忆操作")
        if action == "query":
            cards = self._recall(field(payload, "question", 1000)).cards
        else:
            cards, _ = self.store.visible(**view)
        return dict(cards=[dict(id=c.id, key=c.key, value=c.value) for c in cards],
                    graph=self.use_graph, projected=self.backend is not None and not self.manager.graph_failed)
