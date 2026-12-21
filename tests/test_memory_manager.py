import importlib.util
import unittest
from unittest.mock import AsyncMock, Mock

from mini_me.memory.manager import Claim, MemoryManager
from mini_me.memory.search import Search
from mini_me.memory.store import Card, Store


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.manager = MemoryManager(Search(self.store))
        self.addCleanup(self.manager.search.close)

    def propose(self, value="杭州", **kw):
        args = dict(source="s", scope="home", day=1, speaker="本人", authorized=True,
                    extract=lambda text: [Claim("城市", value, text)])
        return self.manager.propose("我住在" + value, **(args | kw))[0][0]

    def test_metadata_and_quote(self):
        extract = Mock()
        for args in (dict(authorized=False), dict(speaker="助手")):
            with self.assertRaises(PermissionError):
                self.propose(extract=extract, **args)
        extract.assert_not_called()
        with self.assertRaises(ValueError):
            self.propose(extract=lambda _: [Claim("城市", "深圳", "住在深圳")])

    def test_explicit_change(self):
        first = self.propose()
        self.assertEqual(self.store.visible("home", "本人", 1)[0], [])
        self.manager.review(first.id, approve=True)
        second = self.propose("上海", day=2, source="b")
        with self.assertRaises(ValueError):
            self.manager.review(second.id, approve=True)
        self.manager.review(second.id, approve=True, replaces=first.id)
        self.assertEqual(self.store.visible("home", "本人", 2)[0][0].value, "上海")
        self.manager.revoke("b")
        self.assertFalse(self.store.visible("home", "本人", 2)[0])

    def test_revoke_before_approval(self):
        card = self.propose()
        self.manager.revoke("s")
        with self.assertRaises(KeyError):
            self.manager.review(card.id, approve=True)
        with self.assertRaises(PermissionError):
            self.propose()
        with self.assertRaises(ValueError):
            self.store.put([card])

    def test_rejected_and_stale(self):
        card = self.propose()
        self.assertIsNone(self.manager.review(card.id, approve=False))
        with self.assertRaises(KeyError):
            self.manager.review(card.id, approve=True)
        revision = self.store.version()
        self.store.revoke("other")
        with self.assertRaises(ValueError):
            self.store.put([card], expected_version=revision)
        self.assertEqual(self.store.visible("home", "本人", 1)[0], [])


@unittest.skipUnless(importlib.util.find_spec("jieba"), "optional Chinese index")
class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.graph = AsyncMock()
        self.manager = MemoryManager(Search(self.store), graph=self.graph)
        self.addCleanup(self.manager.search.close)
        self.partition = dict(scope="home", subject="本人", day=2)
        self.store.put([Card("a", "s", "home", "城市", "杭州"),
                        Card("b", "s", "home", "职业", "教师"),
                        Card("c", "t", "other", "天气", "晴"),
                        Card("d", "u", "home", "爱好", "滑雪", subject="同学"),
                        Card("e", "v", "home", "计划", "徒步", since=3)])
        self.graph.candidates.return_value = ["c", "d", "e", "a", "missing"]

    async def test_visible_ids_only(self):
        self.assertEqual(await self.manager.project(**self.partition), 2)
        self.assertEqual(self.graph.index.await_count, 2)
        result = await self.manager.lookup("居住地", **self.partition)
        self.assertEqual([c.id for c in result.cards], ["a"])
        self.manager.revoke("s")
        self.assertFalse((await self.manager.lookup("居住地", **self.partition)).cards)

    async def test_same_source_and_fallback(self):
        self.graph.candidates.side_effect = TimeoutError()
        with self.assertLogs("mini_me.memory.manager", "WARNING"):
            result = await self.manager.lookup("你的城市和职业是什么", **self.partition)
        self.assertEqual({c.id for c in result.cards}, {"a", "b"})

    async def test_revoke_during_lookup(self):
        async def stale(*args, **kwargs):
            self.store.revoke("s")
            return ["a"]
        self.graph.candidates.side_effect = stale
        self.assertFalse((await self.manager.lookup("城市", **self.partition)).cards)
