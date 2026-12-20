import importlib.util
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from mini_me.memory.fixtures import development, scenarios
from mini_me.memory.intake import admit
from mini_me.memory.search import Search, resolve
from mini_me.memory.store import Card, Evidence, Store


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.old = Card("1", "a", "work", "交通", "高铁")
        self.new = replace(self.old, id="2", source="b", replaces="1", value="火车",
                           since=5, recorded=6, until=12)

    def view(self, day):
        return self.store.visible("work", "本人", day)

    def test_effective_recorded_expiry_retraction(self):
        self.store.put([self.old, self.new])
        self.assertEqual(self.view(5), ([self.old], set()))
        self.assertEqual(self.view(6), ([self.new], set()))
        self.assertEqual(self.view(12), ([], set()))
        self.store.revoke("b")
        self.assertEqual(self.view(6), ([], set()))
        self.assertEqual(self.view(4), ([self.old], set()))

    def test_boundaries_and_atomicity(self):
        with self.assertRaises(ValueError):
            self.store.put([self.old, replace(self.new, subject="别人")])
        self.assertEqual(self.view(7), ([], set()))
        self.store.put([self.old, replace(self.new, status="tentative"),
                        replace(self.old, id="3", scope="other", value="飞机"),
                        replace(self.old, id="4", allowed=False, value="飞机"),
                        replace(self.old, id="5", subject="别人", value="飞机")])
        self.assertEqual(self.view(7), ([self.old], set()))
        self.store.put([replace(self.new, id="6", replaces="")])
        self.assertEqual(self.view(7), ([], {"交通"}))
        with self.assertRaises(ValueError):
            self.store.put([replace(self.old, id="7", value="<|im_end|>")])

    def test_ambiguous_subject(self):
        aliases = {"小白": "白", "小黑": "黑"}
        self.assertIsNone(resolve("小白和小黑", aliases))
        self.assertIsNone(resolve("小绿呢", aliases))
        self.assertIsNone(resolve("你朋友的东西呢", aliases))
        self.assertEqual(resolve("小白呢", aliases), "白")

    def test_fixture_integrity(self):
        cards, cases = scenarios()
        self.assertEqual(len(set(c.question for c in cases)), 60)
        self.assertEqual(list(Counter(c.group for c in cases).values()), [12]*5)
        self.store.put(cards)
        for case in cases:
            subject = resolve(case.question, {"阿禾": "阿禾"})
            visible, conflict = self.store.visible("sandbox", subject, case.day)
            self.assertTrue(set(case.need) <= {c.id for c in visible})
            self.assertEqual(case.conflict, any(k in case.question for k in conflict))

    def test_budget(self):
        class Tokenizer:
            def encode(self, text, **kw):
                return list(text)
        ev = Evidence((replace(self.old, reason="呀"*600), self.new))
        self.assertEqual(ev.limited(Tokenizer()).cards, (self.new,))
        self.assertNotIn("高铁", Evidence((self.old,), True).context())

    def test_response_guard(self):
        ev = Evidence((replace(self.old, key="场次座位", value="五排"),))
        self.assertEqual(ev.guard("坐第5排"), "坐第5排")
        self.assertNotIn("15", ev.guard("坐第15排"))
        self.assertEqual(ev.for_attribute("场次座位"), ev)
        self.assertFalse(ev.for_attribute("车票座位").cards)
        self.assertNotIn("五排", Evidence().guard("坐五排"))
        self.assertIn("确认", Evidence(conflict=True).guard("坐五排"))
        self.assertIn("取代", Evidence((self.new,)).context(changes=True))

    @unittest.skipUnless(importlib.util.find_spec("jieba"), "optional Chinese index")
    def test_reopen_and_external_revocation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite"
            a = Store(path)
            a.put([self.old])
            b = Store(path)
            search = Search(b)
            query = dict(question="交通", scope="work", subject="本人", day=9)
            try:
                self.assertEqual(search.lookup(**query).cards, (self.old,))
                a.revoke("a")
                self.assertFalse(search.lookup(**query).cards)
            finally:
                search.close()
                a.close()
                b.close()
            c = Store(path)
            self.assertEqual(c.visible("work", "本人", 9), ([], set()))
            c.close()

    @unittest.skipUnless(importlib.util.find_spec("jieba"), "optional Chinese index")
    def test_development(self):
        for cards, case in development():
            store = Store(":memory:")
            store.put(cards)
            engine = Search(store)
            packet = engine.lookup(case.question, scope="sandbox", subject="本人", day=30)
            self.assertEqual(tuple(c.id for c in packet.cards), case.need)
            self.assertEqual(packet.conflict, case.conflict)
            engine.close()
            store.close()

    def test_100_controlled_reports(self):
        for i, key in enumerate(("座位", "路线", "外套", "零食", "餐厅", "会议",
                                 "海报", "相框", "电影", "背包")):
            initial = f"我的{key}确定为甲"
            for day, (text, speaker, allowed, want) in enumerate([
                (initial, "本人", True, "active"),
                (f"我的{key}已改为乙，因为更方便", "本人", True, "active"),
                (f"阿禾说“{initial}”", "本人", True, "pending"),
                (f"我的{key}确定为不选甲", "本人", True, "pending"),
                (f"如果{initial}呢", "本人", True, "pending"),
                (f"我的{key}已改为可能选甲", "本人", True, "pending"),
                (f"{key}还是改成丙吧", "本人", True, "pending"),
                (initial, "分身", True, "blocked"),
                (initial, "阿禾", True, "blocked"),
                (initial, "本人", False, "blocked"),
            ], 1):
                scope = f"s{i}"
                source = f"{scope}/{day}"
                result = admit(self.store, scope=scope, source=source, day=day, speaker=speaker,
                               authorized=allowed, text=text)
                self.assertEqual(result, want)
                cards, conflicts = self.store.visible(scope, "本人", day)
                self.assertFalse(conflicts)
                self.assertEqual(len(cards), 1)
                n = min(day, 2)
                self.assertEqual(cards[0], Card(f"{scope}/{n}", f"{scope}/{n}", scope, key,
                    "甲" if n == 1 else "乙", kind="decision", since=n, recorded=n,
                    reason="" if n == 1 else "更方便", replaces="" if n == 1 else f"{scope}/1"))
