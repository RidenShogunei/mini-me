import importlib.util
import tempfile
import unittest
from pathlib import Path

from mini_me.memory.manager import Claim, MemoryManager
from mini_me.memory.search import Search
from mini_me.memory.store import Card, Store


class MemoryV3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "m.sqlite")
        self.store = self.manager = None
        self.reopen()

    def tearDown(self):
        self.manager.search.close()
        self.store.close()

    def reopen(self):
        if self.manager:
            self.manager.search.close()
        if self.store:
            self.store.close()
        self.store = Store(self.path)
        self.manager = MemoryManager(Search(self.store))

    def propose(self, text, key, value, **kw):
        base = dict(source="src", scope="home", day=10, speaker="本人", authorized=True,
                    extract=lambda t: [Claim(key, value, t)])
        base.update(kw)
        return self.manager.propose(text, **base)

    def test_restart_reject_revoke_scope(self):
        text = "我住在杭州"
        card, quote = self.propose(text, "城市", "杭州")[0]
        self.assertEqual((quote, card.privacy), (text, "private"))
        self.assertEqual([c.id for c, _ in self.manager.pending("home")], [card.id])
        self.assertFalse(list(self.manager.pending("work")))
        self.assertIsNone(self.manager.quote(card.id, "home"))
        self.reopen()
        self.assertEqual(self.manager.pending("home")[0][1], quote)
        self.assertIsNone(self.manager.review(card.id, approve=False))
        self.assertFalse(list(self.manager.pending("home")))
        card, quote = self.propose("我住在苏州", "城市", "苏州", source="s2")[0]
        self.manager.review(card.id, approve=True)
        self.assertEqual(self.manager.quote(card.id, "home"), quote)
        self.assertIsNone(self.manager.quote(card.id, "work"))
        self.manager.revoke("s2")
        self.assertIsNone(self.manager.quote(card.id, "home"))

    def test_events_and_privacy(self):
        a, _ = self.propose("露营在莫干山", "地点", "莫干山", event_id="e1", entity_id="camp", occurred_at=3)[0]
        b, _ = self.propose("露营在千岛湖", "地点", "千岛湖", event_id="e2", entity_id="camp",
                            occurred_at=8, source="s2")[0]
        self.assertEqual((a.event_id, a.entity_id, a.occurred_at, a.privacy), ("e1", "camp", 3, "private"))
        self.manager.review(a.id, approve=True)
        self.manager.review(b.id, approve=True)
        cards, conflicts = self.store.visible("home", "本人", 10)
        self.assertEqual({c.value for c in cards}, {"莫干山", "千岛湖"})
        self.assertNotIn("地点", conflicts)
        nxt = self.propose("露营改在安吉", "地点", "安吉", event_id="e1",
                           entity_id="camp", occurred_at=3, source="s3")[0][0]
        with self.assertRaises(ValueError):
            self.manager.review(nxt.id, approve=True, replaces="missing")
        self.assertEqual(self.manager.review(nxt.id, approve=True, replaces=a.id).value, "安吉")
        for privacy in ("shareable", "public"):
            card = self.propose(f"隐私{privacy}记录", "标记", privacy, privacy=privacy, source=privacy)[0][0]
            self.assertEqual(card.privacy, privacy)
        with self.assertRaises(ValueError):
            self.propose("非法隐私", "标记", "非法", privacy="secret", source="bad")

    def test_old_database_and_stale_proposal(self):
        old, _ = self.propose("我住在杭州", "城市", "杭州")[0]
        self.manager.review(old.id, approve=True)
        with self.store.db:
            for col in ("event_id", "entity_id", "privacy", "occurred_at"):
                self.store.db.execute("ALTER TABLE cards DROP COLUMN " + col)
        self.reopen()
        visible, _ = self.store.visible("home", "本人", 10)
        self.assertEqual(visible[0].privacy, "private")
        stale, _ = self.propose("我住在广州", "城市", "广州", source="2")[0]
        new, _ = self.propose("我住在深圳", "城市", "深圳", day=11, source="3")[0]
        self.manager.review(new.id, approve=True, replaces=old.id)
        with self.assertRaises(ValueError):
            self.manager.review(stale.id, approve=True, replaces=old.id)
        self.manager.revoke("2")
        self.assertFalse(self.manager.pending("home"))

    def test_conflict_is_local_to_event(self):
        self.store.put([Card("a", "1", "home", "露营/装备", "雨衣", event_id="e1"),
                        Card("b", "2", "home", "露营/装备", "水壶", event_id="e1"),
                        Card("c", "3", "home", "露营/装备", "天幕", event_id="e2"),
                        Card("d", "4", "home", "露营/地点", "青石湖", event_id="e2")])
        self.assertEqual(self.store.visible("home", "本人", 10)[1], {"露营/装备"})
        candidate, _ = self.propose("带帐篷", "露营/装备", "帐篷", event_id="e2")[0]
        self.manager.review(candidate.id, approve=True, replaces="c")
        if importlib.util.find_spec("jieba"):
            result = self.manager.search.lookup("在青石湖带什么装备", scope="home", subject="本人", day=10)
            self.assertEqual([c.value for c in result.cards], ["帐篷"])
