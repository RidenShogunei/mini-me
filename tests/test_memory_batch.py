import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path

from mini_me.memory.manager import Claim, MemoryManager
from mini_me.memory.search import Search
from mini_me.memory.store import Store
from mini_me.memory.workspace import Workspace


class BatchTests(unittest.TestCase):
    def test_transaction_and_duplicate(self):
        s = Store(":memory:")
        self.addCleanup(s.close)
        manager = MemoryManager(Search(s))
        a, b = [c for c, _ in manager.propose(
            "杭州教师", speaker="本人", authorized=True, day=1, scope="personal", source="a",
            extract=lambda t: [Claim("城市", "杭州", t), Claim("职业", "教师", t)])]
        choices = [dict(id=a.id, approve=False), dict(id=b.id, approve=True, replaces="wrong")]
        with self.assertRaises(ValueError):
            manager.review_many("personal", choices)
        self.assertEqual(len(manager.pending("personal")), 2)
        with self.assertRaises(ValueError):
            manager.review_many("personal", [choices[0]] * 2)
        choices[1].pop("replaces")
        manager.review_many("personal", choices)
        self.assertFalse(manager.pending("personal"))
        self.assertEqual(manager.quote(b.id, "personal"), "杭州教师")
        self.assertIsNone(manager.quote(a.id, "personal"))

    @unittest.skipUnless(importlib.util.find_spec("langsmith") and importlib.util.find_spec("jieba"),
                         "optional extraction dependencies")
    def test_background_preview_and_approval(self):
        with tempfile.TemporaryDirectory() as d:
            w = Workspace(Path(d))
            go = threading.Event()
            def extract(text):
                go.wait(10)
                return [Claim("城市", text[-2:], text)]
            w.extract = extract
            try:
                w.request(dict(action="save", key="城市", value="杭州"))
                w.request(dict(action="organize", texts=["我后来搬到深圳"]))
                self.assertTrue(w.request(dict(action="pending"))["busy"])
                self.assertEqual(w.recall("城市").cards[0].value, "杭州")
                go.set()
                w.job.result(timeout=15)
                candidate, = w.request(dict(action="pending"))["claims"]
                self.assertEqual(candidate["old"], "杭州")
                self.assertEqual(candidate["quote"], "我后来搬到深圳")
                self.assertEqual(w.recall("城市").cards[0].value, "杭州")
                w.request(dict(action="batch", decisions=[dict(id=candidate["id"], approve=True,
                                                                replaces=candidate["replaces"])]))
                self.assertEqual(w.recall("城市").cards[0].value, "深圳")
            finally:
                go.set()
                w.close()
