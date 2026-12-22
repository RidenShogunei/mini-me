import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mini_me.demo.__main__ import Engine
from mini_me.memory.hindsight import HindsightWorkspace


class ApprovalRevisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.backend = Mock()
        self.backend.facts.side_effect = lambda s: [dict(id="1", document_id=s, text="公园散步")]
        self.ws = HindsightWorkspace(self.folder, "rev", backend=self.backend)
        self.engine = Engine(self.folder, self.ws)

    def call(self, payload):
        return self.engine.memory_request(dict(payload, route_id=self.engine.route_id))

    def _approved_candidate(self):
        doc = self.call(dict(action="retain", text="今天在公园散步。", consent=True, journal=True))
        rev, source = doc["revision"], doc["source"]
        appr = {"1": doc["facts"][0]["digest"]}
        self.backend.original.return_value = "今天在公园散步。"
        out = self.call(dict(action="approve", source=source, approved=appr, revision=rev, candidate=True))
        self.assertTrue(out["journal"]["candidate"])
        tab = self.call(dict(action="inspect", source=source))["revision"]
        return source, appr, tab

    def test_two_tabs_stale_blocks_remote_then_refresh(self):
        from mini_me.sft.sources import load
        source, appr, tab = self._approved_candidate()
        stale = dict(source=source, approved=appr, revision=tab, candidate=True)
        first = self.call(dict(action="approve", source=source, revision=tab,
                               approved={}, candidate=False))
        self.backend.reset_mock()
        for action in ("approve", "forget"):
            with self.assertRaisesRegex(ValueError, "刷新"):
                self.call(dict(action=action, **stale))
        self.assertFalse(self.backend.mock_calls)
        self.assertFalse(self.call(dict(action="query", question="散步"))["cards"])
        self.assertFalse(load(journal=self.ws.path).records)
        reopened = HindsightWorkspace(self.folder, "rev", backend=self.backend)
        self.assertFalse(reopened.recall("散步").cards)
        self.assertFalse(reopened.state["journal"][source]["candidate"])
        refreshed = self.call(dict(action="inspect", source=source))
        self.assertEqual(refreshed["revision"], first["revision"])
        ok = self.call(dict(stale, action="approve", revision=refreshed["revision"]))
        self.assertEqual(ok["count"], 1)
        self.assertTrue(ok["journal"]["candidate"])

    def test_revision_required_and_integer(self):
        doc = self.call(dict(action="retain", text="公园散步", consent=True))
        self.assertEqual(doc["revision"], 1)
        self.backend.reset_mock()
        for action in ("approve", "forget"):
            body = dict(action=action, source=doc["source"], approved={})
            with self.assertRaises(ValueError):
                self.call(body)
            for bad in (True, False, 1.0, "1", None, 0):
                with self.subTest(action=action, revision=bad), self.assertRaises(ValueError):
                    self.call(dict(body, revision=bad))
        self.assertFalse(self.backend.mock_calls)
