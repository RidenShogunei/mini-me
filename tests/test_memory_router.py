import unittest
from mini_me.memory.router import Router
from mini_me.memory.store import Card, Evidence


def card(i, privacy="public"):
    return Card(i, "s", "sc", "k", "v", privacy=privacy)


class MemoryRouterTests(unittest.TestCase):
    def test_permissions(self):
        calls = []
        ext = Router(lambda p: calls.append(p) or {"ids": ["a"]}, external=True)
        public, private = Evidence((card("a"),)), Evidence((card("a", "private"),))
        self.assertIs(ext.summarize("请外发", public), public)
        self.assertIs(ext.summarize("q", private, consent=True), private)
        self.assertEqual(calls, [])
        seen = {}
        local = Router(lambda p: seen.update(p) or {"ids": ["a"]})
        self.assertEqual(local.summarize("q", private).cards[0].id, "a")
        self.assertEqual(seen["cards"][0]["id"], "a")

    def test_minimal_outbound(self):
        seen = {}
        ev = Evidence((card("a", "shareable"), card("b")))
        out = Router(lambda p: seen.update(p) or {"ids": ["b", "a"]}, external=True)
        ranked = out.summarize("问", ev, consent=True)
        self.assertEqual([c.id for c in ranked.cards], ["b", "a"])
        self.assertEqual(set(seen), {"question", "cards"})
        self.assertEqual(seen["cards"], [{"id": "a", "key": "k", "value": "v"},
                                         {"id": "b", "key": "k", "value": "v"}])

    def test_illegal_returns_and_keep(self):
        ev = Evidence((card("a"), card("b")))
        for bad in (lambda p: {"ids": ["z"]}, lambda p: {"text": "x"}, lambda p: {"ids": []},
                    lambda p: "free", lambda p: {"ids": ["a"], "quote": "密"},
                    lambda p: (_ for _ in ()).throw(RuntimeError())):
            self.assertIs(Router(bad).summarize("q", ev), ev)
        empty, conflict = Evidence(), Evidence((card("a"),), True)
        called = []
        r = Router(lambda p: called.append(1) or {"ids": ["a"]})
        self.assertIs(r.summarize("q", empty), empty)
        self.assertIs(r.summarize("q", conflict), conflict)
        self.assertEqual(called, [])

    def test_explicit_transport(self):
        import json
        from unittest.mock import patch
        from mini_me.memory.router import chat_router
        with self.assertRaises(ValueError):
            chat_router("test", "http://example.org/chat")
        ev = Evidence((card("a"), card("b")))
        with patch("http.client.HTTPSConnection") as client:
            r = chat_router("test", "https://example.org/chat")
            self.assertIs(r.summarize("q", ev), ev)
            client.assert_not_called()
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"message": {"content": '{"ids":["b","a"]}'}}]})
            self.assertEqual(r.summarize("q", ev, consent=True).cards[0].id, "b")
            response.status = 302
            self.assertIs(r.summarize("q", ev, consent=True), ev)
            self.assertEqual(client.call_count, 2)

    def test_no_partial_evidence(self):
        ev = Evidence((card("a"), card("b")))
        self.assertIs(Router(lambda _: {"ids": ["a"]}).summarize("q", ev), ev)
        with self.assertRaises(ValueError):
            Router(lambda _: {}, external="yes")

    def test_workspace_minimizes_and_invalidates(self):
        import importlib.util
        import tempfile
        from pathlib import Path
        from mini_me.memory.workspace import Workspace
        from mini_me.memory.store import Store
        if not importlib.util.find_spec("jieba"):
            self.skipTest("optional Chinese index")
        calls = []
        def rank(payload):
            calls.append(payload)
            return {"ids": [c["id"] for c in reversed(payload["cards"])]}
        with tempfile.TemporaryDirectory() as d:
            w = Workspace(Path(d), router=Router(rank, external=True))
            try:
                for key, value in (("城市", "杭州"), ("职业", "教师")):
                    w.request(dict(action="save", key=key, value=value, privacy="shareable"))
                question = "我的城市和职业是什么"
                self.assertEqual(len(w.recall(question).cards), 2)
                self.assertFalse(calls)
                self.assertEqual(len(w.recall(question, consent=True).cards), 2)
                self.assertEqual(len(calls), 1)
                w.request(dict(action="save", key="昵称", value="小白"))
                w.recall("我的城市和昵称是什么", consent=True)
                self.assertEqual(len(calls), 1)
                def withdraw(payload):
                    other = Store(Path(d) / "personal.sqlite")
                    try:
                        other.revoke(w_source)
                    finally:
                        other.close()
                    return rank(payload)
                w_source = w.recall("城市").cards[0].source
                w.router = Router(withdraw, external=True)
                self.assertFalse(w.recall(question, consent=True).cards)
            finally:
                w.close()

    def test_stale_tab_cannot_authorize_new_destination(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from mini_me.demo.__main__ import Engine
        from mini_me.memory.router import chat_router
        def engine(host):
            router = chat_router("test", "https://" + host + "/chat")
            item = Engine(Path("."), SimpleNamespace(router=router))
            item.available = lambda: ["v8"]
            return item
        a, b = engine("a.example.org"), engine("b.example.org")
        body = dict(models=["v8"], messages=[dict(role="user", content="城市")],
                    memory=True, share_memory=True)
        with patch("mini_me.demo.__main__.threading.Thread") as thread:
            for token in (None, a.route_id):
                with self.assertRaises(ValueError):
                    b.start(body | dict(route_id=token))
            thread.assert_not_called()
            b.start(body | dict(route_id=b.route_id))
            thread.return_value.start.assert_called_once()
