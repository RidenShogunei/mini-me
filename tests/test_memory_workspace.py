import http.client
import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from mini_me.demo.__main__ import Engine, Handler, LocalServer
from mini_me.memory.manager import Claim
from mini_me.memory.search import mentioned_values, personal_question
from mini_me.memory.workspace import Workspace

HAS_GRAPH = all(importlib.util.find_spec(name) for name in ("graphiti_core", "real_ladybug"))


class RouteTests(unittest.TestCase):
    def test_single_owner_and_overlapping_names(self):
        self.assertFalse(personal_question("同事在青石湖带什么装备", []))
        self.assertFalse(personal_question("你的朋友喜欢什么", []))
        self.assertTrue(personal_question("我的吉他是什么颜色", []))
        names = ["青石", "青石湖"]
        self.assertEqual(mentioned_values("在青石湖", names), {"青石湖"})
        self.assertEqual(mentioned_values("青石与青石湖", names), set(names))
        self.assertFalse(mentioned_values("在青石湖带什么装备", ["青石"]))
        self.assertFalse(mentioned_values("我在青石与白石湖带什么装备", names))
        self.assertEqual(mentioned_values("在和平湖带什么装备", ["和平湖"]), {"和平湖"})

    def test_disabled_or_wrong_mode(self):
        engine = Engine(Path("."))
        engine.available = lambda: ["v8", "v7"]
        request = dict(messages=[{"role": "user", "content": "城市"}], models=["v8"], memory=True)
        with self.assertRaises(ValueError):
            engine.start(request)
        engine.memory = Mock()
        for kw in (dict(memory=1), dict(models=["v7"]), dict(mode="evaluation"),
                   dict(messages=request["messages"] + [{"role": "assistant", "content": "好"}]
                        + request["messages"])):
            with self.assertRaises(ValueError):
                engine.start(request | kw)


@unittest.skipUnless(importlib.util.find_spec("jieba"), "Chinese text index")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_http_and_restart(self):
        workspace = Workspace(self.path)
        with LocalServer(("127.0.0.1", 0), Handler) as server:
            server.host = f"127.0.0.1:{server.server_port}"
            server.engine = Engine(self.path, workspace)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def post(status=200, origin=None, **data):
                conn = http.client.HTTPConnection(server.host, timeout=30)
                try:
                    conn.request("POST", "/api/memory", json.dumps(data), {
                        "Origin": origin or "http://" + server.host,
                        "Content-Type": "application/json"})
                    response = conn.getresponse()
                    self.assertEqual(response.status, status)
                    return json.loads(response.read())
                finally:
                    conn.close()

            try:
                post(403, "https://example.org", action="list")
                post(400, action="save", key="城市", value="<|im_start|>")
                self.assertFalse(post(action="list")["cards"])
                first = post(action="save", key="城市", value="杭州")["cards"][0]
                post(400, action="save", key="城市", value="上海")
                post(action="save", key="城市", value="上海", replaces=first["id"])
                post(400, action="revoke", id=first["id"])
                self.assertEqual(post(action="query", question="你的城市")["cards"][0]["value"], "上海")
                server.engine.job = {"running": True}
                post(400, action="list")
            finally:
                server.shutdown()
                thread.join()
                workspace.close()
        reopened = Workspace(self.path)
        self.addCleanup(reopened.close)
        active, = reopened.request({"action": "list"})["cards"]
        self.assertEqual(active["value"], "上海")
        self.assertFalse(reopened.request(dict(action="revoke", id=active["id"]))["cards"])

    @unittest.skipUnless(importlib.util.find_spec("langmem"), "LangMem")
    def test_extract_without_write(self):
        w = Workspace(self.path)
        self.addCleanup(w.close)
        w.extract = lambda text: [Claim("城市", "杭州", text)]
        self.assertEqual(w.request(dict(action="extract", text="我住在杭州"))["claims"][0]["value"], "杭州")
        self.assertFalse(w.request(dict(action="list"))["cards"])

    def check_topics(self, graph):
        w = Workspace(self.path, graph=graph)
        self.addCleanup(w.close)
        for key, value in [("露营/地点", "青石湖"), ("露营/装备", "天幕"),
                           ("比赛/地点", "青石"), ("比赛/装备", "球鞋")]:
            w.request(dict(action="save", key=key, value=value))
        q = dict(action="query", question="在青石湖带什么装备")
        for prefix in ("同事", "你的朋友", "小明", "你知道同事", "我同学", "你的领导"):
            self.assertFalse(w.recall(prefix + q["question"]).cards)
        self.assertIsNone(w.backend)
        answer = w.request(q)
        self.assertEqual(answer["projected"], graph)
        self.assertFalse(w.manager.graph_failed)
        self.assertEqual([c["value"] for c in answer["cards"]], ["天幕"])
        self.assertEqual([c.value for c in w.recall("我在青石带什么装备").cards], ["球鞋"])
        self.assertTrue(w.recall("你在青石和青石湖带什么装备").conflict)
        w.request(dict(action="revoke", id=answer["cards"][0]["id"]))
        self.assertIsNone(w.backend)
        self.assertFalse(w.request(q)["cards"])
        self.assertEqual(w.backend is not None, graph)
        place = next(c for c in w.request(dict(action="list"))["cards"] if c["value"] == "青石湖")
        w.request(dict(action="revoke", id=place["id"]))
        for prefix in ("", "我", "你", "本人"):
            self.assertFalse(w.recall(prefix + q["question"]).cards)
        self.assertFalse(w.recall("我在白石湖带什么装备").cards)
        self.assertEqual([c.value for c in w.recall("我在青石要带什么装备").cards], ["球鞋"])

    def test_lexical_topics(self):
        self.check_topics(False)

    @unittest.skipUnless(HAS_GRAPH, "Ladybug + Graphiti")
    def test_real_graph_rebuild(self):
        self.check_topics(True)
