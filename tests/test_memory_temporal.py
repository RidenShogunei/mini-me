import importlib.util
import tempfile
import unittest
from pathlib import Path

from mini_me.memory.workspace import Workspace

GRAPH = all(importlib.util.find_spec(n) for n in ("real_ladybug", "graphiti_core"))


@unittest.skipUnless(importlib.util.find_spec("jieba"), "optional Chinese index")
class TimeTests(unittest.TestCase):
    def check_events(self, graph):
        with tempfile.TemporaryDirectory() as d:
            w = Workspace(Path(d), graph=graph)
            try:
                for event, day, place, gear in (("B", 8, "东山", "雨衣"), ("A", 3, "青石湖", "天幕")):
                    for attr, value in (("地点", place), ("装备", gear)):
                        w.request(dict(action="save", event_id=event, occurred_at=day,
                                       key="露营/" + attr, value=value))
                def values(q):
                    return [c.value for c in w.recall(q).cards]
                self.assertEqual(values("第一次露营带啥"), ["天幕"])
                self.assertEqual(values("上次露营去哪"), ["东山"])
                self.assertEqual(values("上次去湖边露营要带啥"), ["天幕"])
                self.assertEqual(values("对比露营/装备"), ["天幕", "雨衣"])
                self.assertEqual(values("在青石湖带什么装备"), ["天幕"])
                self.assertTrue(w.recall("露营/装备").conflict)
                self.assertEqual(w.backend is not None, graph)
                [last] = w.recall("上次露营带啥").cards
                w.request(dict(action="revoke", id=last.id))
                self.assertFalse(values("上次露营带啥"))
                self.assertFalse(values("对比露营/装备"))
            finally:
                w.close()

    def test_local(self):
        self.check_events(False)

    @unittest.skipUnless(GRAPH, "Graphiti + LadybugDB")
    def test_projection(self):
        self.check_events(True)
