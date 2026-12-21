import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mini_me.memory.graphiti_index import GraphitiIndex
from mini_me.memory.store import Card

if importlib.util.find_spec("real_ladybug"):
    import real_ladybug as lbug
    from mini_me.memory.local_graph import LocalGraph
else:
    lbug = None
    LocalGraph = None


def _card(**kw):
    base = dict(id="c1", source="s", scope="home", key="露营/地点", value="湖边", subject="本人")
    base.update(kw)
    return Card(**base)


def node(group, role, name):
    return SimpleNamespace(uuid=f"{group}|{role}|{name}", name=name, group_id=group, labels=[role])


def edge(group, key, card_id, source, target, **attrs):
    payload = {"card_id": card_id}
    payload.update(attrs)
    return SimpleNamespace(
        uuid=card_id, name=key, fact=key, group_id=group,
        source_node_uuid=source.uuid, target_node_uuid=target.uuid,
        attributes=payload,
    )


class _Client:
    def __init__(self):
        self.triplets = []

    async def add_triplet(self, source, edge, target):
        self.triplets.append((source, edge, target))
        return SimpleNamespace(edges=[edge])

    async def search(self, question, group_ids=None):
        return []


class GraphitiEventAttrTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = _Client()
        self.idx = GraphitiIndex(self.client, "ns")
        if importlib.util.find_spec("graphiti_core"):
            return
        nodes, edges = types.ModuleType("graphiti_core.nodes"), types.ModuleType("graphiti_core.edges")
        nodes.EntityNode = lambda **kw: SimpleNamespace(**kw)
        edges.EntityEdge = lambda **kw: SimpleNamespace(**kw)
        modules = patch.dict(sys.modules, {"graphiti_core": types.ModuleType("graphiti_core"),
                                          "graphiti_core.nodes": nodes, "graphiti_core.edges": edges})
        modules.start()
        self.addCleanup(modules.stop)

    async def test_edge_carries_event_fields(self):
        await self.idx.index(_card(event_id="trip-a", entity_id="camp", occurred_at=12))
        await self.idx.index(_card(id="c2", event_id="trip-b", entity_id="camp", occurred_at=None))
        a, b = (item[1].attributes for item in self.client.triplets)
        self.assertEqual(a["event_id"], "trip-a")
        self.assertEqual(a["entity_id"], "camp")
        self.assertEqual(a["occurred_at"], 12)
        self.assertEqual(b["event_id"], "trip-b")
        self.assertIsNone(b["occurred_at"])
        self.assertEqual(a["card_id"], "c1")


@unittest.skipUnless(LocalGraph, "real_ladybug optional")
class TemporalGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_topic_events_do_not_hop(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = LocalGraph(Path(tmp) / "graph")
            subject = node("g-a", "Subject", "本人")
            lake = node("g-a", "Value", "湖边")
            hill = node("g-a", "Value", "山顶")
            day_a = node("g-a", "Value", "周六")
            day_b = node("g-a", "Value", "周日")
            other = node("g-b", "Subject", "本人")
            other_day = node("g-b", "Value", "周五")
            await graph.add_triplet(subject, edge(
                "g-a", "露营/地点", "c-a-loc", subject, lake,
                event_id="trip-a", entity_id="camp", occurred_at=10), lake)
            await graph.add_triplet(subject, edge(
                "g-a", "露营/日期", "c-a-day", subject, day_a,
                event_id="trip-a", entity_id="camp", occurred_at=10), day_a)
            await graph.add_triplet(subject, edge(
                "g-a", "露营/地点", "c-b-loc", subject, hill,
                event_id="trip-b", entity_id="camp", occurred_at=20), hill)
            await graph.add_triplet(subject, edge(
                "g-a", "露营/日期", "c-b-day", subject, day_b,
                event_id="trip-b", entity_id="camp", occurred_at=20), day_b)
            await graph.add_triplet(other, edge(
                "g-b", "露营/日期", "c-other", other, other_day,
                event_id="trip-a", entity_id="camp", occurred_at=10), other_day)
            hop_a = await graph.search("湖边对应的日期是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in hop_a}, {"c-a-day"})
            hop_b = await graph.search("山顶对应的日期是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in hop_b}, {"c-b-day"})
            self.assertEqual(graph.event_cards("g-a", "trip-a"), ["c-a-day", "c-a-loc"])
            self.assertEqual(graph.event_cards("g-a", "trip-b"), ["c-b-day", "c-b-loc"])
            self.assertEqual(graph.event_cards("g-b", "trip-a"), ["c-other"])
            self.assertEqual(graph.event_cards("g-a", ""), [])
            rows = graph._all(
                "MATCH ()-[f:Fact {card_id: $cid}]->() RETURN f.event_id, f.entity_id, f.occurred_at",
                {"cid": "c-a-loc"},
            )
            self.assertEqual(rows, [["trip-a", "camp", 10]])
            graph.close()
            reopened = LocalGraph(Path(tmp) / "graph")
            again = await reopened.search("湖边对应的日期是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in again}, {"c-a-day"})
            self.assertEqual(reopened.event_cards("g-a", "trip-a"), ["c-a-day", "c-a-loc"])
            reopened.close()

    async def test_entity_and_legacy_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = LocalGraph(Path(tmp) / "graph")
            subject = node("g-a", "Subject", "本人")
            swim = node("g-a", "Value", "游泳")
            room = node("g-a", "Value", "五班")
            other_room = node("g-a", "Value", "六班")
            await graph.add_triplet(subject, edge(
                "g-a", "课程/爱好", "c-swim", subject, swim,
                event_id="term-1", entity_id="kid-a", occurred_at=3), swim)
            await graph.add_triplet(subject, edge(
                "g-a", "课程/班级", "c-room", subject, room,
                event_id="term-1", entity_id="kid-a", occurred_at=3), room)
            await graph.add_triplet(subject, edge(
                "g-a", "课程/班级", "c-other", subject, other_room,
                event_id="term-1", entity_id="kid-b", occurred_at=3), other_room)
            hop = await graph.search("游泳对应的班级是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in hop}, {"c-room"})
            legacy_s = node("g-a", "Subject", "本人")
            ball = node("g-a", "Value", "篮球")
            klass = node("g-a", "Value", "二班")
            await graph.add_triplet(legacy_s, edge("g-a", "周末/爱好", "c-ball", legacy_s, ball), ball)
            await graph.add_triplet(legacy_s, edge("g-a", "周末/班级", "c-klass", legacy_s, klass), klass)
            legacy = await graph.search("篮球对应的班级是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in legacy}, {"c-klass"})
            graph.close()

    async def test_reopen_old_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph"
            db = lbug.Database(str(path), buffer_pool_size=64 * 1024 * 1024, max_num_threads=2)
            conn = lbug.Connection(db)
            conn.execute(
                "CREATE NODE TABLE Subject(uuid STRING, name STRING, group_id STRING, PRIMARY KEY (uuid))"
            )
            conn.execute(
                "CREATE NODE TABLE Value(uuid STRING, name STRING, group_id STRING, PRIMARY KEY (uuid))"
            )
            conn.execute(
                "CREATE REL TABLE Fact(FROM Subject TO Value, "
                "name STRING, topic STRING, attr STRING, card_id STRING, group_id STRING)"
            )
            conn.execute(
                "CREATE (s:Subject {uuid: 's1', name: '本人', group_id: 'g-a'})"
            )
            conn.execute(
                "CREATE (v:Value {uuid: 'v1', name: '五班', group_id: 'g-a'})"
            )
            conn.execute(
                "MATCH (s:Subject {uuid: 's1'}), (v:Value {uuid: 'v1'}) "
                "CREATE (s)-[:Fact {name: '班级', topic: '', attr: '班级', "
                "card_id: 'c-old', group_id: 'g-a'}]->(v)"
            )
            conn.close()
            db.close()
            graph = LocalGraph(path)
            found = await graph.search("五班", group_ids=["g-a"])
            self.assertEqual([h["attributes"]["card_id"] for h in found], ["c-old"])
            subject = node("g-a", "Subject", "本人")
            lake = node("g-a", "Value", "湖边")
            await graph.add_triplet(subject, edge(
                "g-a", "露营/地点", "c-new", subject, lake,
                event_id="trip-a", entity_id="camp", occurred_at=8), lake)
            self.assertEqual(graph.event_cards("g-a", "trip-a"), ["c-new"])
            graph.close()


if __name__ == "__main__":
    unittest.main()
