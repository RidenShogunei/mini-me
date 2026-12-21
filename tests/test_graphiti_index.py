import importlib.util
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mini_me.memory.graphiti_index import GraphitiIndex
from mini_me.memory.store import Card


def _card(**kw):
    base = dict(id="c1", source="s", scope="home", key="座位", value="5排", subject="本人")
    base.update(kw)
    return Card(**base)


class _Client:
    def __init__(self):
        self.triplets = []
        self.fail = None

    async def add_triplet(self, source, edge, target):
        if self.fail:
            raise self.fail
        self.triplets.append((source, edge, target))
        return SimpleNamespace(edges=[edge])

    async def search(self, question, group_ids=None):
        self.groups = group_ids
        if self.fail:
            raise self.fail
        return list(self.hits)


class GraphitiIndexTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_partition_dedup(self):
        await self.idx.index(_card())
        await self.idx.index(_card(id="c2", key="排", value="6排"))
        other = GraphitiIndex(self.client, "ns")
        self.assertEqual(self.idx.group_id("home", "本人"), other.group_id("home", "本人"))
        self.assertNotEqual(self.idx.group_id("home", "本人"), self.idx.group_id("work", "本人"))
        a, b = self.client.triplets
        self.assertEqual(a[0].uuid, b[0].uuid)
        self.assertNotEqual(a[1].uuid, b[1].uuid)
        self.assertEqual(a[1].attributes["card_id"], "c1")
        self.assertIsNotNone(a[1].created_at.tzinfo)
        self.assertEqual(a[1].group_id, a[0].group_id)
        group = a[1].group_id
        self.client.hits = [
            SimpleNamespace(group_id=group, attributes={"card_id": "c1"}),
            SimpleNamespace(group_id=group, attributes={"card_id": "c1"}),
            SimpleNamespace(group_id="other", attributes={"card_id": "c9"}),
            SimpleNamespace(group_id=group, attributes={}),
            SimpleNamespace(group_id=group, attributes={"card_id": ""}),
            {"group_id": group, "attributes": {"card_id": "c2"}},
            "bad",
        ]
        self.assertEqual(await self.idx.candidates("座位", scope="home", subject="本人"), ["c1", "c2"])
        self.assertEqual(self.client.groups, [group])

    async def test_projection_lost_reference(self):
        async def merged(*args):
            return SimpleNamespace(edges=[])
        self.client.add_triplet = merged
        with self.assertRaises(ValueError):
            await self.idx.index(_card())

    async def test_errors(self):
        self.client.fail = RuntimeError("down")
        with self.assertRaises(RuntimeError):
            await self.idx.index(_card())
        with self.assertRaises(RuntimeError):
            await self.idx.candidates("q", scope="home", subject="本人")
