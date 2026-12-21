import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if importlib.util.find_spec("real_ladybug"):
    from mini_me.memory.local_graph import LocalGraph
else:
    LocalGraph = None


def node(group, role, name):
    return SimpleNamespace(uuid=f"{group}|{role}|{name}", name=name, group_id=group, labels=[role])


def edge(group, key, card_id, source, target):
    return SimpleNamespace(
        uuid=card_id, name=key, fact=key, group_id=group,
        source_node_uuid=source.uuid, target_node_uuid=target.uuid,
        attributes={"card_id": card_id},
    )


@unittest.skipUnless(LocalGraph, "real_ladybug optional")
class LocalGraphTest(unittest.IsolatedAsyncioTestCase):
    async def test_disk_partition_repeat_hop_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph"
            graph = LocalGraph(path)
            subject = node("g-a", "Subject", "本人")
            swim = node("g-a", "Value", "游泳")
            room = node("g-a", "Value", "五班")
            other = node("g-b", "Subject", "本人")
            ball = node("g-b", "Value", "篮球")
            e1 = edge("g-a", "课程/爱好", "c-swim", subject, swim)
            e2 = edge("g-a", "课程/班级", "c-room", subject, room)
            e3 = edge("g-b", "爱好", "c-ball", other, ball)
            saved = await graph.add_triplet(subject, e1, swim)
            await graph.add_triplet(subject, e2, room)
            await graph.add_triplet(subject, e2, room)
            await graph.add_triplet(other, e3, ball)
            self.assertEqual(await graph.search("在游泳池的班级", group_ids=["g-a"]), [])
            for key, value in [("周末/爱好", "游泳池"), ("周末/班级", "二班")]:
                target = node("g-a", "Value", value)
                await graph.add_triplet(subject, edge("g-a", key, key, subject, target), target)
            longer = await graph.search("游泳池对应的班级是什么", group_ids=["g-a"])
            self.assertEqual([hit["attributes"]["card_id"] for hit in longer], ["周末/班级"])
            self.assertEqual(saved.edges[0].attributes["card_id"], "c-swim")
            rows = graph._all(
                "MATCH ()-[f:Fact {card_id: $cid}]->() RETURN f.card_id", {"cid": "c-room"}
            )
            self.assertEqual(len(rows), 1)
            hop = await graph.search("游泳对应的班级是什么", group_ids=["g-a"])
            self.assertEqual({h["attributes"]["card_id"] for h in hop}, {"c-room"})
            self.assertTrue(all(h["group_id"] == "g-a" for h in hop))
            self.assertEqual(await graph.search("今天天气如何", group_ids=["g-a"]), [])
            self.assertEqual(await graph.search("你的班级", group_ids=["g-a"]), [])
            only_b = await graph.search("篮球", group_ids=["g-b"])
            self.assertEqual([h["attributes"]["card_id"] for h in only_b], ["c-ball"])
            self.assertEqual(await graph.search("游泳", group_ids=["g-b"]), [])
            graph.close()
            reopened = LocalGraph(path)
            again = await reopened.search("五班", group_ids=["g-a"])
            self.assertEqual([h["attributes"]["card_id"] for h in again], ["c-room"])
            reopened.clear()
            self.assertEqual(await reopened.search("五班", group_ids=["g-a"]), [])
            self.assertEqual(reopened._all("MATCH (n) RETURN n", {}), [])
            reopened.close()


if __name__ == "__main__":
    unittest.main()
