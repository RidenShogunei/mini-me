import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mini_me.memory.graphiti_index import GraphitiIndex
from mini_me.memory.langmem_extract import langmem_extractor
from mini_me.memory.manager import Claim, MemoryManager
from mini_me.memory.search import Search
from mini_me.memory.store import Store


@unittest.skipUnless(importlib.util.find_spec("langmem"), "optional LangMem SDK")
class LangMemTests(unittest.IsolatedAsyncioTestCase):
    def extractor(self):
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        class OfflineModel(BaseChatModel):
            @property
            def _llm_type(self):
                return "synthetic"

            def bind_tools(self, tools, **kwargs):
                return self

            def _generate(self, messages, **kwargs):
                call = dict(name="Statement", id="synthetic",
                            args=dict(key="城市", value="杭州", quote="我住在杭州"))
                reply = AIMessage(content="", tool_calls=[call])
                return ChatResult(generations=[ChatGeneration(message=reply)])

        return langmem_extractor(OfflineModel())

    def test_structured_response(self):
        extract = self.extractor()
        self.assertEqual(extract("我住在杭州"), [Claim("城市", "杭州", "我住在杭州")])

    @unittest.skipUnless(importlib.util.find_spec("graphiti_core")
                         and importlib.util.find_spec("jieba"), "optional projection SDK")
    async def test_review_to_graph_and_revoke(self):
        from graphiti_core import Graphiti

        client = AsyncMock(spec=Graphiti)

        async def save(source_node, edge, target_node):
            client.search.return_value = [edge]
            return SimpleNamespace(edges=[edge])

        client.add_triplet.side_effect = save
        store = Store(":memory:")
        self.addCleanup(store.close)
        manager = MemoryManager(Search(store), graph=GraphitiIndex(client, "synthetic"))
        self.addCleanup(manager.search.close)
        view = dict(scope="home", subject="本人", day=1)
        proposals = manager.propose("我住在杭州", source="s", scope="home", day=1,
                                    speaker="本人", authorized=True, extract=self.extractor())
        self.assertEqual(await manager.project(**view), 0)
        card = manager.review(proposals[0][0].id, approve=True)
        self.assertEqual(await manager.project(**view), 1)
        self.assertEqual((await manager.lookup("居住地", **view)).cards, (card,))
        manager.revoke("s")
        self.assertFalse((await manager.lookup("居住地", **view)).cards)
        self.assertEqual(client.search.await_count, 2)
