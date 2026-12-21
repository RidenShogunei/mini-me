"""Offline synthetic walkthrough of reviewed memory. No real conversations or weights."""
import asyncio

from .manager import Claim, MemoryManager
from .search import Search
from .store import Store


async def main():
    store = Store(":memory:")
    manager = MemoryManager(Search(store))
    partition = dict(scope="sandbox", subject="本人", day=1)
    try:
        text = "我住在杭州，职业是教师。"
        # Fixed synthetic extraction isolates the review and retrieval steps.
        proposals = manager.propose(
            text, source="demo", scope="sandbox", speaker="本人", day=1, authorized=True,
            extract=lambda _: [Claim("城市", "杭州", "我住在杭州"),
                               Claim("职业", "教师", "职业是教师")])
        question = "你的城市和职业是什么？"
        print("待核对", len(proposals))
        for card, quote in proposals:
            print("审核合成资料", quote)
            manager.review(card.id, approve=True)
        packet = await manager.lookup(question, **partition)
        print("已核实", [card.text() for card in packet.cards])
        manager.revoke("demo")
        print("撤销后", (await manager.lookup(question, **partition)).guard(""))
    finally:
        manager.search.close()
        store.close()


if __name__ == "__main__":
    asyncio.run(main())
