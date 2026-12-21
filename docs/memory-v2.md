# 记忆 V2 · 授权、审核和可重建索引

实验入口只使用合成资料。原 [V1 评测](memory-v1.md) 和聊天默认设置保留。无需显卡、权重或联网模型即可验证一条消息里的两个属性及整条来源的撤销。

```sh
python -m pip install jieba==0.42.1 "setuptools<81"
python -B -m mini_me.memory.demo
python -B -m unittest discover -s tests -p "test_memory*.py"
```

演示用固定提取结果模拟“我住在杭州，职业是教师”。审核前无生效资料，确认两张卡后可同时查询城市与职业，撤销来源后返回缺证。进程退出即清空演示库。

## 写入和查询

- 每位所有者独享一个 SQLite 库。调用方负责认证、隐私筛选、授权范围和来源唯一性。MemoryManager.propose 在调用抽取器前检查本人发言和显式授权。候选必须附有原文片段，值须出现在片段中。片段匹配不能判断语义真假。
- 审核者通过 review 接受或拒绝。修改已有属性需要指明当前生效的前一张卡。候选只留在进程内。revoke 按来源撤销并阻止相同来源重新录入，旧决定不会自动复活。撤销记录在新增的 withdrawn 表中。逻辑撤销不等于物理擦除。
- lookup 只接收已授权的主体、范围和整数日期。明确属性优先，其他问题用全文、可选向量和图谱候选的倒数排名融合。图中只取卡片编号，再与 SQLite 当前可见集合求交。冲突、撤销、过期和其他主体资料不能由图谱直接送入提示词。查询中途版本变化则放弃结果。图谱超时或异常时保留本地查询。
- V2 尚未接管聊天写入。用独立合成库验证，停用新入口即可回退。不要将已撤销的库交给不识别撤销表的写入程序。

## 可选集成

```python
from mini_me.memory.graphiti_index import GraphitiIndex
from mini_me.memory.langmem_extract import langmem_extractor
from mini_me.memory.manager import MemoryManager
from mini_me.memory.search import Search

async def experiment(store, configured_model, graph_client, fresh_namespace):
    graph = GraphitiIndex(graph_client, fresh_namespace)
    manager = MemoryManager(Search(store), graph=graph)
    try:
        pending = manager.propose("我住在杭州", source="synthetic-1", scope="sandbox",
                                  speaker="本人", day=1, authorized=True,
                                  extract=langmem_extractor(configured_model))
        for card, quote in pending:
            manager.review(card.id, approve=(card.key, card.value, quote) ==
                           ("城市", "杭州", "我住在杭州"))
        view = dict(scope="sandbox", subject="本人", day=1)
        await manager.project(**view)
        return await manager.lookup("居住地", **view)
    finally:
        manager.search.close()
```

[LangMem](https://github.com/langchain-ai/langmem) 只生成候选。调用方提供支持结构化工具调用的模型。示例里的固定答案仅适用于该合成测试。

在独立环境中执行以下命令检查两个 SDK 的衔接。测试使用合成模型响应和模拟数据库客户端，不发送私人资料。不要在 V8 环境里覆盖依赖。

```sh
python -m pip install -r requirements/memory-extract.txt -r requirements/memory-graph.txt jieba==0.42.1 "setuptools<81"
python -B -m unittest discover -s tests -p "test_langmem_extract.py" -v
```

[Graphiti](https://github.com/getzep/graphiti) 依赖见 [memory-graph.txt](../requirements/memory-graph.txt)。调用方初始化图数据库、索引、嵌入和模型客户端，并负责关闭。使用 add_triplet 写主体、属性和值，SDK 仍可调用模型消歧和嵌入。仅在服务及数据去向已获授权时启用。分组哈希不提供加密。

每个所有者、时间快照使用新的独立命名空间，投影失败丢弃该空间。SQLite 管理业务时间，图的创建时间只标记写入时刻。撤销不会物理清除外部图数据，使用者必须销毁旧快照并重建，当前仅限合成验证。尚未实现跨主体多跳推理。图谱测试使用模拟客户端，可在安装 SDK 后校验真实节点和边类型，不能替代真实数据库往返和召回质量测试。
