# 记忆 V2 · 授权、审核和可重建索引

命令行演示与评测只使用合成资料。原 [V1 评测](memory-v1.md) 和聊天默认设置保留。无需显卡、权重或联网模型即可验证一条消息里的两个属性及整条来源的撤销。

```sh
python -m pip install jieba==0.42.1 "setuptools<81"
python -B -m mini_me.memory.demo
python -B -m unittest discover -s tests -p "test_memory*.py"
```

演示用固定提取结果模拟“我住在杭州，职业是教师”。审核前无生效资料，确认两张卡后可同时查询城市与职业，撤销来源后返回缺证。进程退出即清空演示库。

## 本地聊天工作台

默认关闭。仅在可信的单用户机器上使用。服务只监听回环地址，校验 Host 与 POST Origin，没有账号登录，本机其他进程仍可访问。不要做端口转发。使用仓库外、只有本人能读取的专用目录，不要让两个服务共享同一目录。SQLite 明文存储，撤销仅令资料失效。安装前请区分聊天和训练环境。

在独立 Python 环境中可以先试用记忆管理和预览，不需要下载模型或显卡。以下示例用 PowerShell。

```powershell
python -m pip install jieba==0.42.1 "setuptools<81" -r requirements/memory-graph.txt
python -B -m mini_me.demo --memory-dir "$HOME/Mini-Me-Local/personal" --graph --open
```

1. 展开「本地记忆」，填入属性名和内容并保存。分别保存“露营/地点 → 青石湖”“露营/装备 → 天幕”“比赛/装备 → 球鞋”。预览“在青石湖带什么装备”，应只返回天幕。修改或撤销后重新预览。撤销露营装备不能改答球鞋。
2. 关闭服务重开，已确认的记录从 SQLite 恢复。省略 `--graph` 可使用全文检索。启用图谱时由 Graphiti 的 EntityNode 和 EntityEdge 构造关系，本地适配器将其写入 LadybugDB，通过 Cypher 从地点值沿主体找到同一主题的装备。只匹配显式属性、值和主题，不做模型消歧。图仅驻留内存，首次查询、日期变化或写入后从当前可见记录重建。模型和图数据库均不接收整份聊天历史。
3. 可另装下方提取依赖并追加 `--extract-model <本机模型名>`。需先在 127.0.0.1:11434/v1 配置支持工具调用的可信本地模型。只对点击提取的单行自述生成候选。核对原文，点击填入再保存。提取服务可能有自己的日志和联网设置，请在使用前检查。未配置时只开放手工录入。
4. 用具备 V8 权重和推理依赖的环境启动后，单独勾选「查本人记忆」。该轮仅使用当前问题及至多三张本人卡，缺证或冲突直接提示确认。记忆轮次不进入普通聊天前文。修改和撤销清空当前标签页的 V8 聊天记录，其他标签页的既有显示不会自动抹去。旧版双击启动不启用个人记忆。

本人查询请用“我”“你”“本人”开头，或输入完整属性名。地点问句请用“在青石湖带什么装备”“我在青石湖的装备”这样的格式，写全已保存的地点。找不到完整地点时不会按相似地名查询。工作台不支持第三方查询。规则只做保守筛选，不能理解所有自然语言指代。多个活动同名或同时出现时请分开提问。

## 写入和查询

- 每位所有者独享一个 SQLite 库。调用方负责认证、隐私筛选、授权范围和来源唯一性。MemoryManager.propose 在调用抽取器前检查本人发言和显式授权。候选必须附有原文片段，值须出现在片段中。片段匹配不能判断语义真假。
- 审核者通过 review 接受或拒绝。修改已有属性需要指明当前生效的前一张卡。V3 起通过管理器提交的候选进入持久化待审表，详见 [V3 说明](memory-v3.md)。revoke 按来源撤销并阻止相同来源重新录入，旧决定不会自动复活。撤销记录在新增的 withdrawn 表中。逻辑撤销不等于物理擦除。
- lookup 只接收已授权的主体、范围和整数日期。明确属性优先，其他问题用全文、可选向量和图谱候选的倒数排名融合。图中只取卡片编号，再与 SQLite 当前可见集合求交。冲突、撤销、过期和其他主体资料不能由图谱直接送入提示词。查询中途版本变化则放弃结果。图谱超时或异常时保留本地查询。
- 不自动学习对话。去掉记忆启动参数并重启服务即可回退。不要将已撤销的库交给不识别撤销表的写入程序。

## 检索对照

运行 `python -B -m mini_me.memory.graph_benchmark`。对同一批 60 个合成问题，分主体和日期构建临时磁盘图。比较预热后的全文查询和加图索引后的查询，计时不含建图与回答。两组均完整覆盖 41/48 道可答题，缺证时有 5/12 道返回资料，3 个冲突均识别。未观察到通用增益，图默认关闭。另用真实数据库测试显式主题关系、重开与清空。旧题没有显式主题分隔符，无法证明图谱能提升自然语言回答。

## 其他 Graphiti 客户端的可选集成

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

每个所有者、时间快照使用新的独立命名空间，投影失败丢弃该空间。SQLite 管理业务时间，图的创建时间只标记写入时刻。以下限制只针对自行提供的外部客户端。撤销不会物理清除外部图数据，使用者必须销毁旧快照并重建，当前仅限合成验证。尚未实现跨主体多跳推理。图谱测试使用模拟客户端，可在安装 SDK 后校验真实节点和边类型，不能替代真实数据库往返和召回质量测试。
