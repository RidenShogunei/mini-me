# Memory V4.0 · Hindsight 与 V8

## 启动和使用

在已配置的 Windows 工作区，双击仓库旁边的 `Start-Mini-Me-V40.cmd`，或在配置了 V8 的 Python 环境中运行 `python -B -m mini_me.memory.start_v4`。打开 [工作台](http://127.0.0.1:8804/chat) 和 [Hindsight 管理台](http://127.0.0.1:9994/)。旧版可继续使用 [V3.6](memory-v36.md) 的独立库和端口。

1. 展开「V4.0 · Hindsight 个人记忆」。确认提取与核验模型、接收地址。输入已获授权的长文本或语音识别后的文字，点击「提取并待审」。上限为 10 万字符，实测到 2 万字符。没有接入麦克风或语音识别服务。
2. **提取前就要确认是否允许外发原文**。默认 MiniMax-M3 会收到原文，Hindsight 保存在本机的数据库包含原文和全部候选。勾选希望参与聊天的事实，再点「仅批准勾选项」。重新保存会替换这一来源的批准列表。取消勾选再保存可以停用某条事实。
3. 可以单独预览检索。聊天选 V8 和「查本人记忆」，每次使用当前问题。勾选记忆模式后，发送前会询问本轮是否允许将问题、已批准候选和 V8 原答发给选证与核验模型。未启用记忆时仍走原来本地聊天流程。
4. 删除来源时先停止使用，再通过 Hindsight 删除文档。中途断开可刷新来源核对状态。删除本机来源不会撤回已经发出的请求。外部直连管理台绕过 Mini-Me 的审核和授权界面，可以看到尚未批准的内容，也可能直接触发付费操作。不要把管理台当成受审核限制的用户界面。

## 组件和数据

[Compose 配置](../compose.hindsight.yaml) 固定官方 Hindsight 1.3.3 的 Linux amd64 镜像摘要。它同时提供管理台、HTTP API、内嵌 PostgreSQL 和向量索引。数据库位于名为 `mini-me-v40_memory` 的 Docker 卷。只绑定本机端口 8894 和 9994，默认没有额外的管理台登录保护，仅适合可信的单用户电脑。不要公开这些端口。Docker 管理员能访问容器的环境变量。不要复制完整容器配置、日志或数据库到仓库。停服务用 `docker compose -f compose.hindsight.yaml stop`（同一套环境变量）或 Docker Desktop，保留数据卷。

[接入层](../mini_me/memory/hindsight.py) 使用 Hindsight 原生 REST 接口，对文档执行 retain、查询候选和 recall，使用本地 CPU 上的 BGE-M3 与 hs-rerank-1。此次使用内嵌数据库自带的文本搜索，未安装 PGroonga。默认关闭后台自动汇总、启动模型验证和额外的模型重试，避免意外消耗额度。未验证长期自动归纳的效果。

工作台在仓库外的 `memory-v4/approvals` 保存来源 ID、事实 ID、文本摘要与修订号。仅批准内容进入外部选证，批准前 Hindsight 本身仍持有材料。先由 Hindsight 取回候选，再过滤审批，所以未批准内容较多时可能挤掉已批准记录。每次最多传 16 个候选并选择至多 3 条。V8 的证据窗口沿用 512 tokens。模型选错证据时，核验也可能判断错误。

[核验模块](../mini_me/memory/semantic.py) 按证据判断 supported、unsupported、contradicted 或 incomplete。只有支持原答才逐字保留。其余情况展示记录及原因。未生成时直接展示证据。没有修改或重新训练 V8。

## 模型配置

外部配置文件默认在仓库同级的 `Mini-Me-Local/memory-v4/settings.local.json`。两个角色可以使用不同的模型。只填写密钥环境变量名，绝不要在这里填写密钥本身。修改后停掉原工作台并重新启动，以同步更新 Compose 和聊天服务。

```json
{
  "retain": {
    "provider": "minimax",
    "url": "https://api.minimax.cn/v1",
    "model": "MiniMax-M3",
    "key_env": "MINIMAX_API_KEY"
  },
  "chat": {
    "url": "https://api.minimax.cn/v1",
    "model": "MiniMax-M3",
    "key_env": "MINIMAX_API_KEY"
  }
}
```

- `retain` 由容器调用，负责长文提取。模型服务类型参见 [Hindsight 配置](https://hindsight.ai/oss/developer/configuration)。如需本地 Ollama，可在 Docker Desktop 可达时采用 `ollama` 和 `http://host.docker.internal:11434/v1`，不传云端密钥。
- `chat` 由本机调用，供选证和核验共同使用。兼容 Chat Completions 接口。本机 Ollama 可用 `http://127.0.0.1:11434/v1` 并省略 `key_env`。其他服务使用 HTTPS 和各自的密钥。跨供应商和纯本地组合本轮未实测。V4.0 不自动调度本机 35B 与 V8 的显存切换。
- 默认选证一次，V8 成功生成后语义核验一次。空库不会调用模型，只有检索预览时无需核验。提取按 Hindsight 分块，配置块大小为 24000，较长输入可能产生多次请求。次数和计费最终以服务商记录为准。
- 迁移到新机器时，将 [BGE-M3](https://huggingface.co/BAAI/bge-m3) 与 [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1) 的完整本地 Transformers 模型分别置于配置文件旁的 `bge-m3`、`hs-rerank-1`。模型只读挂载。保留原有 V8 环境，安装 Docker Compose v2 或更高版本。启动器默认使用固定摘要，也可以用 `MINIME_HS_IMAGE` 指定已核验的本地镜像标签。

## 合成验证

[输入构造和预设目标](../mini_me/memory/long_cases.py) 使用重复环境描写包围稀疏的个人事实。以目标词为审核条件，只批准值中包含目标词的候选，重开审核文件后检索。正例要求只返回一条带目标词的记录，另有各 2 个缺证问题。V3.6 拒绝整段输入后人工按句切为每段不超过 1400 字。V4.0 整段提交，以真实 Hindsight 的结果批量选证。未使用真实私人记录。

| 范围 | V3.6 | V4.0 |
| --- | --- | --- |
| 3600 字目标词提取及应答命中 | 4/4，4/4 | 4/4，4/4 |
| 20000 字目标词提取及应答命中 | 8/8，6/8 | 8/8，8/8 |
| 无依据时未选取事实 | 4/4 | 4/4 |
| 历史 28 题同一批 V8 原答保留 | 1/28 | 20/28 |

同一批原答包含一次生成失败。V4.0 用 M3 批量核验，复查发现至少两条误放。单独验证过一次 2 万字测试库的真实 HTTP 聊天、V8 推理、逐题模型核验和原话保留。批处理与单题模式的判断可能不同。测试同时改变了提取模型、分段和检索方式，不能单独归因于框架。合成材料未覆盖长时间自然对话和真实语音识别噪音。运行 `python -B -m unittest discover -s tests` 仅执行离线测试，不触发付费调用。
