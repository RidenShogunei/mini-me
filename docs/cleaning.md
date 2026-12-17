# 本地对话清洗

清洗在本机读取对话，只生成待审候选、处理记录和汇总。审核通过、样本切分和模型训练属于[后续阶段](pipeline.md)。待审正文可能含个人信息，只在获准的本地环境中查看。不要把真实输入或输出放进仓库、PR、终端日志或在线评审服务。

## 运行

在仓库根目录使用 Python 3.11 或更高版本，只依赖标准库。下例假设输入位于仓库外，输出目录尚未创建。也可以只指定一种来源，同一来源允许重复指定。Windows PowerShell 示例使用 UTF-8 模式。

```powershell
python -B -X utf8 -m mini_me.clean --help
python -B -X utf8 -m mini_me.clean --wechat ../private/wechat.zip --chatgpt ../private/conversations.json --out ../private/clean-001
python -B -m unittest discover -s tests -v
```

| 输入 | 读取规则 |
| --- | --- |
| 微信 TXT 或包含 TXT 的 ZIP | 支持日期与发言人分行、时间和正文同行两种 UTF-8 导出。核对声明条数、时间顺序、本人标记及唯一对方。只接受用“我”明确标记本人的私聊。群聊、功能会话、系统消息和媒体不作为回答。 |
| 微信候选 JSONL 或根目录有 `candidates.jsonl` 的 ZIP | 要求打包方已核对发言人、会话和事件。每行应包含 `source=wechat`、`context_origin=preceding_peer_bubbles`、`conversation_id`、`event_id`、`reply_gap_min`、`context`、`target`。两侧为含连续正整数 `id` 与原文 `text` 的气泡数组。若有 `role`，必须分别为 `peer` 与 `self`。 |
| ChatGPT 会话 JSON | 单个对象或数组。沿 `mapping` 中 `current_node` 的父链恢复当时分支，只把用户原话设为目标。隐藏消息、工具输出、附件和无法读取的内容会中断上下文。旧版摘要 JSONL 只登记来源，并以 `summary_needs_source` 隔离。 |

微信原始导出默认合并同一人间隔不超过 2 分钟的消息，保留每个气泡，只配对紧邻且间隔不超过 5 分钟的回复。可用 `--merge-minutes` 和 `--reply-minutes` 调整。相隔超过 30 分钟生成新的时间分组，分组不能代替事件核对。已有候选包缺少逐条时间戳，只复核编号与回复间隔，以 `upstream_pairing` 标记。

ChatGPT 默认最多取前 6 条消息，可用 `--history` 修改。人工选定的历史片段可以在会话对象设 `"mini_me_current_only": true`，仅把当前节点的用户发言作为候选，其他回合只作背景。此时保留 `selected_history` 标记。`check_ai_influence` 提醒复核前文是否给过提示，去掉标点与空白后与 AI 有至少 7 个连续相同字符时额外标记 `prior_ai_overlap`。没有字面重合也可能受到前文影响。

## 隐私规则

[清洗程序](../mini_me/clean/pipeline.py)先检查解析、归属、时间窗、上下文和长度。通过这些检查后，分别拼接上文与本人回答，统一全半角等字符形式，去掉部分零宽字符，再匹配下表。任一侧命中，整组隔离，原始输入保持不变。规则不会替换词语后自动放行。

| 报告中的类别 | 当前匹配条件 |
| --- | --- |
| `contact_pattern` | HTTP 或 HTTPS 链接、`www.`、任意 `@`、以 `wxid_` 或 `wxid-` 标记的账号 |
| `number_pattern` | 至少 6 个数字，中间可有空白或短横线，也能跨同侧气泡匹配 |
| `local_path` | 盘符开头的路径，包含 `/home/` 或 `/Users/` 的路径 |
| `personal_keyword` | 电话、银行卡、身份证、住址、收件人、微信号 |
| `credential_keyword` | 验证码、校验码、密码、口令、密钥、私钥、access token、API key 等词，包括部分分隔符变体 |
| `credential_pattern` | `sk-` 后至少 8 个字母、数字、下划线或短横线，`-----BEGIN`、Bearer 后跟空白、password 后跟冒号或等号等格式 |

“怎么换密钥”会被隔离，即使里面没有真正的密钥。反过来，未标注的人名、地点、健康状况和能拼出身份的生活细节仍可能漏过。微信原始 TXT 另查长度超过一个字符的对方显示名。已经预筛的候选包可能还执行过更严格的联系人词表或主题过滤，直接导入原始文件不会复现这些上游筛选。

报告中的 `privacy_risk` 统计首先因隐私被隔离的组数。`privacy_hits` 按 `context` 或 `target` 和规则名称计数，每组的同侧同类只计一次，不保留实际匹配值。一个片段可以命中多类。更早因回复间隔等原因隔离的记录不再参与隐私统计。

## 查看结果

| 文件 | 内容 |
| --- | --- |
| `report.json` | 各来源数量、处理原因、隐私类别、输入和实现摘要、配置与产物校验值 |
| `audit.jsonl` | 每条候选的编号、输入序号、处理去向及首个原因，不含正文。整份会话解析失败时记一条失败记录。 |
| `review.jsonl` | 仅待审项。会话和事件使用散列编号，保留必要的上文、本人原话、气泡及风险提示。每条均为 `pending_review`。 |

无可用回答、群聊、功能会话、纯非文字内容和重复问答会排除。发言人不清、疑似引用或转发、前文缺失等风险会隔离。去重同时比较上下文和回答，允许不同问题得到相同短答。命令行默认关闭质量评分，报告中为 `scorer=off`。代码接口支持传入带版本号的本地评分函数，返回 1–5 分，低于阈值或返回无效分数会隔离。任何分数均不能自动批准入训。

程序拒绝向当前项目内写入结果。相同输入、代码、参数和产物校验值再次运行时复用原快照。若有变化，请换新的输出目录。保留输入与审阅记录，核对真实身份、第三方信息和来源授权后再决定如何使用。
