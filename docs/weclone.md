# 微信私聊的 WeClone 清洗与语义筛选

微信原始导出使用 [Mini-Me 本地入口](../mini_me/semantic/__main__.py)。[通用导入](cleaning.md)继续处理 ChatGPT 和历史快照。旧版[表达线索](../mini_me/highlights.py)只保留给历史对照，微信主流程不读取旧入选清单，不按关键词或回答长度决定谁能进入模型。

## 处理边界

使用 [WeClone 1.0.6 源码](https://github.com/xming521/WeClone/tree/ccd32377db5142d039406e79ef4c871569d8574b) 的中文文本流程。来源是用户提供的 TXT 或含 TXT 的 ZIP。仅处理发言人明确的私聊，跳过群聊、功能会话。没有图片识别、语音转写、训练数据切分、自动训练或发布功能。

| 环节 | WeClone 做的事 | Mini-Me 做的事 |
| --- | --- | --- |
| 解析和隐私 | 原生 Chat CSV、中文 Presidio 检测、载入时的残留检查 | 核对原始条数和角色。A 级凭据切断上下文，B 级标识替换为占位符，C 级保留原话。合并后再检查一次跨气泡的字段。 |
| 回合与问答 | [消息合并与问答匹配](https://github.com/xming521/WeClone/blob/ccd32377db5142d039406e79ef4c871569d8574b/weclone/data/qa_generator.py) | 逐会话调用，保留原气泡及编号。剔除含本人答案的主动开场提示，逐轮检查问答相邻性、可读性和重复。 |
| 质量评分 | [官方评分提示词](https://github.com/xming521/WeClone/blob/ccd32377db5142d039406e79ef4c871569d8574b/weclone/prompts/clean_data.py)、[评分与阈值策略](https://github.com/xming521/WeClone/blob/ccd32377db5142d039406e79ef4c871569d8574b/weclone/data/clean/strategies.py)、保存和过滤 | 用只在本进程内生效的适配器把批量客户端接到离线 GPU 子进程。每个输入对照官方提示和编号，输出逐条校验。 |
| 语义核对 | 保留原始分数和原生通过清单 | 两个不同的提示分别判断回复的作用和有无具体依据。两轮都覆盖全部问答，低分的潜在漏选单列。 |
| 本人证据 | 沿用原生质量分流 | 对判断候选和潜在漏选再做一次只读本人本轮回复的检查。去掉前文后仍有依据的组单独列出。 |

合并时窗为 2 分钟，回复匹配时窗为 5 分钟，合并和会话的长度配置为 2,048 字符。连发气泡仍可还原。只连接同一段中连续的前文，语义提示最多带入此前两轮，每个历史发言取最后 160 个字符。评分只读取本轮问答。后续回复、第一次评分和其他分类结论都不传给复核提示。WeClone 的会话编号仅代表按时窗匹配的片段，同一事件可能跨多个片段。

## 运行环境

已验证的组合是 Windows、Python 3.12 的预处理环境和另一个 Python 3.11 CUDA 推理环境。WeClone 的预处理依赖和现有显卡环境分开安装，避免相互修改。直接依赖分别列在 [weclone.txt](../requirements/weclone.txt) 和 [inference.txt](../requirements/inference.txt)。修改 WeClone 修订时先验证配置、提示、消息结构与上下游编号。替换模型时要重新检查分词、聊天模板和合成对照样本。

在仓库根目录执行。安装步骤需要网络。提前在本机准备 [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) 的 safetensors 权重、分词器和配置文件。路径均为示例。

```powershell
$local = Join-Path (Split-Path -Parent $PWD.Path) 'private'
$src = Join-Path $local 'WeClone'
git clone https://github.com/xming521/WeClone.git $src
git -C $src checkout --detach ccd32377db5142d039406e79ef4c871569d8574b
uv venv --python 3.12 "$local/clean"
uv venv --python 3.11 "$local/gpu"
$clean = "$local/clean/Scripts/python.exe"
$gpu = "$local/gpu/Scripts/python.exe"
uv pip install --python $clean -r requirements/weclone.txt
uv pip install --python $clean "https://github.com/explosion/spacy-models/releases/download/zh_core_web_sm-3.8.0/zh_core_web_sm-3.8.0-py3-none-any.whl"
uv pip install --python $gpu torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python $gpu -r requirements/inference.txt
```

[实际入口](../mini_me/semantic/run.py)使用本地模型目录，关闭远程代码加载、联网拉取模型及追踪。WeClone 设置中选择批量客户端策略，运行时替换客户端，使用子进程管道传输。模型只预测预设候选中的一个 token。质量分是 1 至 5 的整数，编号和 JSON 结构由程序固定。语义标签用单个中文词。此方式不需要常驻服务或 vLLM。原版 CLI 的多模态和训练长度统计步骤未启用。

```powershell
$inputArgs = @('--source', $src, '--out', "$local/run-001", '--wechat', "$local/wechat.zip",
               '--wechat', "$local/extra.txt", '--gpu-python', $gpu, '--model', "$local/Qwen2.5-3B-Instruct")
& $clean -B -X utf8 -m mini_me.semantic @inputArgs --stage all
```

可用 `--stage prepare` 只完成问答，或用 `--stage score` 完成 WeClone 评分后停止。`--stage all` 包含最后的本人证据检查。如果已有完整 `results`，但还没有 `focus`，使用 `--stage focus` 补做最后一步。重复 `--wechat` 可追加不同原始文件。每次使用独立进程，单个目录串行写入。程序用文件哈希检查原始输入和候选，按模型文件、推理代码、完整提示、选项与编号复用推理缓存。中断后可重试。修改隐私或匹配代码、切换模型、改变数据来源，或要替换已完成的结果时使用新目录。

## 如何阅读结果

| 文件 | 含义 |
| --- | --- |
| `prepared/report.json`、`prepared/pairs.jsonl` | 各阶段计数、文件摘要、可追溯的真实问答和背景。一个样本可能含多条消息。 |
| `native/ratings.json`、`native/accepted.json` | WeClone 逐组评分和原生通过清单。原生编号从 0 开始，与 Mini-Me 编号相差 1。 |
| `results/assessment.jsonl` | 每组最终去向、分数、两轮语义标签、气泡和匿名来源，保留落选记录便于反查。 |
| `results/report.json` | 评分分布、分类、复核分流、保留数和摘要。所有条目的训练批准标记均为假。 |
| `focus/evidence.jsonl`、`focus/report.json` | 按原编号记录本人证据检查。只存编号、来源分组与判定，不重复复制正文。 |

默认 `accept_score=2`。分数为 2 的弱相关对话也会通过。用同一模型分两次作答会产生相关的误差，候选间归一化的权重不代表正确率。两轮都可能把日常反问识别为质疑，也会漏掉隐含取舍。需要结合本人原话检查代表性样本。

| 去向 | 条件 | 是否计入本轮保留量 |
| --- | --- | --- |
| `style` | 质量通过，两轮分别为日常表达、普通回应 | 是 |
| `judgment` | 质量通过，类别属于追问、解释、取舍、纠正、步骤或边界，另一次也判有判断依据 | 是，属于候选 |
| `uncertain` | 质量通过，但两轮对是否有判断依据意见不同 | 否 |
| `off_topic` | 质量通过，但有一轮认为脱节或无法判断 | 否 |
| `rescue` | 原生质量未过，两轮语义都提示有判断线索 | 否，单独留作漏选检查 |
| `low_quality` | 其余原生低分 | 否 |

[只看本人回复的检查](../mini_me/semantic/evidence.py)将判断候选和潜在漏选再次送给同一本地模型，不传入对方消息、历史、分数或分类提示。它会优先保留原文能直接指出原因、选择条件、核实对象或步骤关系的片段。结果是判断候选中的子集，不应加到保留总数里。失去前文会损失部分隐含信息，因此其余结果保留备查。潜在漏选即使通过这一步也不并入原生通过清单。

输出文件是本地明文，规则和命名实体识别会漏掉部分私人信息。输入、缓存、设置和输出都应留在仓库外。禁止将正文贴进日志、PR 或在线评审。代理执行只返回计数与状态。替换后的正文、语义标签和样本说明均不得当成本人新增的思考过程。

## 合成回归

```powershell
python -B -X utf8 -m unittest discover -s tests
$env:MINIME_WECLONE = $src
$env:USE_TORCH = '0'
& $clean -B -X utf8 -m unittest discover -s tests
```

普通测试只用标准库。显式指定源码时额外执行[原生集成测试](../tests/test_weclone_native.py)，使用合成对话和固定评分检查角色、脱敏、前文、主动开场与原生过滤。测试不加载真实聊天或启动训练。
