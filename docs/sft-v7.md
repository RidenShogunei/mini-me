# V7 混合模板数据与预检

后续已完成单轮训练，详见 [V7 与基座、V6 的同题对照](v7-evaluation.md)。

同一份数据已迁移到 Qwen3.5-4B，详见 [V8 本地训练和 325 题四组对照](v8-evaluation.md)。

在 [V6 多轮快照](multiturn.md) 上重选训练行，保留验证和测试分区。针对[完整适配器缺少思考标记](thinking-repair.md)的问题，新增带有可核对解题依据的合成数据。本次只构造和核验数据。

## 数据来源与边界

沿用 1,993 条训练候选。排除目标中带导出附件说明或微信链接占位符的记录。历史对话保留 ChatGPT 230 条、Codex 83 条。以这 313 条占 25% 计算总量，微信优先按稳定摘要抽取带前文的记录，不重复采样。共留出 1,113 条微信和 3 条历史训练候选，本轮不用，原始快照不变。

| 训练类型 | 条数 | 多轮 | 监督 token | 监督占比 |
| --- | ---: | ---: | ---: | ---: |
| 微信 | 564 | 564 | 8,673 | 30.94% |
| 历史对话 | 313 | 212 | 12,262 | 43.75% |
| 通用 Thinking | 250 | 75 | 5,694 | 20.32% |
| 多轮改判和事实边界 | 125 | 125 | 1,399 | 4.99% |
| 合计 | 1,252 | 976 | 28,028 | 100% |

[合成题](../mini_me/sft/exercises.py)由本地规则构造，涵盖 23 种短推理题型与 14 种条件变化或证据边界题型，包含同题型的数字、人物和情境变体。它们只进入训练集，使用独立来源前缀。解题依据是通用说明，不能用作个人经历或本人思维记录。题型有限，尤其要另外测自然对话中的推理迁移、复读和无依据陈述。

## 模板和核验

每行包含来源引用、实际前文及一个最终回复。个人回复及边界题走关闭 Thinking 的模板，空思考块只作为前缀。通用推理题使用 Qwen3 模板的 reasoning_content，标签从思考起始标记开始，含解题依据、结束标记、最终回复和一个 EOS。每行逐字解码核对，历史全部屏蔽。训练集 363,789 个输入 token（含目标），最长 1,688，窗口 2,048。9 条较早的对方发言沿用 V6 的标注摘录，最终回复均完整。监督占比描述标签数量，不能直接解释为梯度贡献。

[构造入口](../mini_me/sft/v7.py)核对已审核来源、事件与原始消息分区、基线清单、前文摘要和分词器。带前文的归一化输入无训练内重复或跨分区重复，归一化后至少 8 字符的最终回答没有在其他分区的前文或回答中完整出现。验证 242 条，测试 250 条，测试内部有两条输入与同分区其他输入归一化后相同，保留原分区。另与原 60 题的消息文本对比，归一化重合和现有三元组近似规则命中均为零。字面检查不能排除语义近似。未做逐条个人事实验证。

## 本地复现

使用 [SFT 环境](sft.md)，在仓库根目录执行。输出目录必须在仓库外且尚未存在。第二条命令从原始清洗结果和审核清单重新生成配比、标签与各分区，再逐项核验快照。默认仅预检。旧配比参数与 V7 互斥。

```powershell
$localData = '../Mini-Me-Local'
$sft = "$localData/sft"
$py = "$sft/.venv/Scripts/python.exe"
$common = @('--wechat', "$localData/weclone-run/run02",
  '--history', "$localData/conversation-history/run01/gpt138",
  '--history', "$localData/conversation-history/run01/codex",
  '--samples', "$sft/dataset-v1/samples", '--review', "$sft/dataset-v1/review.json",
  '--model', "$sft/Qwen3-4B", '--context', "$sft/context-v6/verified.jsonl")
$snapshot = "$sft/dataset-v7-replay"
& $py -B -X utf8 -m mini_me.sft.v7 @common --baseline "$sft/qlora-v6/run.json" --out $snapshot
& $py -B -X utf8 -m mini_me.sft.adapter @common --v7 $snapshot --out "$sft/preview-only-v7"
```

训练文件 SHA-256 为 `ffa932e93c6e117c2b84399bf7ec48fe5843fa4d3e6789e27275cd63ab890ed0`。训练批次（含标签）规范化摘要为 `1c37a2cce22ba77f63ead8ea2190e8b5bb80d4fc087a8f448ef6e18133e6db81`。预检能看到本地权重和 CUDA，未验证正式训练显存或模型效果。
