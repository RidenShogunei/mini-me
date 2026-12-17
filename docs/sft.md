# 本地 SFT 管线

[样本构造入口](../mini_me/sft/samples.py)消费微信语义筛选结果和 ChatGPT 原话清洗快照。外部数据均为本地明文，包括 token 序列。原文、审阅清单、样本、测试答案及权重都留在仓库外。

## 批量构造首版混合数据

使用 [批量准入与配比](../mini_me/sft/curate.py) 对接 WeClone、ChatGPT 和 Codex。对一般的导入或已有审核清单，仍可使用下方的通用构造方式。只在已经获准用这些来源构造本地数据集时运行批量入口。它会生成单独的构造审核清单，不会修改原始授权字段或执行训练。

```powershell
$inputs = @('--wechat','../private/weclone-run','--history','../private/gpt/results','--history','../private/codex/results')
$data = '../private/mixed-v1'
python -B -X utf8 -m mini_me.sft.curate @inputs --staging ../private/history --out $data
& $py -B -X utf8 -m mini_me.sft preflight @inputs --review "$data/review.json" --samples "$data/samples" --tokenizer $tok --limit 2048
```

`$py` 和 `$tok` 使用下文的离线环境与分词器。`--staging` 指向[历史对话分片](history.md)目录。每份历史评分目录旁保留 `prepared` 或 `masked-评分目录名`，用于核对脱敏前后的来源和消息顺序。同一来源只能指定一次。请勿再叠加旧的 ChatGPT 摘选文件。

- [来源校验](../mini_me/sft/evidence.py)核对清洗前后记录与摘要。微信判断需有本人证据，风格需为已通过的日常表达。历史发言需三次判断支持，具有完整的上一轮 AI 回复且无附件等附加标记。排除待学习答案中的脱敏占位符、复述、疑似标识符、模板标记和明显的引用片段。
- [去重与关联](../mini_me/sft/overlap.py)只标准化比较副本。相同回答只留一份，优先保留判断样本。长度至少 12、含至少 6 个不同连续三字符片段的文本，用片段集合的 Dice 相似度查近重复，阈值 0.90。重复问题、引用较长答案的输入、同一会话及其分支一并分组。不同措辞转述同一件事仍可能漏检。
- 按条数以判断 60%、风格 40% 为目标。保留合格的判断样本，风格按答复长度分层，在层内优先保留高分项，不重复抽样。按来源和类别的数量在固定种子范围内选择接近 8∶1∶1 的整组划分，分区前不使用任何模型评测结果。
- `review.json` 中的 `approved` 表示本次自动核验通过，范围为构造和预检。样本文件仅含对话。来源、类别与分组保存在审核清单及独立索引中。重建须沿用清单中的种子。实际训练仍需独立指令。

## 样本构造

用 Python 3.11 以上版本在项目根目录运行。路径为示例。可以只传一种数据源。先查清洗文件的摘要、可审核数量和暂缓原因。此命令不导出样本。

```powershell
$inputs = @('--wechat','../private/weclone-run','--chatgpt','../private/clean')
python -B -X utf8 -m mini_me.sft audit @inputs
```

- 微信只读取 `results/assessment.jsonl` 中原生评分通过、两轮一致的日常表达和判断候选。连接词、评分和后续证据都不会成为训练目标。只取当前问答，前几轮没有随本轮自动获得使用许可。
- ChatGPT 只取 `review.jsonl` 中源自真实会话的本人回复，不重复导入旧版混合清单里的微信。按时间映射到对话角色，AI 发言在 user 位置，本人的历史发言在 assistant 位置，只有最后的本人回复是监督目标。
- 没有明确批准的记录不会进入构造。清洗分数、分类和优先级只用于辅助审核。汇总 `approved=0` 表示只查了上游候选，没有加载审核清单。表述相同的复述、空回答、可疑凭据和模板控制标记在本阶段单列。

单独保存审核清单，`sources` 必须逐项匹配 audit 返回的摘要。下例使用合成编号。每项批准涵盖这条输入的完整上下文、发言归属、隐私风险和输出内容。同一事件的跨来源片段及其改写使用同一个匿名 `group`。没有记录、`pending`、`rejected` 和 `revoked` 均不入选。变更审核决定后重建快照。

```json
{
  "schema": "mini-me.review.v1",
  "sources": {"wechat": "<微信文件摘要>", "chatgpt": "<ChatGPT 文件摘要>"},
  "decisions": [
    {"ref": "wechat:1", "status": "approved", "group": "event-a"},
    {"ref": "chatgpt:demo", "status": "approved", "group": "event-a"},
    {"ref": "wechat:2", "status": "revoked"}
  ]
}
```

```powershell
python -B -X utf8 -m mini_me.sft build @inputs --review ../private/review.json --out ../private/samples-001
```

原始事件、审核事件组、共用消息编号或相同标准化题干形成关联组。先合并关联，再删除完全重复的问答。按组使用固定种子分配，约八成训练、一成验证、一成测试。至少需要三个独立组。比例按组计算，样本数会有偏差。上游未提供完整时间戳，当前支持事件隔离，不能据此声称已通过未来时间段盲测。审核未关联、文字也不相同的跨来源同一事件可能漏检。不同快照要重新核对留出组。

`train.jsonl`、`validation.jsonl` 和 `test.jsonl` 使用 [TRL 对话式 prompt/completion 格式](https://huggingface.co/docs/trl/en/sft_trainer)。每条 completion 只有一个本人回复，连续气泡用换行保留。`index.jsonl` 单独保存来源、组别和摘要，`manifest.json` 记录构造版本、输入和产物校验值。输出目录必须是仓库外的新路径，失败不覆盖已有快照。

## 长度与监督区域

用独立的 Python 3.11 环境安装[分词器依赖](../requirements/preflight.txt)。示例使用 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 的本地 tokenizer.json、tokenizer_config.json 与 config.json。模型仓库修订为 `1cfa9a7208912126459214e8b04321603b3df60c`。预检不读取模型权重。

```powershell
uv venv --python 3.11 ../private/sft-env
$py = '../private/sft-env/Scripts/python.exe'
uv pip install --python $py -r requirements/preflight.txt
$tok = '../private/Qwen3-4B-tokenizer'
& $py -B -X utf8 -m mini_me.sft measure @inputs --tokenizer $tok --limit 2048
& $py -B -X utf8 -m mini_me.sft preflight @inputs --review ../private/review.json --samples ../private/samples-001 --tokenizer $tok --limit 2048
```

`measure` 仅在内存统计候选长度，不构造标签、不保存正文。`preflight` 从当前审核决定和原始清洗快照重算分区，再逐条校验样本、索引与摘要。审核撤回、内容被改写或文件错配会中止。仅将训练和验证分区返回给训练入口，测试集内容不交给训练器。

[预检实现](../mini_me/sft/preflight.py) 使用 [Transformers 聊天模板](https://huggingface.co/docs/transformers/en/chat_templating)，关闭 Qwen3 思考模式，按完整题干与完整对话的真实 token 边界设置标签。历史本人回答、AI 消息、对方发言、模板空思考段和角色标记全部置为 `-100`。有效标签必须能逐字解码为本人最后一轮回复加一个 EOS。超长样本直接报错，不静默切掉正文。增加长度上限后需重新评估资源，长度通过不能证明显存足够。

```powershell
$env:MINIME_TOKENIZER = $tok
& $py -B -X utf8 -m unittest discover -s tests -p test_sft_preflight.py
```

## 留出集成对比较

[本地对比入口](../mini_me/sft/compare.py)仅加载保存好的适配器和同一份 NF4 量化基座。复核输入快照、训练清单、完整基座、分词器及适配器摘要，依次禁用和启用 LoRA。训练后单独执行以下命令。沿用构造时的 `$inputs`、`$data` 和离线环境。

```powershell
& $py -B -X utf8 -m mini_me.sft.compare @inputs --review "$data/review.json" --samples "$data/samples" --model $base --adapter $adapter --out ../private/evaluation --limit 2048 --max-new-tokens 192 --probe
```

对两种状态使用完全相同的无思考模板、题干、分批和贪心解码。生成前单独构造提示并核对与监督前缀一致，生成输入没有目标回答。不给模型额外的个人画像、检索内容或参考示例。生成达到上限时单独标记。每批在仓库外缓存，生效配置及输入标识相同时可以续跑。

[汇总](../mini_me/sft/heldout.py)按样本类型和来源分别计算下列指标。原话和两次生成结果保存在本机的 `pairs.json`，分项统计见 `summary.json`。

- 逐 token 计算原话的负对数似然和困惑度，同时给出含结束标记与只看正文两种结果。数值下降表示模型给实际用词分配了更高的概率。
- 将原回答放到同来源、同类别、来自不同事件且长度最接近的另一条输入后，检查原始上文是否比替换上文更能预测原话正文。对照输入允许复用，无法配对的项目单列计数。
- 自由回答与原话做字符级最长公共子序列 F1 比较，先统一字符宽度、大小写和空白。配合回答长度中位数、输出多样性、空回复和截断次数解读。字面重合不能直接衡量观点是否正确。
- `--probe` 额外运行[合成长上下文检查](../mini_me/sft/context_probe.py)。八对相反的开头约束，后接中性材料和相同选择题。只比较首个输出位置的 A、B 分数，记录每对是否两次都选对及显存峰值。结果仅衡量该任务下的条件利用，不能推断真实多轮对话的可靠长度。

## 独立适配器入口

对于单条 Qwen3 样本，保留全长输入与注意力，只在预测本人首字所需的前一个位置及后续位置计算词表分数。标签同步保留移位所需的位置。批量补齐时沿用完整标签和掩码。合成测试核对两种路径的损失一致性。运行时检查可训练参数只属于 LoRA，并记录优化步、训练与验证损失、峰值显存及适配器校验值。出现非有限损失或缺少验证记录时不发布适配器。

[训练入口](../mini_me/sft/adapter.py)使用 Transformers Trainer 和 [PEFT 的 QLoRA 方法](https://huggingface.co/docs/peft/en/developer_guides/quantization)。在独立环境中先安装适用于本机的 CUDA 版 PyTorch，再安装 [SFT 依赖](../requirements/sft.txt)。以下是 Windows 和 CUDA 12.6 的配置示例。所有测试只使用合成消息。

```powershell
uv pip install --python $py torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python $py -r requirements/sft.txt
$env:MINIME_TOKENIZER = $tok
$env:MINIME_SFT_SMOKE = '1'
$env:MINIME_QLORA_SMOKE = '1'
& $py -B -X utf8 -m unittest discover -s tests -p 'test_sft*.py'
```

最后一项测试在临时目录内生成单层随机 Qwen3 的 safetensors，量化并挂载 LoRA，使用无梯度前向传播检查损失，再比对全部参数。CPU 测试验证合成快照和标签补齐。没有 CUDA 时只设置前两个变量。两项测试都阻止调用训练方法。微型模型的内存用量不能推算真实 4B 基座的显存峰值。

以下命令仅查看预检结果与设备信息。将 `--model` 指向包含相同分词器的本地基座目录。只有分词器文件也可预览，资源报告会显示没有权重。

```powershell
& $py -B -X utf8 -m mini_me.sft.adapter @inputs --review ../private/review.json --samples ../private/samples-001 --model $tok --out ../private/adapter-001
```

仅在另行明确要求训练后，才给这个独立入口添加 `--execute` 并指定本地完整基座。启动前重新校验来源、审核决定、数据分区和监督区域。预设为 NF4 双重量化、全线性层 LoRA、秩 8、alpha 16、dropout 0.05、学习率 0.0001、单卡批量 1、梯度累积 8、1 个 epoch。可选的配比参数、学习率及评估方式见[第一轮 SFT 对照](sft-v1.md)。模型不自动上传，不加载测试集参与优化，不替换已有适配器。训练完成后仅发布本地适配器、分词器和运行记录。
