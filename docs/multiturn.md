# 多轮 SFT 对照与本地推理

## 一键启动

在 Windows 项目根目录双击 [Start-Mini-Me.cmd](../Start-Mini-Me.cmd)。启动器使用与模型放在同一目录的 `.venv`，打开本机浏览器。默认模型目录为项目旁边的 `Mini-Me-Local/sft`，可通过环境变量 `SFT_LOCAL` 指定。需要准备 Qwen3-4B 基座、之前训练的 V5 和相应训练依赖；存在 V6 时可进行双模型对比。

选择测试样本可直接查看保存的回答、此前对话和本人原话。也可以自己添加对话回合，输入对方最后一句，然后点“生成回答”。推理服务在第一次生成时加载基座，之后切换具名适配器。输入上限与输出预算合计 4,096 tokens，每次最多生成 192 tokens。页面显示本次处理阶段、输入长度和耗时。关闭启动器窗口可停止服务并释放显存。

## 比较方法

使用同一份冻结的 1,993 / 242 / 250 分区。从 V5 的原始基座重新训练，沿用 1,197 条判断和 796 条风格数据、学习率 0.00015、秩 8、alpha 16、全线性层、8 次梯度累积和单个 epoch。保留最后一条对方发言和本人目标原话。只在有可追溯的上一轮时扩展输入，标签依然仅覆盖最后回答和结束符。

训练上下文 2,048 tokens。为原样保留本人的目标，给最后回复统一预留 512 tokens。优先保留最近的完整回合。如果仅剩一轮历史仍然过长，可保留当时对方发言的首尾各 256 字符并标注中段省略，本人的发言保持完整。相同规则用于两个适配器。

冻结测试的每一道题分别提供原始单轮前文和恢复的前文。对每一种输入，让 V5 和 V6 在同一量化基座上独立贪心生成，关闭检索与思考模板。按相同前文比较两版的原话正文损失、前文命中和真实回答，只在确实恢复历史的子集上解释上下文效应。对追问和改主意的案例核实更早的立场、当时可见的新信息和真实目标。展示实例仅在本机保存。

若已有 V5 环境，可沿用[首轮 SFT 的公共参数](sft-v1.md)，将 `$context` 指向通过核验的前文 JSONL，`$v5` 和 `$v6` 分别指向模型目录。只生成预检报告时省略 `--execute`。

```powershell
& $py -B -m mini_me.sft.adapter @inputs @common --context $context --learning-rate 0.00015 --out $v6 --execute
& $py -B -m mini_me.sft.compare @inputs @common --adapter $v6 --baseline-adapter $v5 --context $context --out $multiOutput
& $py -B -m mini_me.sft.compare @inputs @common --adapter $v6 --baseline-adapter $v5 --out $singleOutput
```

输出中的 `base` 指显式传入的 V5，`tuned` 指 V6。每份评估清单均包含两套权重的摘要，恢复前文的评估另存前文文件摘要。
